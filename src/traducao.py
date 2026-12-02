"""Etapa 01_traducao: BDI-Sen do inglês para o português com o TranslateGemma.

Local e greedy, para ser reprodutível. Os rótulos e a máscara são herdados
da sentença original. O prompt é o chat template oficial do modelo,
renderizado pelo processor do Hugging Face e passado como texto ao vLLM.

Uso, a partir da raiz do repositório, com a GPU disponível:

    python "src/traducao.py" --piloto
    python "src/traducao.py" --split all

O piloto traduz uma amostra do treino, mede o tempo e projeta o total. De
validação e teste, só contagens são impressas (regra do estudo).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raiz do repositório
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from estudo import Estudo  # noqa: E402

SPLITS = ("train", "val", "test")


# --- prompts ----------------------------------------------------------------

def carregar_processor(config: dict, revisao: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(config["modelo"], revision=revisao)


def renderizar(processor, texto: str, origem: str, destino: str) -> str:
    """Prompt pelo chat template oficial: uma mensagem com um único item."""
    mensagens = [{
        "role": "user",
        "content": [{
            "type": "text",
            "source_lang_code": origem,
            "target_lang_code": destino,
            "text": texto,
        }],
    }]
    return processor.apply_chat_template(mensagens, tokenize=False, add_generation_prompt=True)


# --- controle de qualidade --------------------------------------------------

REPETICAO = re.compile(r"(\b\w+(?:\s+\w+){0,3}\b)(?:\s+\1){3,}", re.I)


def checar(origem: str, traducao: str, motivo_fim: str, config_qc: dict) -> list[str]:
    """Sinais automáticos de tradução suspeita. Lista vazia = nada suspeito."""
    problemas = []
    if not traducao.strip():
        return ["vazia"]
    if traducao.strip().lower() == origem.strip().lower():
        problemas.append("igual_a_origem")
    razao = len(traducao) / max(len(origem), 1)
    if not config_qc["razao_min"] <= razao <= config_qc["razao_max"]:
        problemas.append("razao_comprimento")
    if motivo_fim == "length":
        problemas.append("truncada")
    if REPETICAO.search(traducao):
        problemas.append("repeticao")
    return problemas


# --- tradução ---------------------------------------------------------------

def preparar_modelo(config: dict):
    from huggingface_hub import HfApi
    from vllm import LLM, SamplingParams

    revisao = config.get("revisao") or HfApi().model_info(config["modelo"]).sha
    llm = LLM(
        model=config["modelo"],
        revision=revisao,
        dtype=config["dtype"],
        max_model_len=config["max_model_len"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        seed=config["semente"],
        limit_mm_per_prompt={"image": 0},
    )
    amostragem = SamplingParams(temperature=0.0, max_tokens=config["max_novos_tokens"])
    return llm, amostragem, revisao


def traduzir(textos: list[str], llm, amostragem, processor, config: dict) -> pd.DataFrame:
    prompts = [renderizar(processor, t, config["origem"], config["destino"]) for t in textos]
    inicio = time.perf_counter()
    saidas = llm.generate(prompts, amostragem)
    segundos = time.perf_counter() - inicio

    linhas = []
    for texto, saida in zip(textos, saidas):
        gerada = saida.outputs[0]
        traducao = gerada.text.strip()
        linhas.append({
            "sentence_en": texto,
            "sentence": traducao,
            "tokens_gerados": len(gerada.token_ids),
            "qc": ";".join(checar(texto, traducao, gerada.finish_reason, config["qc"])),
        })
    df = pd.DataFrame(linhas)
    df.attrs["segundos"] = segundos
    return df


def montar_saida(origem: pd.DataFrame, traducoes: pd.DataFrame) -> pd.DataFrame:
    """Rótulos e máscara herdados da origem, com a tradução no lugar do texto."""
    mapa = traducoes.set_index("sentence_en")
    saida = origem.rename(columns={"sentence": "sentence_en"})
    saida.insert(0, "sentence", saida["sentence_en"].map(mapa["sentence"]))
    saida["qc"] = saida["sentence_en"].map(mapa["qc"])
    return saida


def amostra_piloto(treino: pd.DataFrame, sintomas: list[str], n: int, por_sintoma: int, semente: int) -> pd.DataFrame:
    """Positivos de cada sintoma (para a revisão manual) completados com sorteio."""
    escolhidos = []
    for s in sintomas:
        positivos = treino[treino[f"y_{s}"] == 1]
        escolhidos.append(positivos.sample(min(por_sintoma, len(positivos)), random_state=semente))
    amostra = pd.concat(escolhidos).drop_duplicates("sentence")
    resto = treino.drop(amostra.index)
    falta = max(n - len(amostra), 0)
    return pd.concat([amostra, resto.sample(min(falta, len(resto)), random_state=semente)])


def gravar_metadados(destino: Path, config: dict, revisao: str, extra: dict) -> None:
    import vllm

    meta = {
        "modelo": config["modelo"],
        "revisao": revisao,
        "dtype": config["dtype"],
        "origem": config["origem"],
        "destino": config["destino"],
        "max_novos_tokens": config["max_novos_tokens"],
        "vllm": vllm.__version__,
        "gravado_em": datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    destino.write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def contar_qc(df: pd.DataFrame) -> dict:
    flags = df["qc"].fillna("").str.split(";").explode()
    return {"total": len(df), "sinalizadas": int((df["qc"].fillna("") != "").sum()),
            **flags[flags != ""].value_counts().to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--piloto", action="store_true", help="traduz uma amostra do treino e projeta o tempo total")
    grupo.add_argument("--split", choices=[*SPLITS, "all"])
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(RAIZ / ".env")  # HF_TOKEN, exigido pela licença do Gemma
    os.environ.setdefault("HF_HOME", str(RAIZ / "models"))  # pesos baixados ficam no repo, fora do git

    estudo = Estudo.carregar("EX01")
    config = estudo.config("traducao")
    sintomas = estudo.config("experimento")["sintomas"]
    origem_dir, saida_dir = estudo.dados("00_origem"), estudo.dados("01_traducao")
    saida_dir.mkdir(parents=True, exist_ok=True)

    llm, amostragem, revisao = preparar_modelo(config)
    processor = carregar_processor(config, revisao)
    renderizar(processor, "test", config["origem"], config["destino"])  # falha cedo se o código de idioma não existir
    print(f"Modelo {config['modelo']} @ {revisao}")

    if args.piloto:
        treino = pd.read_csv(origem_dir / "train.csv")
        p = config["piloto"]
        amostra = amostra_piloto(treino, sintomas, p["n"], p["positivos_por_sintoma"], p["semente"])
        traducoes = traduzir(amostra["sentence"].tolist(), llm, amostragem, processor, config)
        saida = montar_saida(amostra, traducoes)
        saida.to_csv(saida_dir / "piloto.csv", index=False)

        total = sum(len(pd.read_csv(origem_dir / f"{s}.csv")) for s in SPLITS)
        seg = traducoes.attrs["segundos"]
        projecao = seg / len(amostra) * total
        gravar_metadados(saida_dir / "piloto.json", config, revisao,
                         {"n": len(amostra), "segundos": round(seg, 1),
                          "projecao_total_min": round(projecao / 60, 1), "qc": contar_qc(traducoes)})

        revisao_path = estudo.manual("revisao_traducao.csv")
        if not revisao_path.exists():  # trabalho humano: nunca sobrescrever
            revisao_path.parent.mkdir(parents=True, exist_ok=True)
            positivos = saida[[f"y_{s}" for s in sintomas]].eq(1)
            (saida.assign(sintomas_positivos=positivos.apply(lambda r: ";".join(s for s, v in zip(sintomas, r) if v), axis=1),
                          sentido_preservado="", observacao="")
             [["sentence_en", "sentence", "sintomas_positivos", "qc", "sentido_preservado", "observacao"]]
             .to_csv(revisao_path, index=False))
        print(f"Piloto: {len(amostra)} sentenças em {seg:.0f} s; projeção para {total}: {projecao / 60:.1f} min")
        print("QC:", contar_qc(traducoes))
        print(f"Revisão manual em {estudo.relativo(revisao_path)}")
        return

    for split in SPLITS if args.split == "all" else [args.split]:
        origem = pd.read_csv(origem_dir / f"{split}.csv")
        traducoes = traduzir(origem["sentence"].tolist(), llm, amostragem, processor, config)
        montar_saida(origem, traducoes).to_csv(saida_dir / f"{split}.csv", index=False)
        qc = contar_qc(traducoes)
        gravar_metadados(saida_dir / f"{split}.json", config, revisao,
                         {"n": len(origem), "segundos": round(traducoes.attrs["segundos"], 1), "qc": qc})
        print(f"{split}: {len(origem)} sentenças em {traducoes.attrs['segundos']:.0f} s; QC: {qc}")


if __name__ == "__main__":
    main()
