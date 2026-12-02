"""Etapa 03_treino_origem: condição C1 para cada encoder e semente.

Passos, a partir da raiz do repositório:

    S=src/treino_origem.py
    python "$S" treinar --encoder all --semente all   # 3 encoders x 3 sementes (variante base)
    python "$S" selecionar                             # escolhe o encoder pela validação e grava o pré-registro
    python "$S" testar                                 # só funciona depois de selecionar

Variantes de treino do encoder escolhido (seção `variantes` de encoders.yaml),
comparadas só na validação, pela AUPRC macro:

    python "$S" reavaliar --encoder bertimbau          # AUPRC e probabilidades de validação dos checkpoints base
    python "$S" treinar --encoder bertimbau --variante pesos
    python "$S" resumo --encoder bertimbau             # tabela por sintoma, variantes lado a lado
    python "$S" selecionar-variante --encoder bertimbau
    python "$S" testar --variante <escolhida>          # uma vez, no fim

Avaliação cruzada das duas políticas de rótulos ausentes (só validação, sem treinar):

    python "$S" cruzar --encoder bertimbau             # C1 mascarada e sem máscara, cada uma nas duas réguas
    python "$S" selecionar-rotulos --encoder bertimbau # aplica encoders.yaml › selecao_rotulos e grava o estado

Cada execução grava em `03_treino_origem/<encoder>[-<variante>][-sem_mascara]_s<semente>/`:
pesos, limiares por sintoma, probabilidades e métricas de validação, a config
efetiva e o commit. Com `selecao.limiares.metodo: cv_oof` (encoders.yaml), cada
execução treina também k modelos de validação cruzada no treino: os limiares
saem das previsões fora da partição (`probs_oof.npy`, métricas em `cv_oof`) e
o modelo gravado continua sendo o treinado no treino inteiro.

`experimento.yaml` › `origem.rotulos_ausentes` vale para treino e métricas:
`mascara` (até 2026-11-12, pastas sem sufixo) ou `negativo` (sufixo
`-sem_mascara`; sintoma não anotado conta como negativo, e as sentenças sem
nenhum dos 6 sintomas anotados entram no treino).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raiz do repositório
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Antes de importar transformers: o HF_HOME é lido na importação.
import os  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

load_dotenv(RAIZ / ".env")
os.environ.setdefault("HF_HOME", str(RAIZ / "models"))  # pesos baixados ficam no repo, fora do git

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,  # noqa: E402
                             roc_auc_score)

import avaliacao  # noqa: E402
from modelo import (ROTULOS_AUSENTES, ClassificadorSintomas, carregar_tokenizer,  # noqa: E402
                    perda_mascarada, prever, tensores, tokenizar)
from estudo import Estudo  # noqa: E402

GRADE_LIMIARES = np.round(np.arange(0.05, 0.96, 0.05), 2)


# --- utilidades ---------------------------------------------------------------

def fixar_semente(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def commit_atual() -> str | None:
    saida = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=RAIZ)
    return saida.stdout.strip() or None


def rotulos_ausentes(estudo) -> str:
    """Política do experimento.yaml; recusa divergir da escolha gravada por `selecionar-rotulos`."""
    politica = estudo.config("experimento")["origem"]["rotulos_ausentes"]
    escolhida = estudo.ler_estado("selecao_rotulos").get("rotulos_ausentes")
    if escolhida and escolhida != politica:
        raise SystemExit(f"experimento.yaml › origem.rotulos_ausentes é {politica!r}, mas estado/selecao_rotulos.yaml "
                         f"escolheu {escolhida!r}: acerte o yaml (e o Registro de Decisões).")
    return politica


def sufixo_c1(estudo, ausentes: str | None = None) -> str:
    """Sufixo das execuções da C1 (e do que deriva delas) pela política de rótulos ausentes
    (`ausentes`; sem ela, a do experimento.yaml)."""
    return "" if (ausentes or rotulos_ausentes(estudo)) == "mascara" else "-sem_mascara"


def pasta_execucao(estudo, encoder: str, semente: int, variante: str = "base", ausentes: str | None = None) -> Path:
    nome = encoder if variante == "base" else f"{encoder}-{variante}"
    return estudo.dados("03_treino_origem") / f"{nome}{sufixo_c1(estudo, ausentes)}_s{semente}"


def config_variante(config: dict, variante: str) -> dict:
    """Parâmetros de treino da variante: os de `treino` sobrescritos pelos da variante."""
    if variante not in config["variantes"]:
        raise SystemExit(f"Variante {variante!r} não está em encoders.yaml: {list(config['variantes'])}")
    return {**config["treino"], **(config["variantes"][variante] or {})}


def ler_split(estudo, entrada: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(estudo.dados(entrada) / f"{split}.csv")
    if entrada != "00_origem":  # tradução de uma 00_origem antiga ainda traria a amostra da EDA (D7)
        origem = pd.read_csv(estudo.dados("00_origem") / f"{split}.csv")
        if set(df["sentence_en"]) != set(origem["sentence"]):
            raise SystemExit(f"{entrada}/{split}.csv não corresponde a 00_origem/{split}.csv: "
                             f"traduza de novo (traducao.py --split {split})")
    return df


# --- métricas -----------------------------------------------------------------

def escolher_limiares(probs: np.ndarray, Y: np.ndarray, M: np.ndarray, sintomas: list[str]) -> dict:
    """Limiar por sintoma que maximiza o F1 nas posições anotadas (previsões fora da partição ou validação)."""
    limiares = {}
    for k, s in enumerate(sintomas):
        anotado = M[:, k] == 1
        y, p = Y[anotado, k], probs[anotado, k]
        f1s = [f1_score(y, p >= t, zero_division=0) for t in GRADE_LIMIARES]
        limiares[s] = float(GRADE_LIMIARES[int(np.argmax(f1s))])
    return limiares


def _auc_auprc(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    if not 0 < y.sum() < len(y):
        return None, None
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def metricas(probs: np.ndarray, Y: np.ndarray, M: np.ndarray, sintomas: list[str], limiares: dict,
             bdi: np.ndarray | None = None) -> dict:
    """Métricas por sintoma nas posições anotadas.

    Precisão, recall e F1 (e as contagens tp/fp/fn) no limiar do sintoma; AUC e
    AUPRC sem limiar. `prevalencia` é a linha de base da AUPRC (um modelo aleatório tem AUPRC =
    proporção de positivos). Com `bdi` (máscara das sentenças `tipo == "bdi"`),
    também AUC e AUPRC sem os controles: só positivos contra negativos difíceis,
    a parte que os controles, fáceis e numerosos, escondem na AUC geral.
    """
    por_sintoma = {}
    for k, s in enumerate(sintomas):
        anotado = M[:, k] == 1
        y, p = Y[anotado, k], probs[anotado, k]
        auc, auprc = _auc_auprc(y, p)
        previsto = p >= limiares[s]
        por_sintoma[s] = {
            "n": int(anotado.sum()),
            "positivos": int(y.sum()),
            "prevalencia": float(y.mean()),
            "tp": int((previsto & (y == 1)).sum()),
            "fp": int((previsto & (y == 0)).sum()),
            "fn": int((~previsto & (y == 1)).sum()),
            "precisao": float(precision_score(y, previsto, zero_division=0)),
            "recall": float(recall_score(y, previsto, zero_division=0)),
            "f1": float(f1_score(y, previsto, zero_division=0)),
            "auc": auc,
            "auprc": auprc,
        }
        if bdi is not None:
            so_bdi = anotado & bdi
            y_b, p_b = Y[so_bdi, k], probs[so_bdi, k]
            auc_b, auprc_b = _auc_auprc(y_b, p_b)
            por_sintoma[s].update({"n_bdi": int(so_bdi.sum()), "prevalencia_bdi": float(y_b.mean()) if len(y_b) else None,
                                   "auc_bdi": auc_b, "auprc_bdi": auprc_b})

    def macro(chave):
        valores = [v[chave] for v in por_sintoma.values() if v.get(chave) is not None]
        return float(np.mean(valores)) if valores else None

    saida = {"precisao_macro": macro("precisao"), "recall_macro": macro("recall"),
             "f1_macro": macro("f1"), "auc_macro": macro("auc"), "auprc_macro": macro("auprc"),
             "prevalencia_macro": macro("prevalencia")}
    if bdi is not None:
        saida.update({"auc_bdi_macro": macro("auc_bdi"), "auprc_bdi_macro": macro("auprc_bdi"),
                      "prevalencia_bdi_macro": macro("prevalencia_bdi")})
    return {**saida, "por_sintoma": por_sintoma}


def mascara_bdi(df: pd.DataFrame) -> np.ndarray:
    return (df["tipo"] == "bdi").to_numpy()


# --- treinar ------------------------------------------------------------------

def pesos_positivos(Y, M) -> torch.Tensor:
    """Negativos / positivos anotados, por sintoma: equilibra a perda de cada sintoma."""
    positivos = (Y * M).sum(dim=0)
    negativos = ((1 - Y) * M).sum(dim=0)
    return negativos / positivos.clamp(min=1)


def chaves_estratificacao(df: pd.DataFrame, sintomas: list[str]) -> np.ndarray:
    """Primeiro sintoma positivo da sentença; sem positivo, `bdi` ou `control`.

    Mantém em cada partição da CV a proporção de positivos de cada sintoma e
    a de controles.
    """
    positivos = df[[f"y_{s}" for s in sintomas]].to_numpy() * df[[f"m_{s}" for s in sintomas]].to_numpy()
    primeiro = np.array(sintomas, dtype=object)[positivos.argmax(axis=1)]
    return np.where(positivos.any(axis=1), primeiro, df["tipo"].to_numpy())


def ajustar(treino: pd.DataFrame, hf_id: str, t: dict, sintomas: list[str], dispositivo: str, semente: int,
            rotulo: str, parar_em: int | None = None, ao_fim_da_epoca=None) -> tuple[ClassificadorSintomas, object, list[dict]]:
    """Treina um classificador do zero em `treino` e devolve modelo, tokenizer e histórico.

    O lr segue um plano de `t["epocas"]` épocas (aquecimento e queda linear);
    `parar_em` interrompe antes do fim do plano, sem encurtá-lo, como na CV
    que escolheu esse número. `ao_fim_da_epoca(modelo, tokenizer, epoca)` é
    chamado depois de cada época.
    """
    from transformers import get_linear_schedule_with_warmup

    fixar_semente(semente)
    tokenizer = carregar_tokenizer(hf_id)
    modelo = ClassificadorSintomas(hf_id, len(sintomas), t["dropout"]).to(dispositivo)
    Y, M = tensores(treino, sintomas, t.get("rotulos_ausentes", "mascara"))
    textos = treino["sentence"].tolist()
    pos_weight = pesos_positivos(Y, M).to(dispositivo) if t.get("pos_weight") == "auto" else None

    passos = t["epocas"] * int(np.ceil(len(treino) / t["batch"]))
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    agenda = get_linear_schedule_with_warmup(otimizador, int(t["warmup"] * passos), passos)
    gerador = torch.Generator().manual_seed(semente)

    historico = []
    for epoca in range(parar_em or t["epocas"]):
        modelo.train()
        ordem = torch.randperm(len(treino), generator=gerador).tolist()
        perdas = []
        for i in range(0, len(ordem), t["batch"]):
            idx = ordem[i:i + t["batch"]]
            lote = tokenizar(tokenizer, [textos[j] for j in idx], t["max_tokens"]).to(dispositivo)
            with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
                logits = modelo(lote["input_ids"], lote["attention_mask"])
            perda = perda_mascarada(logits.float(), Y[idx].to(dispositivo), M[idx].to(dispositivo), pos_weight)
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), t["max_grad_norm"])
            otimizador.step()
            agenda.step()
            otimizador.zero_grad()
            perdas.append(perda.item())
        historico.append({"epoca": epoca + 1, "perda_treino": float(np.mean(perdas))})
        print(f"  {rotulo} época {epoca + 1}: perda {historico[-1]['perda_treino']:.4f}")
        if ao_fim_da_epoca is not None:
            ao_fim_da_epoca(modelo, tokenizer, epoca + 1)
    return modelo, tokenizer, historico


def previsoes_oof(treino: pd.DataFrame, hf_id: str, t: dict, sintomas: list[str], dispositivo: str,
                  semente: int, k: int, rotulo: str) -> np.ndarray:
    """Probabilidades fora da partição ao fim de cada época: array (épocas, sentenças, sintomas).

    Cada sentença do treino é prevista pelo modelo da partição que não a viu,
    depois de cada época do plano de `t["epocas"]`.
    """
    from sklearn.model_selection import StratifiedKFold

    probs = np.full((t["epocas"], len(treino), len(sintomas)), np.nan)
    partes = StratifiedKFold(n_splits=k, shuffle=True, random_state=semente)
    for f, (i_treino, i_fora) in enumerate(partes.split(treino, chaves_estratificacao(treino, sintomas))):
        fora = treino["sentence"].iloc[i_fora].tolist()

        def guardar(modelo, tokenizer, epoca, i_fora=i_fora, fora=fora):
            probs[epoca - 1, i_fora] = prever(modelo, tokenizer, fora, t["max_tokens"], dispositivo=dispositivo)

        modelo, _, _ = ajustar(treino.iloc[i_treino].reset_index(drop=True), hf_id, t, sintomas, dispositivo,
                               semente, f"{rotulo} cv {f + 1}/{k}", ao_fim_da_epoca=guardar)
        del modelo
        torch.cuda.empty_cache()
    return probs


def auprc_macro(probs: np.ndarray, Y: np.ndarray, M: np.ndarray) -> float:
    valores = [_auc_auprc(Y[M[:, j] == 1, j], probs[M[:, j] == 1, j])[1] for j in range(Y.shape[1])]
    return float(np.mean([v for v in valores if v is not None]))


def treinar_um(estudo, encoder: str, semente: int, config: dict, sintomas: list[str], dispositivo: str,
               variante: str = "base") -> dict:
    """Modelo final no treino inteiro; limiares pela CV (ou pela validação, conforme encoders.yaml)."""
    ausentes = rotulos_ausentes(estudo)
    t = {**config_variante(config, variante), "rotulos_ausentes": ausentes}
    hf_id = config["candidatos"][encoder]["hf_id"]
    rotulo = f"{encoder}/{variante} s{semente}"
    regra = config["selecao"]["limiares"]

    treino = ler_split(estudo, t["entrada"], "train")
    validacao = ler_split(estudo, t["entrada"], "val")
    if ausentes == "mascara":  # sentenças sem nenhum sintoma anotado não têm gradiente supervisionado
        treino = treino[treino[[f"m_{s}" for s in sintomas]].sum(axis=1) > 0].reset_index(drop=True)

    inicio = time.perf_counter()
    extra, oof, epocas = {}, None, None
    if regra["metodo"] == "cv_oof":
        # Épocas e limiares saem das previsões fora da partição; a validação fica só para a seleção.
        oof_por_epoca = previsoes_oof(treino, hf_id, t, sintomas, dispositivo, semente, regra["k"], rotulo)
        Yo, Mo = (a.numpy() for a in tensores(treino, sintomas, ausentes))
        curva = [auprc_macro(p, Yo, Mo) for p in oof_por_epoca]
        epocas = int(np.argmax(curva)) + 1
        oof = oof_por_epoca[epocas - 1]
        limiares = escolher_limiares(oof, Yo, Mo, sintomas)
        extra = {"epocas_escolhidas": epocas, "cv_auprc_macro_por_epoca": curva,
                 "cv_oof": metricas(oof, Yo, Mo, sintomas, limiares, mascara_bdi(treino))}
        print(f"  {rotulo}: AUPRC macro fora da partição por época {np.round(curva, 3).tolist()} -> {epocas} épocas")

    modelo, tokenizer, historico = ajustar(treino, hf_id, t, sintomas, dispositivo, semente, rotulo, parar_em=epocas)
    Yv, Mv = (a.numpy() for a in tensores(validacao, sintomas, ausentes))
    probs = prever(modelo, tokenizer, validacao["sentence"].tolist(), t["max_tokens"], dispositivo=dispositivo)
    if regra["metodo"] != "cv_oof":  # validacao
        limiares = escolher_limiares(probs, Yv, Mv, sintomas)

    resultado = {
        "encoder": encoder,
        "variante": variante,
        "hf_id": hf_id,
        "semente": semente,
        "segundos": round(time.perf_counter() - inicio, 1),
        "historico": historico,
        "limiares": limiares,
        "limiares_regra": regra,
        "validacao": metricas(probs, Yv, Mv, sintomas, limiares, mascara_bdi(validacao)),
        **extra,
        "config": t,
        "commit": commit_atual(),
        "gravado_em": datetime.now().isoformat(timespec="seconds"),
    }

    pasta = pasta_execucao(estudo, encoder, semente, variante)
    pasta.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), pasta / "modelo.pt")
    np.save(pasta / "probs_val.npy", probs)
    if oof is not None:
        np.save(pasta / "probs_oof.npy", oof_por_epoca)  # (épocas, sentenças, sintomas)
    (pasta / "metricas.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    v = resultado["validacao"]
    print(f"  {rotulo}: val F1 {v['f1_macro']:.3f}, AUC {v['auc_macro']:.3f}, "
          f"AUPRC {v['auprc_macro']:.3f} ({resultado['segundos']:.0f} s)")
    return resultado


def reavaliar(estudo, config: dict, sintomas: list[str], dispositivo: str, encoder: str, variante: str) -> None:
    """Recalcula as métricas de validação de checkpoints já treinados (sem treinar).

    Mantém os limiares gravados no treino e só acrescenta o que faltava
    (AUPRC, probabilidades de validação). Não toca no teste.
    """
    t = config_variante(config, variante)
    hf_id = config["candidatos"][encoder]["hf_id"]
    tokenizer = carregar_tokenizer(hf_id)
    validacao = ler_split(estudo, t["entrada"], "val")
    Yv, Mv = (a.numpy() for a in tensores(validacao, sintomas, rotulos_ausentes(estudo)))
    for semente in estudo.config("experimento")["sementes"]:
        pasta = pasta_execucao(estudo, encoder, semente, variante)
        r = json.loads((pasta / "metricas.json").read_text())
        modelo = ClassificadorSintomas(hf_id, len(sintomas), t["dropout"])
        modelo.load_state_dict(torch.load(pasta / "modelo.pt", map_location="cpu"))
        probs = prever(modelo.to(dispositivo), tokenizer, validacao["sentence"].tolist(), t["max_tokens"],
                       dispositivo=dispositivo)
        np.save(pasta / "probs_val.npy", probs)
        r.setdefault("variante", variante)
        r["validacao"] = metricas(probs, Yv, Mv, sintomas, r["limiares"], mascara_bdi(validacao))
        (pasta / "metricas.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
        print(f"  {encoder}/{variante} s{semente}: AUPRC macro val {r['validacao']['auprc_macro']:.3f}")
        del modelo
        torch.cuda.empty_cache()


def cruzar(estudo, config: dict, sintomas: list[str], encoder: str, variante: str = "base") -> pd.DataFrame:
    """C1 de cada política (modelo) avaliada nas duas réguas, com o `probs_val.npy` gravado.

    Separa o efeito do treino sem máscara do efeito da régua: na mesma régua, só muda
    o modelo; no mesmo modelo, só muda a régua. Limiares de cada modelo, como gravados.
    Só validação, só descritivo.
    """
    validacao = ler_split(estudo, config["treino"]["entrada"], "val")
    reguas = {a: tensores(validacao, sintomas, a) for a in ROTULOS_AUSENTES}
    linhas = []
    for modelo in ROTULOS_AUSENTES:
        for semente in estudo.config("experimento")["sementes"]:
            pasta = pasta_execucao(estudo, encoder, semente, variante, modelo)
            if not (pasta / "probs_val.npy").exists():
                print(f"  sem {estudo.relativo(pasta)}/probs_val.npy, pulado")
                continue
            probs = np.load(pasta / "probs_val.npy")
            limiares = json.loads((pasta / "metricas.json").read_text())["limiares"]
            for regua, (Y, M) in reguas.items():
                m = metricas(probs, Y.numpy(), M.numpy(), sintomas, limiares, mascara_bdi(validacao))
                base = {"modelo": modelo, "regua": regua, "semente": semente}
                linhas.append({**base, "sintoma": "macro", "auc": m["auc_macro"], "auprc": m["auprc_macro"],
                               "prevalencia": m["prevalencia_macro"], "f1": m["f1_macro"],
                               "auc_bdi": m["auc_bdi_macro"]})
                linhas += [{**base, "sintoma": s, "auc": v["auc"], "auprc": v["auprc"], "prevalencia": v["prevalencia"],
                            "f1": v["f1"], "auc_bdi": v["auc_bdi"]} for s, v in m["por_sintoma"].items()]
    if not linhas:
        raise SystemExit(f"Nenhum probs_val.npy de {encoder}/{variante} encontrado.")
    df = pd.DataFrame(linhas)
    df["auprc_sobre_base"] = df["auprc"] / df["prevalencia"]
    colunas = ["auc", "auc_bdi", "auprc", "prevalencia", "auprc_sobre_base", "f1"]
    macro = df[df["sintoma"] == "macro"].groupby(["regua", "modelo"])[colunas].mean()
    por_sintoma = df[df["sintoma"] != "macro"].groupby(["sintoma", "regua", "modelo"])[colunas].mean()
    print(f"Validação de {encoder}/{variante}, média das sementes; modelo = política no treino, régua = na métrica\n")
    print("Macro:")
    print(macro.round(3).to_string())
    print("\nAUC por sintoma (linhas: régua; colunas: modelo):")
    print(por_sintoma["auc"].unstack("modelo").round(3).to_string())
    print("\nAUPRC / prevalência por sintoma:")
    print(por_sintoma["auprc_sobre_base"].unstack("modelo").round(1).to_string())
    return df


def selecionar_rotulos(estudo, config: dict, sintomas: list[str], encoder: str, variante: str = "base") -> None:
    """Escolhe a política de rótulos ausentes da C1 pela regra de `encoders.yaml` › `selecao_rotulos`.

    Média das sementes da métrica macro na régua da regra; exige todas as sementes
    das duas políticas. Empate exato fica com a primeira de `ROTULOS_AUSENTES`
    (`mascara`, o desenho original). Grava `estado/selecao_rotulos.yaml` (não sobrescreve).
    """
    regra = config["selecao_rotulos"]
    df = cruzar(estudo, config, sintomas, encoder, variante)
    macro = df[(df["sintoma"] == "macro") & (df["regua"] == regra["regua"])]
    sementes = estudo.config("experimento")["sementes"]
    n = macro.groupby("modelo").size().reindex(ROTULOS_AUSENTES, fill_value=0)
    if (n != len(sementes)).any():
        raise SystemExit(f"Faltam execuções para selecionar (sementes por política): {n.to_dict()}")
    media = macro.groupby("modelo")[regra["metrica"]].agg(["mean", "std"]).reindex(ROTULOS_AUSENTES)
    escolhida = media["mean"].idxmax()  # primeira em caso de empate
    print(f"\nRegra: {regra['metrica']} macro na régua {regra['regua']!r}, média de {len(sementes)} sementes")
    print(media.round(4).to_string())
    avaliacao.registrar(estudo, "selecao_rotulos", {
        "encoder": encoder, "variante": variante, "rotulos_ausentes": escolhida, "regra": regra,
        "valores_validacao": {m: {"media": round(float(media.loc[m, "mean"]), 4),
                                  "dp": round(float(media.loc[m, "std"]), 4)} for m in media.index},
    })
    print(f"Escolhida: {escolhida}. Versione estado/selecao_rotulos.yaml.")
    atual = estudo.config("experimento")["origem"]["rotulos_ausentes"]
    if escolhida != atual:
        print(f"experimento.yaml está com {atual!r}: troque para {escolhida!r} antes de seguir.")


# --- selecionar e testar --------------------------------------------------------

def resumo_validacao(estudo, config: dict) -> pd.DataFrame:
    linhas = []
    for encoder in config["candidatos"]:
        for semente in estudo.config("experimento")["sementes"]:
            arquivo = pasta_execucao(estudo, encoder, semente) / "metricas.json"
            if arquivo.exists():
                r = json.loads(arquivo.read_text())
                linhas.append({"encoder": encoder, "semente": semente,
                               "f1_macro": r["validacao"]["f1_macro"], "auc_macro": r["validacao"]["auc_macro"]})
    return pd.DataFrame(linhas)


def selecionar(estudo, config: dict) -> None:
    resumo = resumo_validacao(estudo, config)
    sementes = estudo.config("experimento")["sementes"]
    completos = resumo.groupby("encoder").filter(lambda d: len(d) == len(sementes))
    if completos["encoder"].nunique() != len(config["candidatos"]):
        raise SystemExit(f"Faltam execuções para selecionar:\n{resumo}")
    media = completos.groupby("encoder")[["f1_macro", "auc_macro"]].agg(["mean", "std"]).round(4)
    print(media)
    escolhido = media[("auc_macro", "mean")].idxmax()  # métrica de seleção: AUC macro (encoders.yaml)
    avaliacao.registrar_selecao(estudo, escolhido, config["selecao"]["metrica"],
                                {e: {"f1_macro_media": float(media.loc[e, ("f1_macro", "mean")]),
                                     "f1_macro_dp": float(media.loc[e, ("f1_macro", "std")]),
                                     "auc_macro_media": float(media.loc[e, ("auc_macro", "mean")])}
                                 for e in media.index})
    print(f"Escolhido: {escolhido}. Gravado em {estudo.relativo(estudo.estado_path(avaliacao.NOME_ESTADO))}; "
          "versione esse arquivo antes de rodar `testar`.")


def ler_execucoes(estudo, config: dict, encoder: str) -> list[dict]:
    """metricas.json de todas as variantes já treinadas do encoder."""
    execucoes = []
    for variante in config["variantes"]:
        for semente in estudo.config("experimento")["sementes"]:
            arquivo = pasta_execucao(estudo, encoder, semente, variante) / "metricas.json"
            if arquivo.exists():
                execucoes.append({**json.loads(arquivo.read_text()), "variante": variante})
    return execucoes


def resumo(estudo, config: dict, encoder: str) -> None:
    """Validação por sintoma, média das sementes, variantes lado a lado."""
    linhas = []
    for r in ler_execucoes(estudo, config, encoder):
        for s, v in r["validacao"]["por_sintoma"].items():
            linhas.append({"variante": r["variante"], "sintoma": s, "positivos": v["positivos"],
                           "precisao": v.get("precisao"), "recall": v.get("recall"),
                           "f1": v["f1"], "auc": v["auc"], "auprc": v.get("auprc"),
                           "base_auprc": v.get("prevalencia"), "auc_bdi": v.get("auc_bdi"),
                           "auprc_bdi": v.get("auprc_bdi"), "base_auprc_bdi": v.get("prevalencia_bdi")})
    if not linhas:
        raise SystemExit(f"Nenhuma execução de {encoder} encontrada.")
    df = pd.DataFrame(linhas)
    n = df.groupby("variante").size() // df["sintoma"].nunique()
    colunas = ["positivos", "precisao", "recall", "f1", "auc", "auprc", "base_auprc"]
    tabela = df.groupby(["sintoma", "variante"])[colunas].mean().round(3)
    print(f"Validação de {encoder}, média de {dict(n)} sementes por variante\n")
    print(tabela.unstack("variante").to_string())
    print("\nMacro:")
    print(df.groupby("variante")[colunas[1:]].mean().round(3).to_string())
    # Sem controles: positivos contra negativos difíceis (vazio em metricas.json antigos; rode `reavaliar`)
    sem_controles = ["auc_bdi", "auprc_bdi", "base_auprc_bdi"]
    if df[sem_controles].notna().any().any():
        print("\nSó sentenças BDI (sem controles), por sintoma:")
        print(df.groupby(["sintoma", "variante"])[sem_controles].mean().round(3).unstack("variante").to_string())
        print("\nSó sentenças BDI, macro:")
        print(df.groupby("variante")[sem_controles].mean().round(3).to_string())


def selecionar_variante(estudo, config: dict, encoder: str) -> None:
    sementes = estudo.config("experimento")["sementes"]
    df = pd.DataFrame([{"variante": r["variante"], "auprc_macro": r["validacao"].get("auprc_macro")}
                       for r in ler_execucoes(estudo, config, encoder)])
    completas = df.dropna().groupby("variante").filter(lambda d: len(d) == len(sementes))
    faltam = set(config["variantes"]) - set(completas["variante"])
    if faltam:
        raise SystemExit(f"Variantes sem as {len(sementes)} sementes ou sem AUPRC (rode treinar/reavaliar): {sorted(faltam)}")
    media = completas.groupby("variante")["auprc_macro"].agg(["mean", "std"]).round(4)
    print(media)
    escolhida = media["mean"].idxmax()
    avaliacao.registrar(estudo, "selecao_variante", {
        "encoder": encoder, "variante": escolhida, "metrica": config["selecao_variante"]["metrica"],
        "valores_validacao": {v: {"auprc_macro_media": float(media.loc[v, "mean"]),
                                  "auprc_macro_dp": float(media.loc[v, "std"])} for v in media.index},
    })
    print(f"Variante escolhida: {escolhida}. Versione estado/selecao_variante.yaml antes de rodar `testar --variante`.")


def testar(estudo, config: dict, sintomas: list[str], dispositivo: str, variante: str = "base") -> None:
    selecao = avaliacao.exigir_selecao(estudo)
    if variante != "base" and estudo.ler_estado("selecao_variante").get("variante") != variante:
        raise SystemExit("Só a variante gravada em estado/selecao_variante.yaml pode ser testada.")
    t = config["treino"]
    teste = ler_split(estudo, t["entrada"], "test")
    Yt, Mt = (a.numpy() for a in tensores(teste, sintomas, rotulos_ausentes(estudo)))
    linhas = []
    for encoder, info in config["candidatos"].items():
        if not pasta_execucao(estudo, encoder, estudo.config("experimento")["sementes"][0], variante).exists():
            continue
        tokenizer = carregar_tokenizer(info["hf_id"])
        for semente in estudo.config("experimento")["sementes"]:
            pasta = pasta_execucao(estudo, encoder, semente, variante)
            r = json.loads((pasta / "metricas.json").read_text())
            modelo = ClassificadorSintomas(info["hf_id"], len(sintomas), t["dropout"])
            modelo.load_state_dict(torch.load(pasta / "modelo.pt", map_location="cpu"))
            modelo.to(dispositivo)
            probs = prever(modelo, tokenizer, teste["sentence"].tolist(), t["max_tokens"], dispositivo=dispositivo)
            m = metricas(probs, Yt, Mt, sintomas, r["limiares"], mascara_bdi(teste))
            (pasta / "metricas_teste.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
            np.save(pasta / "probs_teste.npy", probs)  # para o bootstrap pareado da H2 na origem
            linhas.append({"encoder": encoder, "semente": semente, "f1_macro": m["f1_macro"],
                           "auc_macro": m["auc_macro"], "auprc_macro": m["auprc_macro"]})
            del modelo
            torch.cuda.empty_cache()
    tabela = pd.DataFrame(linhas).groupby("encoder")[["f1_macro", "auc_macro", "auprc_macro"]].agg(["mean", "std"]).round(4)
    print(f"Encoder escolhido na validação: {selecao['encoder']}\n{tabela}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="passo", required=True)
    p_treinar = sub.add_parser("treinar")
    p_treinar.add_argument("--encoder", default="all")
    p_treinar.add_argument("--semente", default="all")
    p_treinar.add_argument("--variante", default="base")
    p_treinar.add_argument("--entrada", help="etapa de entrada (padrão: encoders.yaml); 00_origem serve para teste rápido em inglês")
    sub.add_parser("selecionar")
    p_testar = sub.add_parser("testar")
    p_testar.add_argument("--variante", default="base")
    for nome in ("reavaliar", "resumo", "selecionar-variante", "cruzar", "selecionar-rotulos"):
        p = sub.add_parser(nome)
        p.add_argument("--encoder", required=True)
        if nome in ("reavaliar", "cruzar", "selecionar-rotulos"):
            p.add_argument("--variante", default="base")
    args = parser.parse_args()

    estudo = Estudo.carregar("EX01")
    config = estudo.config("encoders")
    sintomas = estudo.config("experimento")["sintomas"]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    if args.passo == "treinar":
        if args.entrada:
            config["treino"]["entrada"] = args.entrada
        encoders = list(config["candidatos"]) if args.encoder == "all" else [args.encoder]
        sementes = estudo.config("experimento")["sementes"] if args.semente == "all" else [int(args.semente)]
        for encoder in encoders:
            for semente in sementes:
                treinar_um(estudo, encoder, semente, config, sintomas, dispositivo, args.variante)
        if args.variante == "base":
            print(resumo_validacao(estudo, config))
    elif args.passo == "selecionar":
        selecionar(estudo, config)
    elif args.passo == "reavaliar":
        reavaliar(estudo, config, sintomas, dispositivo, args.encoder, args.variante)
    elif args.passo == "resumo":
        resumo(estudo, config, args.encoder)
    elif args.passo == "selecionar-variante":
        selecionar_variante(estudo, config, args.encoder)
    elif args.passo == "cruzar":
        pd.set_option("display.width", 200)
        cruzar(estudo, config, sintomas, args.encoder, args.variante)
    elif args.passo == "selecionar-rotulos":
        pd.set_option("display.width", 200)
        selecionar_rotulos(estudo, config, sintomas, args.encoder, args.variante)
    else:
        testar(estudo, config, sintomas, dispositivo, args.variante)


if __name__ == "__main__":
    main()
