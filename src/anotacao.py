"""Etapa 05_anotacao: probabilidade por post e sintoma, agregada por usuário.

A partir da raiz do repositório:

    S=src/anotacao.py
    python "$S" --condicao c1 --split train --usuarios 200     # teste rápido numa amostra
    python "$S" --condicao c1 --split train                    # todos os usuários de treino, 3 sementes
    python "$S" --condicao c2 --variante rel7 --split train    # C2-rel (04_adaptacao/<encoder>-rel7_s<semente>)

Lê as seleções da `02_alvo` (`<split>_<gpt|recentes|aleatorios>.csv`); cada
post é anotado uma vez, mesmo que apareça em mais de uma seleção. Grava em
`05_anotacao/<condicao>_<encoder>[-sem_mascara][-<variante>]_s<semente>/` (`-sem_mascara`:
modelos da C1 com `rotulos_ausentes: negativo` e o que deriva deles):

- `<split>_posts.csv.gz`: `User_ID`, `Post_ID`, `relevancia` (GPT) e `p_<sintoma>`.
- `<split>_usuarios_<selecao>.csv`: por usuário, `media_<sintoma>` (medida
  principal) e `frac_<sintoma>` (fração de posts com p >= limiar da C1, secundária).
- `<split>_meta.json`: modelo, limiares, contagens, tempo, commit.

O teste só é anotado depois de fixado o pré-registro (`fixado em` na nota de
Hipóteses): comparar diagnosticados e controles no teste já é medir a H1.
"""

from __future__ import annotations

import argparse
import json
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
os.environ.setdefault("HF_HOME", str(RAIZ / "models"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from modelo import carregar_classificador, inferir  # noqa: E402
from treino_origem import pasta_execucao, sufixo_c1  # noqa: E402
from estudo import Estudo  # noqa: E402

CONDICOES = {"c1": "03_treino_origem", "c2": "04_adaptacao"}


def pasta_modelo(estudo, condicao: str, encoder: str, semente: int, variante: str | None = None) -> Path:
    """Pasta do modelo: C1 na variante pré-registrada (para o encoder escolhido) ou base; C2 do AAD,
    com `variante` para as variantes do `aad.py` (ex. `rel7`, `sem_kd`)."""
    if condicao == "c2":
        return (estudo.dados(CONDICOES["c2"])
                / f"{encoder}{sufixo_c1(estudo)}{f'-{variante}' if variante else ''}_s{semente}")
    if variante:
        raise SystemExit("--variante só vale para a C2: a variante da C1 é a pré-registrada.")
    variante = "base"
    if encoder == estudo.ler_estado("selecao_encoder")["encoder"]:
        variante = estudo.ler_estado("selecao_variante").get("variante", "base")
    return pasta_execucao(estudo, encoder, semente, variante)


def exigir_preregistro_fixado(estudo) -> None:
    fixado = estudo.manifesto.get("preregistro_fixado_em")
    if not fixado or str(fixado).strip() in {"", "NA"}:
        raise SystemExit("O teste só é anotado depois de fixado o pré-registro (`preregistro_fixado_em` "
                         "em estudo.yaml). Anotar o teste já mede a H1.")


def ler_selecoes(estudo, split: str, selecoes: list[str], usuarios: int | None, semente: int) -> dict[str, pd.DataFrame]:
    """Seleções da 02_alvo, opcionalmente restritas a uma amostra fixa de usuários."""
    dfs = {sel: pd.read_csv(estudo.dados("02_alvo") / f"{split}_{sel}.csv") for sel in selecoes}
    if usuarios:
        todos = pd.Series(sorted(dfs[selecoes[0]]["User_ID"].unique()))
        amostra = set(todos.sample(min(usuarios, len(todos)), random_state=semente))
        dfs = {sel: df[df["User_ID"].isin(amostra)].reset_index(drop=True) for sel, df in dfs.items()}
    return dfs


def anotar(estudo, condicao: str, encoder: str, semente: int, split: str, selecoes: list[str],
           usuarios: int | None, dispositivo: str, batch: int, variante: str | None = None) -> dict:
    config = estudo.config("experimento")
    sintomas = config["sintomas"]
    max_tokens = estudo.config("encoders")["treino"]["max_tokens"]
    origem = pasta_modelo(estudo, condicao, encoder, semente, variante)
    clf, tok, info = carregar_classificador(origem, dispositivo)

    dfs = ler_selecoes(estudo, split, selecoes, usuarios, config["alvo"]["semente"])
    posts = (pd.concat(dfs.values())
             .drop_duplicates(["User_ID", "Post_ID"])
             .sort_values(["User_ID", "Post_ID"]).reset_index(drop=True))

    # Ordena por comprimento para lotes com menos padding; desfaz a ordem depois.
    ordem = np.argsort(posts["Text"].str.len().to_numpy(), kind="stable")
    inicio = time.perf_counter()
    probs = np.empty((len(posts), len(sintomas)), dtype=np.float32)
    probs[ordem] = inferir(clf, tok, posts["Text"].iloc[ordem].tolist(), max_tokens,
                           batch=batch, dispositivo=dispositivo)["probs"]
    segundos = time.perf_counter() - inicio

    saida = (estudo.dados("05_anotacao")
             / f"{condicao}_{encoder}{sufixo_c1(estudo)}{f'-{variante}' if variante else ''}_s{semente}")
    saida.mkdir(parents=True, exist_ok=True)
    colunas_p = [f"p_{s}" for s in sintomas]
    anotados = pd.concat([posts[["User_ID", "Post_ID", "relevancia"]],
                          pd.DataFrame(probs, columns=colunas_p).round(5)], axis=1)
    anotados.to_csv(saida / f"{split}_posts.csv.gz", index=False)

    limiares = np.array([info["limiares"][s] for s in sintomas])
    for sel, df in dfs.items():
        d = df[["User_ID", "Post_ID", "Diagnosed_YN"]].merge(anotados, on=["User_ID", "Post_ID"])
        acima = pd.DataFrame(d[colunas_p].to_numpy() >= limiares, columns=[f"frac_{s}" for s in sintomas])
        d = pd.concat([d, acima], axis=1).rename(columns={f"p_{s}": f"media_{s}" for s in sintomas})
        (d.groupby(["User_ID", "Diagnosed_YN"])[[f"media_{s}" for s in sintomas] + [f"frac_{s}" for s in sintomas]]
         .mean().reset_index().to_csv(saida / f"{split}_usuarios_{sel}.csv", index=False))

    meta = {
        "condicao": condicao, "variante": variante, "encoder": encoder, "semente": semente, "split": split,
        "modelo": str(estudo.relativo(origem)), "limiares": info["limiares"], "selecoes": selecoes,
        "amostra_usuarios": usuarios, "usuarios": int(posts["User_ID"].nunique()), "posts_anotados": len(posts),
        "segundos": round(segundos, 1), "dispositivo": dispositivo,
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                 cwd=RAIZ).stdout.strip() or None,
        "gravado_em": datetime.now().isoformat(timespec="seconds"),
    }
    (saida / f"{split}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"  {condicao}/{encoder} s{semente} {split}: {meta['usuarios']} usuários, {len(posts):,} posts, "
          f"{segundos:.0f} s -> {estudo.relativo(saida)}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condicao", choices=list(CONDICOES), required=True)
    parser.add_argument("--encoder", help="padrão: o encoder pré-registrado")
    parser.add_argument("--variante", help="só C2: sufixo da variante do aad.py (ex. rel7)")
    parser.add_argument("--semente", default="all")
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--selecao", default="all", help="gpt, recentes, aleatorios ou all")
    parser.add_argument("--usuarios", type=int, help="amostra fixa de N usuários (teste rápido)")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    estudo = Estudo.carregar("EX01")
    if args.split == "test":
        exigir_preregistro_fixado(estudo)
    encoder = args.encoder or estudo.ler_estado("selecao_encoder")["encoder"]
    sementes = estudo.config("experimento")["sementes"] if args.semente == "all" else [int(args.semente)]
    selecoes = estudo.config("experimento")["alvo"]["selecao"] if args.selecao == "all" else [args.selecao]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    for semente in sementes:
        anotar(estudo, args.condicao, encoder, semente, args.split, selecoes, args.usuarios, dispositivo, args.batch,
               args.variante)


if __name__ == "__main__":
    main()
