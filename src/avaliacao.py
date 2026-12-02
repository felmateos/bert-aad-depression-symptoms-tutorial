"""Etapa 06_avaliacao: avaliações A (por sintoma) e B (por usuário) e as regras de decisão.

Toda avaliação no teste passa por `exigir_selecao`, que recusa rodar antes de
a escolha do encoder estar gravada, e pelo `fixado em` da nota de Hipóteses.
É o pré-registro imposto por código. Protocolo: seções 2 a 4 de
`EX01 - Hipóteses e Análise`; parâmetros em `experimento.yaml` › `avaliacao`.

A partir da raiz do repositório:

    S=src/avaliacao.py
    python "$S" --split train      # descritivo: validação cruzada aninhada nos usuários de treino
    python "$S" --split test       # classificador ajustado no treino, avaliado uma vez no teste

Cada anotador é uma pasta de `05_anotacao` sem o `_s<semente>` (ex.
`c1_bertimbau`, `c2_bertimbau-rel7`). Comparações cujas anotações faltam são
puladas com aviso. Grava em `06_avaliacao/<split>/`:

- `classificador_usuarios.csv`: Avaliação B por anotador, semente e seleção
  (AUC, F1 macro, limiar, configuração escolhida, piso com rótulos embaralhados).
- `sintomas.csv`: Avaliação A, δ de Cliff por anotador, semente, seleção e sintoma, com IC.
- `comparacoes.csv`: por hipótese, semente e seleção, ΔAUC e Δδ com IC, p e p ajustados.
- `decisoes.csv`: por hipótese e seleção, se a regra passa nas 3 sementes.
- `previsoes_usuarios.csv.gz`: probabilidade do classificador por usuário avaliado.
- `meta.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]  # raiz do repositório
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os  # noqa: E402

# scikit-learn >= 1.8 deprecou `penalty` em favor de `l1_ratio`, mas `penalty` ainda é
# respeitado e é o que funciona nas versões anteriores (o cluster pode ter outra). Os
# avisos saem também dos processos paralelos do joblib, que herdam esta variável.
os.environ.setdefault("PYTHONWARNINGS", "ignore:'penalty' was deprecated:FutureWarning,"
                                        "ignore:Inconsistent values:UserWarning")
warnings.filterwarnings("ignore", message="'penalty' was deprecated", category=FutureWarning)
warnings.filterwarnings("ignore", message="Inconsistent values", category=UserWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import estatistica  # noqa: E402
from estudo import Estudo  # noqa: E402

NOME_ESTADO = "selecao_encoder"


def registrar(estudo, nome: str, dados: dict) -> None:
    """Grava uma escolha feita na validação em `estado/<nome>.yaml`. Não sobrescreve."""
    if estudo.estado_path(nome).exists():
        raise RuntimeError(
            f"{estudo.relativo(estudo.estado_path(nome))} já existe. "
            "Mudar a escolha é desvio: registre no Registro de Decisões e apague o arquivo à mão."
        )
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip() or None
    estudo.gravar_estado(
        {**dados, "gravado_em": datetime.now().isoformat(timespec="seconds"), "commit": commit},
        nome=nome,
    )


def registrar_selecao(estudo, encoder: str, metrica: str, valores: dict) -> None:
    """Grava a escolha do encoder feita na validação."""
    registrar(estudo, NOME_ESTADO, {"encoder": encoder, "metrica": metrica, "valores_validacao": valores})


def exigir_selecao(estudo) -> dict:
    """Devolve a escolha gravada ou falha se ela ainda não existe."""
    selecao = estudo.ler_estado(NOME_ESTADO)
    if not selecao:
        raise RuntimeError(
            "Escolha do encoder ainda não gravada. Rode a seleção na validação "
            "(registrar_selecao) antes de qualquer avaliação no teste."
        )
    return selecao


# --- features por usuário -------------------------------------------------------

class Anotacoes:
    """Lê as anotações por post uma vez e agrega por usuário para cada seleção da `02_alvo`."""

    def __init__(self, estudo, sintomas: list[str], estatisticas: list[str]):
        self.estudo, self.sintomas, self.estatisticas = estudo, sintomas, estatisticas
        self._selecoes: dict[tuple, pd.DataFrame] = {}

    def pasta(self, anotador: str, semente: int) -> Path:
        return self.estudo.dados("05_anotacao") / f"{anotador}_s{semente}"

    def existe(self, anotador: str, semente: int, splits: list[str]) -> bool:
        return all((self.pasta(anotador, semente) / f"{s}_posts.csv.gz").exists() for s in splits)

    def selecao(self, split: str, selecao: str) -> pd.DataFrame:
        if (split, selecao) not in self._selecoes:
            df = pd.read_csv(self.estudo.dados("02_alvo") / f"{split}_{selecao}.csv",
                             usecols=["User_ID", "Post_ID", "Diagnosed_YN"])
            self._selecoes[(split, selecao)] = df
        return self._selecoes[(split, selecao)]

    def features(self, anotador: str, semente: int, split: str, selecoes: list[str]) -> dict[str, pd.DataFrame]:
        """{seleção: DataFrame por usuário com `y` (1 = diagnosticado) e as features}."""
        pasta = self.pasta(anotador, semente)
        limiares = json.loads((pasta / f"{split}_meta.json").read_text())["limiares"]
        colunas_p = [f"p_{s}" for s in self.sintomas]
        posts = pd.read_csv(pasta / f"{split}_posts.csv.gz", usecols=["User_ID", "Post_ID", *colunas_p])
        saida = {}
        for sel in selecoes:
            d = self.selecao(split, sel).merge(posts, on=["User_ID", "Post_ID"], how="left")
            if d[colunas_p].isna().any().any():
                raise RuntimeError(f"{pasta.name}: posts da seleção {split}_{sel} sem anotação")
            g = d.groupby("User_ID")
            partes = {}
            for s in self.sintomas:
                p = f"p_{s}"
                if "media" in self.estatisticas:
                    partes[f"media_{s}"] = g[p].mean()
                if "p90" in self.estatisticas:
                    partes[f"p90_{s}"] = g[p].quantile(0.9)
                if "dp" in self.estatisticas:
                    partes[f"dp_{s}"] = g[p].std(ddof=0)
                if "frac" in self.estatisticas:
                    partes[f"frac_{s}"] = (d[p] >= limiares[s]).groupby(d["User_ID"]).mean()
            f = pd.DataFrame(partes)
            f.insert(0, "y", (g["Diagnosed_YN"].first() == "yes").astype(int))
            saida[sel] = f.sort_index()
        return saida


# --- Avaliação B: classificador de usuários ---------------------------------------

def grade(cfg: dict) -> dict:
    return {"logisticregression__penalty": cfg["grade"]["penalty"],
            "logisticregression__C": cfg["grade"]["C"],
            "logisticregression__class_weight": cfg["grade"]["class_weight"]}


def limiar_f1(y, p) -> float:
    """Limiar de maior F1 macro, numa grade de 0,01 a 0,99."""
    candidatos = np.round(np.arange(0.01, 1.0, 0.01), 2)
    f1 = [f1_score(y, p >= t, average="macro", zero_division=0) for t in candidatos]
    return float(candidatos[int(np.argmax(f1))])


def ajustar_classificador(X, y, cfg: dict, semente: int) -> tuple[object, float, dict]:
    """Pipeline padronização + regressão logística, escolhido por validação cruzada no treino.

    Devolve (modelo reajustado no treino inteiro, limiar do F1, info da escolha).
    """
    base = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", max_iter=2000))
    cv = StratifiedKFold(cfg["particoes"], shuffle=True, random_state=semente)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        busca = GridSearchCV(base, grade(cfg), scoring=cfg["escolha"], cv=cv, n_jobs=-1, refit=True).fit(X, y)
        oof = cross_val_predict(clone(busca.best_estimator_), X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    limiar = limiar_f1(y, oof)
    info = {k.split("__")[1]: v for k, v in busca.best_params_.items()}
    return busca.best_estimator_, limiar, {**info, "cv_auc": float(busca.best_score_)}


def prever_usuarios(treino: pd.DataFrame, avaliados: pd.DataFrame | None, cfg: dict, semente: int,
                    embaralhar: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """Probabilidades e decisões nos usuários avaliados.

    Com `avaliados` (teste), ajusta no treino e prevê uma vez. Sem (treino,
    descritivo), validação cruzada aninhada: cada partição externa ajusta (com
    a própria busca e limiar) nas outras e prevê a sua. `embaralhar` permuta os
    rótulos de treino (piso).
    """
    X, y = treino.drop(columns="y").to_numpy(), treino["y"].to_numpy()
    if embaralhar:
        y = np.random.default_rng(semente).permutation(y)
    if avaliados is not None:
        modelo, limiar, info = ajustar_classificador(X, y, cfg, semente)
        p = modelo.predict_proba(avaliados.drop(columns="y").to_numpy())[:, 1]
        return p, p >= limiar, {**info, "limiar": limiar}
    p, decisao, infos = np.empty(len(y)), np.empty(len(y), dtype=bool), []
    externo = StratifiedKFold(cfg["particoes"], shuffle=True, random_state=semente + 1)
    for dentro, fora in externo.split(X, y):
        modelo, limiar, info = ajustar_classificador(X[dentro], y[dentro], cfg, semente)
        p[fora] = modelo.predict_proba(X[fora])[:, 1]
        decisao[fora] = p[fora] >= limiar
        infos.append({**info, "limiar": limiar})
    resumo = {k: (infos[0][k] if all(i[k] == infos[0][k] for i in infos) else "varia")
              for k in ["penalty", "C", "class_weight"]}
    return p, decisao, {**resumo, "limiar": float(np.mean([i["limiar"] for i in infos])),
                        "cv_auc": float(np.mean([i["cv_auc"] for i in infos]))}


# --- execução ---------------------------------------------------------------------

def avaliar(estudo, split: str, sementes: list[int] | None = None, reamostras: int | None = None) -> dict:
    config = estudo.config("experimento")
    sintomas, selecoes = config["sintomas"], config["alvo"]["selecao"]
    av = config["avaliacao"]
    cfg_cls = av["classificador_usuarios"]
    sementes = sementes or config["sementes"]
    reamostras = reamostras or av["bootstrap_reamostras"]
    splits = ["train"] if split == "train" else ["train", "test"]

    leitor = Anotacoes(estudo, sintomas, cfg_cls["estatisticas"])
    comparacoes = [c for c in av["comparacoes"]
                   if all(leitor.existe(c[lado], s, splits) for lado in ("base", "alvo") for s in sementes)]
    for c in av["comparacoes"]:
        if c not in comparacoes:
            print(f"  aviso: {c['hipotese']} pulada, faltam anotações de {c['base']} ou {c['alvo']} ({split})")
    anotadores = sorted({c[lado] for c in comparacoes for lado in ("base", "alvo")})

    inicio = time.perf_counter()
    linhas_b, linhas_a, previsoes = [], [], {}
    for anotador in anotadores:
        for semente in sementes:
            treino = leitor.features(anotador, semente, "train", selecoes)
            teste = leitor.features(anotador, semente, "test", selecoes) if split == "test" else None
            for sel in selecoes:
                avaliados = teste[sel] if teste else treino[sel]
                fora = teste[sel] if teste else None
                p, decisao, info = prever_usuarios(treino[sel], fora, cfg_cls, cfg_cls["semente"])
                p_piso, _, _ = prever_usuarios(treino[sel], fora, cfg_cls, cfg_cls["semente"], embaralhar=True)
                y = avaliados["y"].to_numpy()
                medias = [f"media_{s}" for s in sintomas]
                previsoes[(anotador, semente, sel)] = pd.DataFrame(
                    {"p": p, "decisao": decisao, "y": y}, index=avaliados.index).join(avaliados[medias])
                linhas_b.append({
                    "anotador": anotador, "semente": semente, "selecao": sel, "usuarios": len(y),
                    "diagnosticados": int(y.sum()), "auc": roc_auc_score(y, p),
                    "f1_macro": f1_score(y, decisao, average="macro"),
                    "auc_piso_embaralhado": roc_auc_score(y, p_piso), **info})
                M = avaliados[medias].to_numpy()
                rng = np.random.default_rng(av["semente_bootstrap"])
                deltas = np.array([2 * estatistica.auc_colunas(y[idx], M[idx]) - 1
                                   for idx in (rng.integers(0, len(y), len(y)) for _ in range(reamostras))])
                ic = estatistica.resumo_bootstrap(deltas)
                pontual = 2 * estatistica.auc_colunas(y, M) - 1
                for j, s in enumerate(sintomas):
                    linhas_a.append({"anotador": anotador, "semente": semente, "selecao": sel, "sintoma": s,
                                     "delta": pontual[j],
                                     "ic_inf": ic["ic_inf"][j], "ic_sup": ic["ic_sup"][j]})
                print(f"  {anotador} s{semente} {sel}: AUC {linhas_b[-1]['auc']:.3f}, "
                      f"F1 {linhas_b[-1]['f1_macro']:.3f} ({time.perf_counter() - inicio:.0f} s)")

    linhas_c = comparar(comparacoes, previsoes, sementes, selecoes, sintomas, av, reamostras)
    tabela_c = pd.DataFrame(linhas_c)
    decisoes = decidir(tabela_c, comparacoes, av) if len(tabela_c) else pd.DataFrame()

    saida = estudo.dados("06_avaliacao") / split
    saida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas_b).to_csv(saida / "classificador_usuarios.csv", index=False)
    pd.DataFrame(linhas_a).to_csv(saida / "sintomas.csv", index=False)
    tabela_c.to_csv(saida / "comparacoes.csv", index=False)
    decisoes.to_csv(saida / "decisoes.csv", index=False)
    pd.concat({k: v.drop(columns=[c for c in v if c.startswith("media_")]) for k, v in previsoes.items()},
              names=["anotador", "semente", "selecao", "User_ID"]).to_csv(saida / "previsoes_usuarios.csv.gz")
    meta = {"split": split, "sementes": sementes, "selecoes": selecoes, "reamostras": reamostras,
            "comparacoes": comparacoes, "anotadores": anotadores, "classificador_usuarios": cfg_cls,
            "segundos": round(time.perf_counter() - inicio, 1),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                     cwd=RAIZ).stdout.strip() or None,
            "gravado_em": datetime.now().isoformat(timespec="seconds")}
    (saida / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"  -> {estudo.relativo(saida)} ({meta['segundos']:.0f} s)")
    return {"classificador": pd.DataFrame(linhas_b), "sintomas": pd.DataFrame(linhas_a),
            "comparacoes": tabela_c, "decisoes": decisoes}


def comparar(comparacoes: list[dict], previsoes: dict, sementes: list[int], selecoes: list[str],
             sintomas: list[str], av: dict, reamostras: int) -> list[dict]:
    """ΔAUC e Δδ por hipótese, semente e seleção; Holm entre seleções (e sintomas) por hipótese e semente."""
    linhas = []
    for c in comparacoes:
        for semente in sementes:
            bloco = []
            for sel in selecoes:
                base, alvo = previsoes[(c["base"], semente, sel)], previsoes[(c["alvo"], semente, sel)]
                if not base.index.equals(alvo.index):
                    raise RuntimeError(f"{c['hipotese']}: usuários diferentes entre {c['base']} e {c['alvo']}")
                y = base["y"].to_numpy()
                medias = [f"media_{s}" for s in sintomas]
                cols_b = base[["p", *medias]].to_numpy() if c["sintomas"] else base[["p"]].to_numpy()
                cols_a = alvo[["p", *medias]].to_numpy() if c["sintomas"] else alvo[["p"]].to_numpy()
                difs = estatistica.bootstrap_pareado(y, cols_b, cols_a, n=reamostras, semente=av["semente_bootstrap"])
                difs[:, 1:] *= 2                                   # Δδ = 2 · ΔAUC da média do sintoma
                r = estatistica.resumo_bootstrap(difs)
                pontual = estatistica.auc_colunas(y, cols_a) - estatistica.auc_colunas(y, cols_b)
                pontual[1:] *= 2
                linha = {"hipotese": c["hipotese"], "categoria": c["categoria"], "base": c["base"],
                         "alvo": c["alvo"], "semente": semente, "selecao": sel,
                         "delta_auc": pontual[0], "delta_auc_ic_inf": r["ic_inf"][0],
                         "delta_auc_ic_sup": r["ic_sup"][0], "delta_auc_p": r["p"][0],
                         "delong_p": estatistica.delong_pareado(y, base["p"], alvo["p"])["p"]}
                if c["sintomas"]:
                    for j, s in enumerate(sintomas, start=1):
                        linha.update({f"delta_delta_{s}": pontual[j], f"delta_delta_{s}_ic_inf": r["ic_inf"][j],
                                      f"delta_delta_{s}_ic_sup": r["ic_sup"][j], f"delta_delta_{s}_p": r["p"][j]})
                bloco.append(linha)
            linhas.extend(bloco)
    return ajustar_holm(linhas, sintomas)


def familia(linha: dict) -> str:
    """Família de correção: cada hipótese do desenho sozinha; as da condução, juntas."""
    return "conducao" if linha["categoria"] == "conducao" else linha["hipotese"]


def ajustar_holm(linhas: list[dict], sintomas: list[str]) -> list[dict]:
    """Holm por família e semente: sobre os p da ΔAUC (seleções × hipóteses da família) e,
    à parte, sobre os p dos Δδ (sintomas × seleções × hipóteses com sintomas)."""
    grupos: dict[tuple, list[dict]] = {}
    for linha in linhas:
        grupos.setdefault((familia(linha), linha["semente"]), []).append(linha)
    for grupo in grupos.values():
        for linha, p in zip(grupo, estatistica.holm([l["delta_auc_p"] for l in grupo])):
            linha["delta_auc_p_holm"] = p
        chaves = [(l, s) for l in grupo for s in sintomas if f"delta_delta_{s}_p" in l]
        if chaves:
            for (l, s), p in zip(chaves, estatistica.holm([l[f"delta_delta_{s}_p"] for l, s in chaves])):
                l[f"delta_delta_{s}_p_holm"] = p
    return linhas


def decidir(tabela: pd.DataFrame, comparacoes: list[dict], av: dict) -> pd.DataFrame:
    """Aplica a regra de cada hipótese por semente e exige as 3 sementes, em cada seleção."""
    sintomas_cols = [c[:-len("_p_holm")] for c in tabela.columns if c.startswith("delta_delta_") and c.endswith("_p_holm")]
    t = tabela.copy()
    t["auc_passa"] = ((t["delta_auc_p_holm"] <= av["alfa_auc_unilateral"])
                      & (t["delta_auc"] >= av["delta_auc_minimo"]))
    if sintomas_cols:
        n_sintomas = sum(((t[f"{s}_p_holm"] <= av["alfa"]) & (t[s] > 0)).astype(int) for s in sintomas_cols)
        t["sintomas_significantes"] = n_sintomas
    com_sintomas = {c["hipotese"]: c["sintomas"] for c in comparacoes}
    t["passa"] = [r["auc_passa"] and (not com_sintomas[r["hipotese"]]
                                      or r["sintomas_significantes"] >= av["sintomas_minimos_h1"])
                  for _, r in t.iterrows()]
    agg = {"categoria": ("categoria", "first"), "sementes": ("semente", "count"),
           "sementes_que_passam": ("passa", "sum"), "delta_auc_media": ("delta_auc", "mean")}
    if sintomas_cols:
        agg["sintomas_significantes_min"] = ("sintomas_significantes", "min")
    d = t.groupby(["hipotese", "selecao"], sort=False).agg(**agg).reset_index()
    d["decisao"] = np.where(d["sementes_que_passam"] == d["sementes"], "rejeita H0", "não rejeita H0")
    return d


def exigir_preregistro_fixado(estudo) -> None:
    from anotacao import exigir_preregistro_fixado as exigir
    exigir(estudo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--semente", default="all")
    parser.add_argument("--reamostras", type=int, help="padrão: avaliacao.bootstrap_reamostras")
    args = parser.parse_args()

    estudo = Estudo.carregar("EX01")
    if args.split == "test":
        exigir_selecao(estudo)
        exigir_preregistro_fixado(estudo)
    sementes = None if args.semente == "all" else [int(args.semente)]
    r = avaliar(estudo, args.split, sementes, args.reamostras)
    pd.set_option("display.width", 200)
    if len(r["decisoes"]):
        print(r["decisoes"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
