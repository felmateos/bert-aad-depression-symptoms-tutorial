"""Etapas 00_origem e 02_alvo.

- Origem: lê os splits com controles do BDI-Sen, mantém os sintomas de
  `experimento.yaml` e gera, por sentença, um rótulo e uma máscara por sintoma
  (decisões D1 a D6 de `notebooks/00_eda_bdisen_treino.ipynb`).
- Alvo: k posts por usuário do SetembroBR por três seleções (k maiores notas
  do GPT, k mais recentes, k aleatórios), com menções removidas e entidades
  HTML decodificadas, em treino e teste. O pool não rotulado do AAD vem da
  seleção do GPT nos usuários de treino; o pareamento de comprimento com a
  origem é feito no AAD.
- Amostras da EDA (D7): de cada treino sai uma amostra aleatória estratificada,
  com tamanho para 95% de confiança e 5% de erro. A EDA só vê a amostra e o
  pipeline só vê o complemento (`textos_eda_origem`, `usuarios_eda_alvo`).
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from estudo import compartilhado

SPLITS = ("train", "val", "test")
ALVO_TREINO = {"D": "train_D_SetembroBR_v6.csv", "controle": "train_D_c_SetembroBR_v6.csv"}
ALVO_TESTE = {"D": "test_D_SetembroBR_v6.csv", "controle": "test_D_c_SetembroBR_v6.csv"}
RELEVANCIA_TREINO = ("SetembroBR - Relevancia", "train_D_relevancia_1to10_all.pkl")
RELEVANCIA_TESTE = ("SetembroBR - Relevancia", "teste_D_relevancia_1to10.pkl")
ENTIDADE_HTML = re.compile(r"&(\w+),")  # o corpus troca o `;` das entidades por vírgula (`&lt,3`)


def ler_bdisen(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(linha) for linha in f]


# --- amostras da EDA (D7) -------------------------------------------------------

def tamanho_amostra(populacao: int, confianca: float = 0.95, erro: float = 0.05, p: float = 0.5) -> int:
    """Cochran para proporção, com correção para população finita."""
    z = NormalDist().inv_cdf(1 - (1 - confianca) / 2)
    n0 = z**2 * p * (1 - p) / erro**2
    return math.ceil(n0 / (1 + (n0 - 1) / populacao))


def amostra_estratificada(estratos: pd.Series, n: int, semente: int) -> list:
    """Índices sorteados com alocação proporcional (maiores restos) e sem reposição."""
    tamanhos = estratos.value_counts().sort_index()
    cotas = tamanhos / tamanhos.sum() * n
    alocacao = cotas.astype(int)
    restos = (cotas - alocacao).sort_values(ascending=False)
    alocacao[restos.index[: n - alocacao.sum()]] += 1

    sorteados = []
    for estrato, k in alocacao.items():
        membros = estratos.index[estratos == estrato].sort_values()  # independe da ordem de leitura
        sorteados += pd.Series(membros).sample(k, random_state=semente).tolist()
    return sorteados


def textos_eda_origem(estudo) -> set[str]:
    """Textos únicos do treino do BDI-Sen sorteados para a EDA, por tipo.

    A unidade é o texto, não o registro: as cópias de um texto duplicado (D6)
    ficam todas do mesmo lado.
    """
    config = estudo.config("experimento")
    eda = config["eda"]
    caminho = compartilhado("corpora", "BDI-Sen", config["origem"]["splits"].format(split="train"))
    tipo = {}
    for registro in ler_bdisen(caminho):
        bdi = any(a.get("type") != "control" for a in registro["annotations"])
        tipo[registro["sentence"]] = "bdi" if bdi or tipo.get(registro["sentence"]) == "bdi" else "control"
    tipo = pd.Series(tipo)
    n = tamanho_amostra(len(tipo), eda["confianca"], eda["erro"])
    return set(amostra_estratificada(tipo, n, eda["semente"]))


def usuarios_eda_alvo(estudo) -> set[str]:
    """Usuários do treino do SetembroBR sorteados para a EDA, por classe."""
    eda = estudo.config("experimento")["eda"]
    classe = pd.concat([
        pd.read_csv(compartilhado("corpora", "SetembroBR", arquivo), sep=";", usecols=["User_ID"],
                    encoding="utf-8-sig").assign(classe=c)
        for c, arquivo in ALVO_TREINO.items()
    ]).set_index("User_ID")["classe"]
    n = tamanho_amostra(len(classe), eda["confianca"], eda["erro"])
    return set(amostra_estratificada(classe, n, eda["semente"]))


def ler_alvo_treino(usuarios: set[str]) -> pd.DataFrame:
    """Linhas (uma por usuário) dos arquivos de treino do SetembroBR, só dos `usuarios`."""
    partes = []
    for arquivo in ALVO_TREINO.values():
        for chunk in pd.read_csv(compartilhado("corpora", "SetembroBR", arquivo), sep=";",
                                 encoding="utf-8-sig", chunksize=1000):
            partes.append(chunk[chunk["User_ID"].isin(usuarios)])
    return pd.concat(partes, ignore_index=True)


def ler_relevancia_treino(usuarios: set[str]) -> pd.DataFrame:
    """Nota de relevância do GPT por postagem, só dos `usuarios` do treino.

    Uma linha por postagem (`User_ID`, `Post_ID`, `relevancia`). As listas
    `Text`/`label` do pickle seguem a ordem das postagens do CSV original
    (conferido na amostra da EDA), então `Post_ID` é a posição, igual à do
    `expandir_postagens` do notebook. Rótulo fora de 0 a 10 ou que não é
    número (o GPT às vezes devolveu o próprio tweet) vira NaN. O arquivo de
    teste não é lido.
    """
    rel = pd.read_pickle(compartilhado("corpora", *RELEVANCIA_TREINO))
    rel = rel.loc[rel["User_ID"].isin(usuarios), ["User_ID", "label"]].explode("label")
    rel.insert(1, "Post_ID", rel.groupby("User_ID").cumcount())
    nota = pd.to_numeric(rel.pop("label").str.strip(), errors="coerce")
    rel["relevancia"] = nota.where(nota.between(0, 10))
    return rel.reset_index(drop=True)


def scores_relevancia(relevancia: pd.DataFrame, n_posts: int, ks: list[int], limiar: float,
                      repeticoes: int, semente: int) -> pd.DataFrame:
    """Scores por usuário sobre subamostras de tamanho fixo das notas do GPT.

    Cada repetição sorteia `n_posts` notas válidas do usuário e calcula a média
    das k maiores (`top<k>`) e a fração com nota >= `limiar`; o score é a média
    das repetições. O tamanho fixo tira o efeito do tamanho da timeline: sem
    ele, o top-k cresce com o número de postagens (Spearman ~0,65 na amostra
    da EDA).
    """
    rng = np.random.default_rng(semente)
    linhas = {}
    for usuario, notas in relevancia.dropna(subset=["relevancia"]).groupby("User_ID")["relevancia"]:
        notas = notas.to_numpy()
        if len(notas) < n_posts:
            raise ValueError(f"{usuario} tem {len(notas)} notas válidas, menos que n_posts={n_posts}")
        sub = np.sort([rng.choice(notas, n_posts, replace=False) for _ in range(repeticoes)], axis=1)
        linhas[usuario] = {**{f"top{k}": sub[:, -k:].mean() for k in ks},
                           f"frac_{limiar:g}": (sub >= limiar).mean()}
    return pd.DataFrame.from_dict(linhas, orient="index").rename_axis("User_ID")


def montar_origem(registros: list[dict], sintomas: list[str]) -> tuple[pd.DataFrame, dict]:
    """Uma linha por texto único, com `y_<sintoma>` e `m_<sintoma>`.

    - D1: positivo = `label` (relevância); a severidade é ignorada.
    - D2: `m_<sintoma>` = 1 só onde o sintoma foi anotado. Controles são
      negativos anotados para todos os sintomas.
    - D6: cópias do mesmo texto viram uma linha, unindo as anotações. Se as
      cópias discordam no mesmo sintoma, ele fica mascarado (desconhecido).
    """
    por_texto: dict[str, dict] = {}
    for registro in registros:
        texto = registro["sentence"]
        item = por_texto.setdefault(texto, {"bdi": False, "controle": False, "rotulos": {}})
        for anot in registro["annotations"]:
            if anot.get("type") == "control":
                item["controle"] = True
                continue
            item["bdi"] = True
            if anot["symptom"] in sintomas:
                item["rotulos"].setdefault(anot["symptom"], set()).add(int(anot["label"]))

    linhas, conflitos = [], 0
    for texto, item in por_texto.items():
        linha = {"sentence": texto, "tipo": "bdi" if item["bdi"] else "control"}
        for s in sintomas:
            valores = item["rotulos"].get(s, set())
            if not item["bdi"]:
                y, m = 0, 1
            elif len(valores) == 1:
                y, m = next(iter(valores)), 1
            else:
                conflitos += len(valores) > 1
                y, m = 0, 0
            linha[f"y_{s}"], linha[f"m_{s}"] = y, m
        linhas.append(linha)

    df = pd.DataFrame(linhas)
    resumo = {
        "registros": len(registros),
        "textos_unicos": len(df),
        "duplicatas_removidas": len(registros) - len(df),
        "conflitos_mascarados": conflitos,
    }
    return df, resumo


def gerar_origem(estudo) -> dict:
    """Grava `00_origem/<split>.csv` e `00_origem/resumo.json`.

    O treino gravado é o complemento da amostra da EDA (D7). Do treino, o
    resumo traz positivos e anotados por sintoma. De validação e teste, só
    contagens de instâncias (regra do estudo: a distribuição deles não é
    conhecida a priori).
    """
    config = estudo.config("experimento")
    sintomas = config["sintomas"]
    padrao = config["origem"]["splits"]
    saida = estudo.dados("00_origem")
    saida.mkdir(parents=True, exist_ok=True)

    resumo = {"sintomas": sintomas}
    for split in SPLITS:
        registros = ler_bdisen(compartilhado("corpora", "BDI-Sen", padrao.format(split=split)))
        df, info = montar_origem(registros, sintomas)
        if split == "train":
            eda = df["sentence"].isin(textos_eda_origem(estudo))
            info["apartados_eda"] = int(eda.sum())
            df = df[~eda].reset_index(drop=True)
            info["textos_treino"] = len(df)
        df.to_csv(saida / f"{split}.csv", index=False)
        if split == "train":
            info["por_sintoma"] = {
                s: {"positivos": int(df[f"y_{s}"].sum()), "anotados_bdi": int(df.loc[df["tipo"] == "bdi", f"m_{s}"].sum())}
                for s in sintomas
            }
            info["bdi_sem_nenhum_sintoma_anotado"] = int(
                (df.loc[df["tipo"] == "bdi", [f"m_{s}" for s in sintomas]].sum(axis=1) == 0).sum()
            )
        resumo[split] = info

    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    return resumo


def carregar_origem(estudo, split: str) -> tuple[pd.DataFrame, list[str]]:
    """Lê um split da 00_origem e devolve o DataFrame e a lista de sintomas."""
    sintomas = estudo.config("experimento")["sintomas"]
    return pd.read_csv(estudo.dados("00_origem") / f"{split}.csv"), sintomas


# --- 02_alvo --------------------------------------------------------------------

def normalizar_posts(textos: pd.Series) -> pd.Series:
    """Tira os `@` das menções anonimizadas, decodifica entidades HTML e normaliza espaços.

    As menções somem em vez de virar `@USER`: o BDI-Sen não tem menções, e
    qualquer marcador seria uma pista de domínio para o discriminador.
    """
    return (textos.astype(str)
            .str.replace("@", "", regex=False)
            .str.replace(ENTIDADE_HTML, r"&\1;", regex=True)
            .map(html.unescape)
            .str.split().str.join(" "))


def selecionar_posts(posts: pd.DataFrame, k: int, metodo: str, semente: int) -> pd.DataFrame:
    """Até `k` posts por usuário.

    - `gpt`: as k maiores notas de relevância, empates desfeitos ao acaso.
    - `recentes`: os k últimos (as timelines vão do mais antigo ao mais recente).
    - `aleatorios`: k sorteados.
    """
    if metodo == "gpt":
        ordem = posts.sample(frac=1, random_state=semente).sort_values(
            ["User_ID", "relevancia"], ascending=[True, False], kind="stable")
    elif metodo == "recentes":
        ordem = posts.sort_values(["User_ID", "Post_ID"], ascending=[True, False])
    elif metodo == "aleatorios":
        ordem = posts.sample(frac=1, random_state=semente).sort_values("User_ID", kind="stable")
    else:
        raise ValueError(f"Método de seleção desconhecido: {metodo}")
    return ordem.groupby("User_ID").head(k).sort_values(["User_ID", "Post_ID"]).reset_index(drop=True)


def posts_alvo(arquivos: dict, relevancia: tuple, excluir: set[str], usuarios_por_lote: int = 500):
    """Gera, por lote de usuários, um post por linha com a nota do GPT.

    Só posts válidos: não vazios depois de `normalizar_posts` e com nota de 0 a
    10. Confere que a lista de notas de cada usuário tem o mesmo tamanho da
    timeline do CSV (casamento por posição, como em `ler_relevancia_treino`).
    """
    rel = pd.read_pickle(compartilhado("corpora", *relevancia)).set_index("User_ID")["label"]
    for arquivo in arquivos.values():
        for lote in pd.read_csv(compartilhado("corpora", "SetembroBR", arquivo), sep=";", encoding="utf-8-sig",
                                chunksize=usuarios_por_lote):
            lote = lote[~lote["User_ID"].isin(excluir)]
            if lote.empty:
                continue
            posts = lote.assign(Text=lote["Text"].astype(str).str.split(" # ")).explode("Text")
            posts.insert(1, "Post_ID", posts.groupby("User_ID").cumcount())
            notas = rel.loc[lote["User_ID"]]
            if (notas.str.len().to_numpy() != lote["Text"].astype(str).str.split(" # ").str.len().to_numpy()).any():
                raise ValueError(f"Notas e timeline com tamanhos diferentes em {arquivo}")
            nota = pd.to_numeric(notas.explode().str.strip(), errors="coerce").to_numpy()
            posts["relevancia"] = np.where((nota >= 0) & (nota <= 10), nota, np.nan)
            posts["Text"] = normalizar_posts(posts["Text"])
            yield posts[(posts["Text"] != "") & posts["relevancia"].notna()].reset_index(drop=True)


def gerar_alvo(estudo) -> dict:
    """Grava `02_alvo/<split>_<metodo>.csv` e `02_alvo/resumo.json`.

    Treino = complemento da amostra da EDA (D7); teste = todos os usuários de
    teste. Do teste, o resumo traz só contagens. O pareamento de comprimento
    com a origem é feito no AAD, ao sortear o pool.
    """
    cfg = estudo.config("experimento")["alvo"]
    k, metodos, semente = cfg["k"], cfg["selecao"], cfg["semente"]
    saida = estudo.dados("02_alvo")
    saida.mkdir(parents=True, exist_ok=True)
    resumo = {"k": k, "metodos": metodos}
    for split, arquivos, relevancia, excluir in [
        ("train", ALVO_TREINO, RELEVANCIA_TREINO, usuarios_eda_alvo(estudo)),
        ("test", ALVO_TESTE, RELEVANCIA_TESTE, set()),
    ]:
        destinos = {m: saida / f"{split}_{m}.csv" for m in metodos}
        for destino in destinos.values():
            destino.unlink(missing_ok=True)
        validos = []
        for i, posts in enumerate(posts_alvo(arquivos, relevancia, excluir)):
            validos.append(posts.groupby("User_ID").size())
            for m, destino in destinos.items():
                sel = selecionar_posts(posts, k, m, semente + i)
                sel[["User_ID", "Diagnosed_YN", "Post_ID", "relevancia", "Text"]].to_csv(
                    destino, mode="a", header=not destino.exists(), index=False)
        validos = pd.concat(validos)
        resumo[split] = {"usuarios": int(len(validos)), "posts_validos": int(validos.sum()),
                         "menor_timeline_valida": int(validos.min()),
                         "usuarios_com_menos_de_k": int((validos < k).sum())}
        if split == "train":
            resumo[split]["apartados_eda"] = len(excluir)
        print(split, resumo[split])
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    return resumo
