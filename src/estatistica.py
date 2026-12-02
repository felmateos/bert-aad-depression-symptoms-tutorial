"""δ de Cliff, bootstrap pareado, DeLong e Holm.

Ver a seção 4 de `EX01 - Hipóteses e Análise`. Candidato a subir para o motor
(`src/tools/`) quando outro estudo precisar.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import mannwhitneyu, norm, rankdata


def delta_cliff(x, y) -> float:
    """P(X > Y) - P(X < Y), com empates contando zero. Vem do U de Mann-Whitney."""
    x, y = np.asarray(x), np.asarray(y)
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def ic_bootstrap_delta(x, y, n: int = 5000, confianca: float = 0.95, semente: int = 0) -> tuple[float, float]:
    """IC percentil do δ de Cliff para grupos independentes.

    Cada réplica reamostra cada grupo com reposição, no seu próprio tamanho
    (a unidade é a observação do grupo, ex. o usuário).
    """
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(semente)
    deltas = [delta_cliff(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n)]
    a = (1 - confianca) / 2
    return tuple(np.quantile(deltas, [a, 1 - a]))


def holm(pvalores) -> np.ndarray:
    """p-valores ajustados por Holm-Bonferroni, na ordem de entrada."""
    p = np.asarray(pvalores, dtype=float)
    ordem = np.argsort(p)
    ajustado = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[ordem])
    saida = np.empty_like(p)
    saida[ordem] = np.minimum(ajustado, 1)
    return saida


def auc_colunas(y, S) -> np.ndarray:
    """AUC de cada coluna de S contra o rótulo binário y (empates contam meio).

    Pelas somas de postos, como o U de Mann-Whitney; δ de Cliff = 2 · AUC − 1.
    """
    y = np.asarray(y, dtype=bool)
    S = np.asarray(S, dtype=float).reshape(len(y), -1)
    m, n = y.sum(), (~y).sum()
    postos = rankdata(S, axis=0)
    return (postos[y].sum(axis=0) - m * (m + 1) / 2) / (m * n)


def bootstrap_pareado(y, S_base, S_alvo, n: int = 2000, semente: int = 0) -> np.ndarray:
    """Diferenças de AUC (alvo − base), coluna a coluna, em `n` reamostras dos mesmos usuários.

    S_base e S_alvo têm uma linha por usuário, na mesma ordem, e uma coluna por
    medida (ex. probabilidade do classificador, médias por sintoma). Devolve
    uma matriz n × colunas. Para δ de Cliff, a diferença é 2 × a de AUC.
    """
    y = np.asarray(y, dtype=bool)
    S = np.hstack([np.asarray(S_base, float).reshape(len(y), -1), np.asarray(S_alvo, float).reshape(len(y), -1)])
    k = S.shape[1] // 2
    rng = np.random.default_rng(semente)
    difs = np.empty((n, k))
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        a = auc_colunas(y[idx], S[idx])
        difs[i] = a[k:] - a[:k]
    return difs


def resumo_bootstrap(difs: np.ndarray, confianca: float = 0.95) -> dict:
    """IC percentil e p unilateral (proporção de diferenças <= 0), por coluna."""
    a = (1 - confianca) / 2
    return {"ic_inf": np.quantile(difs, a, axis=0), "ic_sup": np.quantile(difs, 1 - a, axis=0),
            "p": (difs <= 0).mean(axis=0)}


def delong_pareado(y, p_base, p_alvo) -> dict:
    """DeLong para duas AUCs nos mesmos exemplos: AUCs, ΔAUC e p unilateral de AUC_alvo > AUC_base.

    Componentes estruturais pelos postos (Sun e Xu, 2014).
    """
    y = np.asarray(y, dtype=bool)
    P = np.vstack([np.asarray(p_base, float), np.asarray(p_alvo, float)])
    m, n = y.sum(), (~y).sum()
    aucs, v10, v01 = [], [], []
    for p in P:
        pos, neg = p[y], p[~y]
        tz = rankdata(np.concatenate([pos, neg]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[:m] - rankdata(pos)) / n)
        v01.append(1 - (tz[m:] - rankdata(neg)) / m)
    s10, s01 = np.cov(np.array(v10)), np.cov(np.array(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    dif = aucs[1] - aucs[0]
    return {"auc_base": aucs[0], "auc_alvo": aucs[1], "delta": dif,
            "p": float(norm.sf(dif / np.sqrt(var))) if var > 0 else float(dif <= 0)}
