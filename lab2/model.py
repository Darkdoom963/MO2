"""Построение ЛП: матрицы A_eq, A_ub, границы. Режим elastic добавляет недопоставку."""
from __future__ import annotations
import numpy as np
from .data_io import MODES

PENALTY = 1e5   # руб/т недопоставки, заведомо больше любого тарифа (~2·10^3)


def build_lp(inst: dict, elastic: bool = False, penalty: float = PENALTY) -> dict:
    wh, st, arcs = inst["wh"], inst["st"], inst["arcs"]
    W, S = wh["wh"].tolist(), st["store"].tolist()
    n, nS = len(arcs), len(S)
    w_idx = {w: i for i, w in enumerate(W)}
    s_idx = {s: j for j, s in enumerate(S)}
    aw = arcs["wh"].map(w_idx).to_numpy()
    asx = arcs["store"].map(s_idx).to_numpy()
    am = arcs["mode"].to_numpy()

    nu = nS if elastic else 0
    nv = n + nu
    c = np.zeros(nv)
    c[:n] = arcs["cost"].to_numpy(float)
    c[n:] = penalty

    A_eq = np.zeros((nS, nv))
    A_eq[asx, np.arange(n)] = 1.0
    if elastic:
        A_eq[np.arange(nS), n + np.arange(nS)] = 1.0
    b_eq = st["demand_t"].to_numpy(float)

    n_rows = len(W) + len(W) * len(MODES)
    A_ub = np.zeros((n_rows, nv))
    b_ub = np.zeros(n_rows)
    labels, row_supply, row_mode = [], {}, {}
    r = 0
    for i, w in enumerate(W):
        A_ub[r, np.where(aw == i)[0]] = 1.0
        b_ub[r] = wh["supply_t"].iloc[i]
        labels.append(f"supply {w}"); row_supply[w] = r; r += 1
    for i, w in enumerate(W):
        for m in MODES:
            A_ub[r, np.where((aw == i) & (am == m))[0]] = 1.0
            b_ub[r] = wh[f"{m}_cap_t"].iloc[i]
            labels.append(f"{m}_cap {w}"); row_mode[(w, m)] = r; r += 1

    caps = arcs["cap_t"].to_numpy(float)
    bounds = [(0.0, None if np.isinf(cp) else float(cp)) for cp in caps]
    bounds += [(0.0, None)] * nu

    return dict(c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                labels_ub=labels, W=W, S=S, n_arc=n, elastic=elastic,
                row_supply=row_supply, row_mode=row_mode)