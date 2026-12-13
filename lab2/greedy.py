"""Жадная эвристика: «сначала самые дешёвые дуги»."""
from __future__ import annotations
import time
import numpy as np


def greedy(inst) -> dict:
    wh, st, arcs = inst["wh"], inst["st"], inst["arcs"]
    t0 = time.perf_counter()
    supply = dict(zip(wh["wh"], wh["supply_t"].astype(float)))
    need = dict(zip(st["store"], st["demand_t"].astype(float)))
    mode_left = {(w, m): float(wh[f"{m}_cap_t"].iloc[i])
                 for i, w in enumerate(wh["wh"]) for m in ("auto", "rail")}
    cap_left = arcs["cap_t"].to_numpy(float).copy()
    cost = arcs["cost"].to_numpy(float)
    x = np.zeros(len(arcs))
    for k in np.argsort(cost, kind="stable"):
        w, s, m = arcs["wh"].iloc[k], arcs["store"].iloc[k], arcs["mode"].iloc[k]
        q = min(supply[w], need[s], cap_left[k], mode_left[(w, m)])
        if q > 1e-12:
            x[k] = q
            supply[w] -= q; need[s] -= q; cap_left[k] -= q; mode_left[(w, m)] -= q
    return dict(x=x, cost=float(cost @ x), unmet=float(sum(need.values())),
                time_s=time.perf_counter() - t0)