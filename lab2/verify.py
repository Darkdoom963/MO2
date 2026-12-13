"""Независимая проверка: только NumPy + исходные таблицы, без матриц и объекта солвера."""
from __future__ import annotations
import numpy as np
import pandas as pd

TOL = 1e-7


def verify(inst, x, reported_obj, unmet=None, penalty=0.0, tol=TOL) -> dict:
    wh, st, arcs = inst["wh"], inst["st"], inst["arcs"]
    x = np.asarray(x, float).copy()
    x[np.abs(x) < 1e-9] = 0.0
    u = np.zeros(len(st)) if unmet is None else np.asarray(unmet, float).copy()
    u[np.abs(u) < 1e-9] = 0.0

    cap = arcs["cap_t"].to_numpy(float)
    a_wh, a_st, a_mode = (arcs[c].to_numpy() for c in ("wh", "store", "mode"))
    rows = []

    # 1) границы на каждой дуге: 0 <= x <= cap
    viol = np.maximum.reduce([-x, x - cap, np.zeros_like(x)])
    for k in range(len(arcs)):
        nm = f"{a_wh[k]}->{a_st[k]} {a_mode[k]}/{arcs['tier'].iloc[k]}"
        rows.append(("arc_bound", nm, cap[k], x[k], viol[k], viol[k] <= tol))

    # 2) баланс в каждом магазине: приход (+недопоставка) = спрос
    for j, (s, d) in enumerate(zip(st["store"], st["demand_t"])):
        got = x[a_st == s].sum() + u[j]
        v = abs(got - d)
        rows.append(("store_balance", s, d, got, v, v <= tol))

    # 3) склады: вывоз <= запас; вывоз по видам транспорта <= парк/терминал
    for i, w in enumerate(wh["wh"]):
        out_all = x[a_wh == w].sum()
        v = max(out_all - wh["supply_t"].iloc[i], 0.0)
        rows.append(("supply", w, wh["supply_t"].iloc[i], out_all, v, v <= tol))
        for m in ("auto", "rail"):
            out_m = x[(a_wh == w) & (a_mode == m)].sum()
            capm = wh[f"{m}_cap_t"].iloc[i]
            v = max(out_m - capm, 0.0)
            rows.append((f"{m}_cap", w, capm, out_m, v, v <= tol))

    tbl = pd.DataFrame(rows, columns=["check", "item", "limit_or_rhs",
                                      "actual", "violation", "ok"])
    obj = float(np.dot(arcs["cost"].to_numpy(float), x) + penalty * u.sum())
    diff = abs(obj - reported_obj)
    ok = bool(tbl["ok"].all()) and diff <= 1e-6 * max(1.0, abs(reported_obj))
    return dict(ok=ok, max_violation=float(tbl["violation"].max()),
                obj_recomputed=obj, obj_reported=float(reported_obj),
                obj_diff=float(diff), table=tbl)