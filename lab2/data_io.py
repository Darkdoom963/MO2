"""Генерация (seed фиксирован) и загрузка данных варианта 17 ЛР №2."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

N_STUDENT, Q_GROUP, Y_YEAR = 30, 0, 26
VARIANT = 1 + ((17 * N_STUDENT + 7 * Q_GROUP + Y_YEAR) % 20)   # = 17
SEED = 10000 + 100 * Q_GROUP + N_STUDENT                        # = 10030
MODES = ("auto", "rail")

AUTO_RATE = 5.0      # руб/(т·км)
RAIL_FEE = 250.0     # руб/т, терминальный сбор ж/д
RAIL_RATE = 2.2      # руб/(т·км)
OVERFLOW_K = 1.4     # множитель тарифа сверх договорной квоты
ROAD_FACTOR = 1.25   # извилистость дорог (км по дороге / км по прямой)
RAIL_FACTOR = 1.10 * ROAD_FACTOR


def generate(data_dir, seed: int = SEED, n_wh: int = 4, n_st: int = 5) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    wx, wy = rng.uniform(0, 300, n_wh), rng.uniform(0, 300, n_wh)
    sx, sy = rng.uniform(0, 300, n_st), rng.uniform(0, 300, n_st)
    demand = np.round(rng.uniform(40, 90, n_st))                 # т/сут
    share = rng.dirichlet(np.full(n_wh, 8.0))
    supply = np.maximum(np.round(demand.sum() * 1.45 * share), 40.0)  # запас ≈145 % спроса

    wh = pd.DataFrame({
        "wh": [f"W{i + 1}" for i in range(n_wh)],
        "x_km": np.round(wx, 1), "y_km": np.round(wy, 1),
        "supply_t": supply,
        "auto_cap_t": np.round(0.65 * supply),    # парк автотранспорта склада
        "rail_cap_t": np.round(0.75 * supply),    # пропускная способность ж/д терминала
    })
    st = pd.DataFrame({
        "store": [f"S{j + 1}" for j in range(n_st)],
        "x_km": np.round(sx, 1), "y_km": np.round(sy, 1),
        "demand_t": demand,
    })

    rows = []
    for i in range(n_wh):
        for j in range(n_st):
            euclid = float(np.hypot(wx[i] - sx[j], wy[i] - sy[j]))
            # все случайные числа тянем всегда -> поток генератора детерминирован
            auto_cap = float(np.round(rng.uniform(50, 130)))
            has_rail = rng.random() < 0.7
            quota = float(np.round(rng.uniform(30, 90)))
            d_auto = max(10.0, ROAD_FACTOR * euclid)
            d_rail = max(10.0, RAIL_FACTOR * euclid)
            rows.append((wh.wh[i], st.store[j], "auto", "base", d_auto,
                         AUTO_RATE * d_auto, auto_cap))
            if has_rail:
                c_q = RAIL_FEE + RAIL_RATE * d_rail
                rows.append((wh.wh[i], st.store[j], "rail", "quota", d_rail, c_q, quota))
                rows.append((wh.wh[i], st.store[j], "rail", "overflow", d_rail,
                             OVERFLOW_K * c_q, np.nan))      # NaN = без лимита
    arcs = pd.DataFrame(rows, columns=["wh", "store", "mode", "tier",
                                       "dist_km", "cost_rub_t", "cap_t"])
    arcs.insert(0, "arc_id", range(len(arcs)))
    arcs[["dist_km", "cost_rub_t"]] = arcs[["dist_km", "cost_rub_t"]].round(2)

    wh.to_csv(data_dir / "warehouses.csv", index=False)
    st.to_csv(data_dir / "stores.csv", index=False)
    arcs.to_csv(data_dir / "arcs.csv", index=False)
    (data_dir / "params.json").write_text(json.dumps({
        "variant": VARIANT, "N": N_STUDENT, "Q": Q_GROUP, "Y": Y_YEAR, "seed": seed,
        "auto_rate_rub_tkm": AUTO_RATE, "rail_fee_rub_t": RAIL_FEE,
        "rail_rate_rub_tkm": RAIL_RATE, "overflow_k": OVERFLOW_K,
        "road_factor": ROAD_FACTOR, "rail_factor": RAIL_FACTOR,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def load_instance(data_dir) -> dict:
    d = Path(data_dir)
    arcs = pd.read_csv(d / "arcs.csv")
    arcs = arcs.rename(columns={"cost_rub_t": "cost"})
    arcs["cap_t"] = arcs["cap_t"].astype(float).fillna(np.inf)
    return {
        "wh": pd.read_csv(d / "warehouses.csv"),
        "st": pd.read_csv(d / "stores.csv"),
        "arcs": arcs,
        "params": json.loads((d / "params.json").read_text(encoding="utf-8")),
    }


def arc_name(row) -> str:
    return f"{row['wh']}->{row['store']} {row['mode']}/{row['tier']}"