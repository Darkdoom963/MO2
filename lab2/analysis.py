"""Сценарии, узкие места и теневые цены, диагностика несовместимости."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .model import build_lp, PENALTY
from .solve import solve_lp
from .verify import verify
from .greedy import greedy
from .data_io import arc_name


def clone(inst):
    return {"wh": inst["wh"].copy(), "st": inst["st"].copy(),
            "arcs": inst["arcs"].copy(), "params": inst["params"]}


def flows_table(inst, x) -> pd.DataFrame:
    a = inst["arcs"].copy()
    a["flow_t"] = x
    a["cost_total_rub"] = a["flow_t"] * a["cost"]
    a["utilization"] = np.where(np.isfinite(a["cap_t"]) & (a["cap_t"] > 0),
                                a["flow_t"] / a["cap_t"], np.nan)
    return a[["arc_id", "wh", "store", "mode", "tier", "dist_km", "cost",
              "cap_t", "flow_t", "utilization", "cost_total_rub"]]


# ---------------------------------------------------------------- сценарии
def make_scenarios(inst, x_base) -> list[dict]:
    arcs = inst["arcs"].assign(flow=x_base)
    route = arcs.groupby(["wh", "store", "mode"])["flow"].sum()
    top_w, top_s, top_m = route.idxmax()                 # самая загруженная дуга
    top_wh = arcs.groupby("wh")["flow"].sum().idxmax()   # самый нагруженный склад
    rail = arcs[arcs["mode"] == "rail"].groupby("wh")["flow"].sum()
    top_rail_wh = rail.idxmax() if len(rail) and rail.max() > 1e-9 else top_wh
    route_name = f"{top_w}->{top_s} {top_m}"

    def route_idx(i):
        a = i["arcs"]
        return np.where(((a["wh"] == top_w) & (a["store"] == top_s)
                         & (a["mode"] == top_m)).to_numpy())[0]

    def sc(name, descr, i, deltas):
        return dict(name=name, descr=descr, inst=i, deltas=deltas,
                    route=route_name, top_wh=top_wh, top_rail_wh=top_rail_wh)

    out = [sc("base", "Базовый сценарий", clone(inst), [])]

    # перегрузка: лимит ограниченных ступеней самой загруженной дуги −50 %
    i2, d2 = clone(inst), []
    for k in route_idx(i2):
        cp = i2["arcs"].at[k, "cap_t"]
        if np.isfinite(cp):
            i2["arcs"].at[k, "cap_t"] = 0.5 * cp
            d2.append(("arccap", int(k), -0.5 * cp))
    out.append(sc("overload", f"Перегрузка: лимит дуги {route_name} −50 %", i2, d2))

    # отказ дуги
    i3, d3 = clone(inst), []
    for k in route_idx(i3):
        cp = i3["arcs"].at[k, "cap_t"]
        d3.append(("arccap", int(k), -(cp if np.isfinite(cp) else float(x_base[k]))))
        i3["arcs"].at[k, "cap_t"] = 0.0
    out.append(sc("arc_failure", f"Отказ самой загруженной дуги {route_name}", i3, d3))

    # отказ ж/д терминала самого «железнодорожного» склада
    i4 = clone(inst)
    m = i4["wh"]["wh"] == top_rail_wh
    old = float(i4["wh"].loc[m, "rail_cap_t"].iloc[0])
    i4["wh"].loc[m, "rail_cap_t"] = 0.0
    out.append(sc("rail_terminal_down", f"Отказ ж/д терминала {top_rail_wh}", i4,
                  [("modecap", (top_rail_wh, "rail"), -old)]))

    # рост спроса +20 %
    i5 = clone(inst)
    d5 = [("demand", s, 0.2 * d) for s, d in zip(i5["st"]["store"], i5["st"]["demand_t"])]
    i5["st"]["demand_t"] = i5["st"]["demand_t"] * 1.2
    out.append(sc("demand_up20", "Дефицит: спрос +20 % во всех магазинах", i5, d5))

    # стресс: спрос +20 %, запас самого нагруженного склада −50 %, отказ дуги
    i6 = clone(inst)
    d6 = [("demand", s, 0.2 * d) for s, d in zip(i6["st"]["store"], i6["st"]["demand_t"])]
    i6["st"]["demand_t"] = i6["st"]["demand_t"] * 1.2
    mw = i6["wh"]["wh"] == top_wh
    old_s = float(i6["wh"].loc[mw, "supply_t"].iloc[0])
    i6["wh"].loc[mw, "supply_t"] = 0.5 * old_s
    d6.append(("supply", top_wh, -0.5 * old_s))
    for k in route_idx(i6):
        cp = i6["arcs"].at[k, "cap_t"]
        d6.append(("arccap", int(k), -(cp if np.isfinite(cp) else float(x_base[k]))))
        i6["arcs"].at[k, "cap_t"] = 0.0
    out.append(sc("stress", f"Стресс: спрос +20 %, запас {top_wh} −50 %, отказ {route_name}",
                  i6, d6))
    return out


def forecast_delta(model, sol, deltas) -> float:
    """Линейный прогноз Δцели по теневым ценам базового решения."""
    tot = 0.0
    for kind, key, d in deltas:
        if kind == "demand":
            tot += sol["eq"][model["S"].index(key)] * d
        elif kind == "supply":
            tot += sol["ub"][model["row_supply"][key]] * d
        elif kind == "modecap":
            tot += sol["ub"][model["row_mode"][key]] * d
        elif kind == "arccap":
            tot += sol["upper"][key] * d
    return float(tot)


# ---------------------------------------------------------------- прогон сценария
def run_scenario(sc, ctx) -> dict:
    inst, name = sc["inst"], sc["name"]
    if name == "base":
        model, sol = ctx["base_model"], ctx["base_sol"]
    else:
        model = build_lp(inst)
        sol = solve_lp(model, ctx["log"], ctx["method"], ctx["presolve"], tag=name)
    n, nS = model["n_arc"], len(model["S"])
    res = dict(name=name, descr=sc["descr"], inst=inst, model=model, sol=sol,
               elastic=None, conflicts=None, x=None, u=np.zeros(nS))
    pen, obj = 0.0, np.nan
    if sol["status"] == 0:
        res["x"], obj = sol["x"][:n], sol["fun"]
    else:
        em = build_lp(inst, elastic=True)
        es = solve_lp(em, ctx["log"], ctx["method"], ctx["presolve"], tag=name + " [elastic]")
        res["elastic"] = (em, es)
        if es["status"] == 0:
            res["x"], res["u"], obj, pen = es["x"][:n], es["x"][n:], es["fun"], PENALTY
            res["conflicts"] = conflicts_table(inst, em, es)

    row = dict(scenario=name, description=sc["descr"], status=sol["status_name"],
               solver_iters=sol["nit"], solver_time_s=sol["time_s"])
    if res["x"] is not None:
        x, u = res["x"], res["u"]
        v = verify(inst, x, obj, unmet=u, penalty=pen)
        res["verify"] = v
        transport = float(inst["arcs"]["cost"].to_numpy(float) @ x)
        arcs = inst["arcs"]
        rail_flow = float(x[(arcs["mode"] == "rail").to_numpy()].sum())
        cap = arcs["cap_t"].to_numpy(float)
        sat = int(((x > 1e-9) & np.isfinite(cap) & (x >= cap - 1e-6)).sum())
        g = greedy(inst)
        res["greedy"] = g
        base_obj = ctx["base_sol"]["fun"]
        feas = sol["status"] == 0
        row.update(
            cost_rub_day=transport,
            delta_vs_base_rub=(obj - base_obj) if feas else np.nan,
            delta_vs_base_pct=100 * (obj - base_obj) / base_obj if feas else np.nan,
            forecast_delta_rub=forecast_delta(ctx["base_model"], ctx["base_sol"],
                                              sc["deltas"]) if feas else np.nan,
            unmet_t=float(u.sum()), delivered_t=float(x.sum()),
            rail_share_pct=100 * rail_flow / max(float(x.sum()), 1e-12),
            active_arcs=int((x > 1e-9).sum()), saturated_arcs=sat,
            verify_ok=v["ok"], max_violation=v["max_violation"],
            greedy_cost=g["cost"], greedy_unmet_t=g["unmet"],
            greedy_gap_pct=100 * (g["cost"] - transport) / transport
            if feas and g["unmet"] < 1e-6 else np.nan,
            greedy_time_s=g["time_s"])
    res["row"] = row
    return res


def conflicts_table(inst, em, es) -> pd.DataFrame:
    """Ограничения, ослабление которых уменьшает недопоставку (elastic-диагностика)."""
    rows, n = [], em["n_arc"]
    for r, lab in enumerate(em["labels_ub"]):
        mu = es["ub"][r]
        if abs(mu) > 1e-6:
            rows.append((lab, em["b_ub"][r], -mu))
    for k in range(n):
        nu = es["upper"][k]
        if abs(nu) > 1e-6:
            rows.append((arc_name(inst["arcs"].iloc[k]) + " cap",
                         inst["arcs"]["cap_t"].iloc[k], -nu))
    df = pd.DataFrame(rows, columns=["constraint", "limit_t", "effect_rub_per_t"])
    return df.sort_values("effect_rub_per_t", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- узкие места
def analyze_bottlenecks(inst, model, sol, x):
    arcs, n = inst["arcs"], model["n_arc"]
    rows = []
    for k in range(n):
        cp, nu = arcs["cap_t"].iloc[k], sol["upper"][k]
        sat = np.isfinite(cp) and x[k] > 1e-9 and x[k] >= cp - 1e-6
        if sat or (np.isfinite(cp) and nu < -1e-7):
            rows.append(("arc_cap", arc_name(arcs.iloc[k]), x[k], cp, sat, -nu, "arc", k))
    for r, lab in enumerate(model["labels_ub"]):
        used = float(model["A_ub"][r, :n] @ x)
        rhs = model["b_ub"][r]
        sat = used >= rhs - 1e-6
        mu = sol["ub"][r]
        if sat or mu < -1e-7:
            kind = "supply" if lab.startswith("supply") else "mode_cap"
            rows.append((kind, lab, used, rhs, sat, -mu, "ub", r))
    df = pd.DataFrame(rows, columns=["type", "constraint", "usage_t", "limit_t",
                                     "saturated", "saving_rub_per_t", "kind", "ref"])
    df = df.sort_values("saving_rub_per_t", ascending=False).reset_index(drop=True)
    prices = pd.DataFrame({"store": model["S"], "demand_t": model["b_eq"],
                           "marginal_cost_rub_per_t": sol["eq"]})
    return df, prices


def shadow_scan(model, base_obj, kind, ref, predicted, deltas, method, presolve):
    rows = []
    for d in deltas:
        m = dict(model)
        m["b_ub"] = model["b_ub"].copy()
        m["bounds"] = list(model["bounds"])
        if kind == "ub":
            m["b_ub"][ref] += d
        else:
            lo, hi = m["bounds"][ref]
            m["bounds"][ref] = (lo, hi + d)
        s = solve_lp(m, None, method, presolve)
        if s["status"] == 0:
            rows.append((d, s["fun"], (base_obj - s["fun"]) / d, predicted))
    return pd.DataFrame(rows, columns=["delta_t", "new_obj_rub",
                                       "actual_saving_per_t", "predicted_saving_per_t"])