"""Запуск всей ЛР №2 одной командой:  python run_lab2.py"""
from __future__ import annotations
import argparse
import platform
import sys
from pathlib import Path

import matplotlib
import networkx
import numpy as np
import pandas as pd
import scipy

from lab2.data_io import generate, load_instance
from lab2.model import build_lp, PENALTY
from lab2.solve import solve_lp
from lab2.analysis import (make_scenarios, run_scenario, analyze_bottlenecks,
                           shadow_scan, flows_table)
from lab2.viz import draw_network, plot_scenarios
from lab2.report import build_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true", help="пересоздать данные (seed=10030)")
    ap.add_argument("--method", default="highs-ds", choices=["highs-ds", "highs-ipm", "highs"])
    ap.add_argument("--no-presolve", action="store_true")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    root = Path(__file__).parent
    data_dir, out = root / "data", root / args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if args.regen or not (data_dir / "arcs.csv").exists():
        generate(data_dir)
    inst = load_instance(data_dir)

    log = out / "solver.log"
    log.write_text("", encoding="utf-8")
    presolve = not args.no_presolve

    # ---- базовая задача
    base_model = build_lp(inst)
    base_sol = solve_lp(base_model, str(log), args.method, presolve, tag="base")
    if base_sol["status"] != 0:
        sys.exit(f"Базовая задача не оптимальна: {base_sol['status_name']} — "
                 f"{base_sol['status_text']}")
    n = base_model["n_arc"]
    x_base = base_sol["x"][:n]
    ctx = dict(inst=inst, log=str(log), method=args.method, presolve=presolve,
               base_model=base_model, base_sol=base_sol, penalty=PENALTY)

    # ---- сценарии
    scenarios = make_scenarios(inst, x_base)
    results = {}
    for sc in scenarios:
        res = run_scenario(sc, ctx)
        results[sc["name"]] = res
        if res["x"] is not None:
            flows_table(res["inst"], res["x"]).to_csv(out / f"flows_{sc['name']}.csv", index=False)
            res["verify"]["table"].to_csv(out / f"verification_{sc['name']}.csv", index=False)
            draw_network(res["inst"], res["x"], out / "figures" / f"network_{sc['name']}.png",
                         f"{sc['descr']} — затраты {res['row']['cost_rub_day']:,.0f} руб/сут "
                         f"[{res['row']['status']}]")
        if res["conflicts"] is not None:
            res["conflicts"].to_csv(out / f"conflicts_{sc['name']}.csv", index=False)
        print(f"{sc['name']:20s} {res['row']['status']:12s} "
              f"cost={res['row'].get('cost_rub_day', float('nan')):,.0f} "
              f"verify_ok={res['row'].get('verify_ok')}")

    summary = pd.DataFrame([r["row"] for r in results.values()])
    summary.to_csv(out / "scenarios.csv", index=False)
    plot_scenarios(summary, out / "figures" / "scenarios.png")
    draw_network(inst, None, out / "figures" / "network_schema.png",
                 "Схема сети: лимиты дуг (т/сут), «кв.» — договорная ж/д квота")

    # ---- узкие места, теневые цены, проверка их устойчивости
    bott, prices = analyze_bottlenecks(inst, base_model, base_sol, x_base)
    bott.drop(columns=["kind", "ref"]).to_csv(out / "bottlenecks.csv", index=False)
    scan, target = pd.DataFrame(), ""
    cand = bott[bott["saving_rub_per_t"] > 1e-7]
    if len(cand):
        top = cand.iloc[0]
        target = top["constraint"]
        scan = shadow_scan(base_model, base_sol["fun"], top["kind"], int(top["ref"]),
                           top["saving_rub_per_t"], [1, 5, 10, 20, 40], args.method, presolve)
        scan.to_csv(out / "shadow_scan.csv", index=False)

    # ---- двойственная проверка (сильная двойственность): b'λ + b_ub'μ + u'ν = c'x
    caps = np.array([b[1] if b[1] is not None else 0.0 for b in base_model["bounds"]])
    dual_obj = (base_model["b_eq"] @ base_sol["eq"] + base_model["b_ub"] @ base_sol["ub"]
                + caps @ base_sol["upper"])
    duality_text = (f"двойственная цель {dual_obj:,.4f} vs прямая {base_sol['fun']:,.4f} "
                    f"(разность {abs(dual_obj - base_sol['fun']):.2e}).")

    versions = (f"Python {platform.python_version()}, numpy {np.__version__}, "
                f"scipy {scipy.__version__}, pandas {pd.__version__}, "
                f"matplotlib {matplotlib.__version__}, networkx {networkx.__version__}")
    ctx2 = dict(inst=inst, results=results, summary=summary, scenarios=scenarios,
                flows_base=flows_table(inst, x_base), bott=bott, prices=prices,
                scan=scan, scan_target=target, method=args.method, presolve=presolve,
                versions=versions, penalty=PENALTY, duality_text=duality_text)
    build_report(ctx2, out / "REPORT.md")
    print(f"\nГотово. Отчёт: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()