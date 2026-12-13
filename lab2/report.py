"""Сборка REPORT.md из результатов запуска."""
from __future__ import annotations
import numpy as np
import pandas as pd


def md_table(df, fmt="{:,.2f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if np.isnan(v) else fmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_report(ctx, path):
    p = ctx["inst"]["params"]
    base = ctx["results"]["base"]
    S = ctx["summary"]
    b = S[S["scenario"] == "base"].iloc[0]
    fl = ctx["flows_base"]
    nz = fl[fl["flow_t"] > 1e-9].copy()
    nz["cap_t"] = nz["cap_t"].map(lambda v: "∞" if np.isinf(v) else f"{v:.0f}")
    nz = nz[["wh", "store", "mode", "tier", "flow_t", "cap_t", "cost", "cost_total_rub"]]
    mix = fl.pivot_table(index="store", columns="wh", values="flow_t",
                         aggfunc="sum", fill_value=0).reset_index()
    v = base["verify"]

    s = []
    A = s.append
    A(f"# ЛР №2. Транспортные и сетевые модели — вариант {p['variant']}\n")
    A("**Тема:** перевозки с выбором вида транспорта (авто / ж/д), смешанные тарифы. "
      "4 склада, 5 магазинов, 2 вида транспорта.\n")
    A(f"**Индивидуализация:** N={p['N']}, Q={p['Q']}, Y={p['Y']} → "
      f"V = 1 + ((17·{p['N']} + 7·{p['Q']} + {p['Y']}) mod 20) = **{p['variant']}**; "
      f"seed = **{p['seed']}**.\n")
    A("## 1. Формальная модель\n")
    A("**Множества:** W — склады, S — магазины, M={auto, rail} — виды транспорта, "
      "K — дуги (склад, магазин, вид, тарифная ступень).\n")
    A("**Параметры:** s_i — запас склада (т/сут); d_j — спрос магазина (т/сут); "
      "cap^m_i — парк авто / пропускная способность ж/д терминала склада i (т/сут); "
      "c_k — тариф дуги (руб/т); u_k — лимит дуги (т/сут, ∞ если нет).\n")
    A("**Тарифы:** авто c = 5·d; ж/д квота c = 250 + 2,2·d (лимит u = договорная квота); "
      "ж/д сверх квоты c' = 1,4·c без лимита по маршруту. Тариф ж/д выпуклый "
      "(вторая ступень дороже первой), поэтому моделируется непрерывными переменными без "
      "бинарных.\n")
    A("**Переменные:** x_k ≥ 0 — перевозка по дуге k, т/сут.\n")
    A("```\nmin  Σ_k c_k x_k                                   [руб/сут]\n"
      "s.t. Σ_{k→j} x_k = d_j                ∀ j∈S   (спрос)\n"
      "     Σ_{k из i} x_k ≤ s_i             ∀ i∈W   (запас)\n"
      "     Σ_{k из i, вид m} x_k ≤ cap^m_i  ∀ i, m  (парк / терминал)\n"
      "     0 ≤ x_k ≤ u_k                    ∀ k      (лимиты дуг)\n```\n")
    A("## 2. Допущения и упрощения\n"
      "- Статическая модель на одни сутки, потоки делимы (т, а не рейсы/вагоны).\n"
      "- Тарифы линейны по тоннажу в пределах ступени; нет окон времени, нет сроков доставки.\n"
      "- Спрос детерминирован и должен быть удовлетворён полностью (равенство); "
      "при несовместимости используется elastic-расширение (недопоставка со штрафом "
      f"{ctx['penalty']:.0e} руб/т) — только как диагностика.\n"
      "- Лимит дуги автотранспорта моделирует число рейсов на маршруте; ж/д квота — "
      "договорной объём.\n"
      "- Данные синтетические (генератор `lab2/data_io.py`, seed фиксирован).\n")
    A("## 3. Реализация\n"
      f"- Решатель: HiGHS через `scipy.optimize.linprog(method='{ctx['method']}')`, "
      f"presolve={'on' if ctx['presolve'] else 'off'}. Теневые цены — "
      "`res.eqlin/ineqlin/upper.marginals`.\n"
      "- Модель собирается в `lab2/model.py`, данные — в `data/*.csv`.\n"
      f"- Версии: {ctx['versions']}\n")
    A("## 4. Базовое решение\n")
    A(f"**Статус:** `{base['sol']['status_name']}` — {base['sol']['status_text']}\n")
    A(f"Минимум затрат: **{b['cost_rub_day']:,.0f} руб/сут** "
      f"({b['cost_rub_day'] / b['delivered_t']:,.1f} руб/т), доставлено "
      f"{b['delivered_t']:.0f} т/сут, доля ж/д {b['rail_share_pct']:.1f} %, "
      f"активных дуг {b['active_arcs']}, из них на лимите {b['saturated_arcs']}. "
      f"Итераций: {b['solver_iters']}, время {b['solver_time_s'] * 1e3:.1f} мс.\n")
    A("Ненулевые перевозки:\n")
    A(md_table(nz.rename(columns={"wh": "склад", "store": "магазин", "mode": "вид",
                                  "tier": "ступень", "flow_t": "поток, т",
                                  "cap_t": "лимит, т", "cost": "тариф, руб/т",
                                  "cost_total_rub": "затраты, руб"})) + "\n")
    A("Откуда снабжается каждый магазин (т/сут):\n")
    A(md_table(mix, "{:.1f}") + "\n")
    A("Схемы: `outputs/figures/network_schema.png` (сеть с лимитами), "
      "`outputs/figures/network_base.png` (потоки на дугах).\n")
    A("## 5. Независимая проверка (NumPy, допуск 1e-7)\n")
    A(f"- Все границы дуг, балансы магазинов, запасы, парк и терминалы: "
      f"**{'выполнены' if v['ok'] else 'НАРУШЕНЫ'}**, максимальное нарушение "
      f"{v['max_violation']:.2e}.\n"
      f"- Цель пересчитана: {v['obj_recomputed']:,.4f} (солвер {v['obj_reported']:,.4f}), "
      f"расхождение {v['obj_diff']:.2e}.\n"
      "- Полная таблица — `outputs/verification_base.csv`.\n"
      f"- Сильная двойственность: {ctx['duality_text']}\n")
    A("## 6. Узкие места и теневые цены\n")
    bt = ctx["bott"][["type", "constraint", "usage_t", "limit_t", "saturated",
                      "saving_rub_per_t"]].copy()
    A("`saving_rub_per_t` — на сколько снизятся затраты (руб/сут) при увеличении "
      "лимита на 1 т/сут (= −теневая цена).\n")
    A(md_table(bt) + "\n")
    A("Предельная стоимость спроса (теневая цена баланса магазина, руб/т): \n")
    A(md_table(ctx["prices"]) + "\n")
    if len(ctx["scan"]):
        A(f"Проверка устойчивости теневой цены «{ctx['scan_target']}» "
          "(перерешивание при росте лимита):\n")
        A(md_table(ctx["scan"]) + "\n")
        A("Пока фактическая экономия на тонну совпадает с прогнозом, цена действительна; "
          "когда начинает падать — сменился базис (упёрлись в другое ограничение).\n")
    if len(ctx["bott"]):
        top = ctx["bott"].iloc[0]
        A(f"**Вывод:** в первую очередь выгодно наращивать **{top['constraint']}** "
          f"({top['saving_rub_per_t']:.1f} руб на каждую дополнительную т/сут лимита) — "
          "самый «дорогой» дефицитный ресурс.\n")
    A("## 7. Сценарии\n")
    cols = ["scenario", "status", "cost_rub_day", "delta_vs_base_pct", "forecast_delta_rub",
            "delta_vs_base_rub", "unmet_t", "rail_share_pct", "saturated_arcs",
            "verify_ok", "greedy_gap_pct"]
    A(md_table(S[cols]) + "\n")
    for sc in ctx["scenarios"]:
        A(f"- **{sc['name']}** — {sc['descr']}")
    A("")
    A("Прогноз по теневой цене (`forecast_delta_rub`) верен только для малых изменений "
      "внутри диапазона устойчивости базиса. Закрытие дуги или −50 % лимита — большие "
      "изменения, поэтому расхождение прогноза и факта ожидаемо, и именно оно "
      "показывает границу применимости теневых цен. Для ненасыщенной дуги теневая цена "
      "лимита равна 0 и прогноз ущерба тоже 0, хотя фактический ущерб может быть "
      "положительным.\n")
    for name, res in ctx["results"].items():
        if res["sol"]["status"] != 0:
            A(f"### Несовместимость в сценарии `{name}`\n")
            A(f"Статус `{res['sol']['status_name']}`: {res['sol']['status_text']}\n")
            if res["conflicts"] is not None:
                un = pd.DataFrame({"store": res["model"]["S"], "unmet_t": res["u"]})
                A("Недопоставка (elastic-решение):\n")
                A(md_table(un[un["unmet_t"] > 1e-9]) + "\n")
                A("Конфликтующие ограничения (ослабление на 1 т уменьшает недопоставку; "
                  "значение ≈ штрафу означает «снимает 1 т дефицита»):\n")
                A(md_table(res["conflicts"].head(12)) + "\n")
    A("## 8. Сравнение с жадной эвристикой («сначала самые дешёвые дуги»)\n")
    A(md_table(S[["scenario", "cost_rub_day", "greedy_cost", "greedy_gap_pct",
                  "greedy_unmet_t", "solver_time_s", "greedy_time_s"]], "{:,.4f}") + "\n")
    A("Жадный алгоритм не видит, что дешёвая дуга «забирает» запас склада, нужный "
      "другому магазину, поэтому даёт зазор по стоимости (а при жёстких лимитах "
      "может оставить недопоставку). ЛП гарантирует оптимум, эвристика — нет. "
      "График: `outputs/figures/scenarios.png`.\n")
    A("## 9. Можно ли реализовать план на практике?\n"
      "Частично. Мешают: (1) делимость потоков — реально рейсы целочисленные "
      "(грузоподъёмность фуры, вагон), округление меняет затраты и может нарушить "
      "лимиты; (2) модель статична — нет окон времени, графиков ж/д, запасов "
      "в пути; (3) тарифы линейны, в реальности — скидки за объём, минимальные "
      "партии, фиксированные платежи за рейс (это уже MILP); (4) спрос "
      "детерминирован; (5) квоты и лимиты предполагаются неизменными в течение суток; "
      "(6) данные синтетические. Теневые цены — локальная информация, "
      "для крупных изменений нужно перерешивать.\n")
    A("## 10. Файлы результатов\n"
      "`outputs/solver.log`, `flows_base.csv`, `flows_<scenario>.csv`, "
      "`verification_<scenario>.csv`, `bottlenecks.csv`, `shadow_scan.csv`, "
      "`scenarios.csv`, `conflicts_<scenario>.csv`, `figures/*.png`.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))