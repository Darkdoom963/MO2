"""Схема сети (NetworkX + Matplotlib) и график сценариев."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

COL = {"auto": "tab:orange", "rail": "tab:blue"}


def _bez(p1, p2, rad, t):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    d = p2 - p1
    c = (p1 + p2) / 2 + rad * np.array([d[1], -d[0]])
    return (1 - t) ** 2 * p1 + 2 * t * (1 - t) * c + t ** 2 * p2


def draw_network(inst, x, path, title):
    """x=None -> схема с лимитами; иначе только дуги с потоком 'поток/лимит'."""
    wh, st, arcs = inst["wh"], inst["st"], inst["arcs"]
    W, S = wh["wh"].tolist(), st["store"].tolist()
    pos = {w: (0.0, float(y)) for w, y in zip(W, np.linspace(1, 0, len(W)))}
    pos.update({s: (1.0, float(y)) for s, y in zip(S, np.linspace(1, 0, len(S)))})
    G = nx.DiGraph(); G.add_nodes_from(W + S)

    fig, ax = plt.subplots(figsize=(14, 8))
    nx.draw_networkx_nodes(G, pos, nodelist=W, node_color="#9ecae1", node_shape="s",
                           node_size=3200, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=S, node_color="#a1d99b", node_size=3200, ax=ax)
    lab = {r.wh: f"{r.wh}\nзапас {r.supply_t:.0f}\nавто≤{r.auto_cap_t:.0f}\nж/д≤{r.rail_cap_t:.0f}"
           for r in wh.itertuples()}
    lab.update({r.store: f"{r.store}\nспрос {r.demand_t:.0f}" for r in st.itertuples()})
    nx.draw_networkx_labels(G, pos, lab, font_size=7, ax=ax)

    flow = np.zeros(len(arcs)) if x is None else np.asarray(x, float)
    df = arcs.assign(flow=flow)
    wi = {w: i for i, w in enumerate(W)}
    maxf = max(flow.max(), 1.0)
    for (w, s, m), g in df.groupby(["wh", "store", "mode"], sort=False):
        fl = g["flow"].sum()
        if x is not None and fl <= 1e-6:
            continue
        cap = g["cap_t"].to_numpy(float); fin = np.isfinite(cap)
        capq = cap[fin].sum()
        ov = g.loc[g["tier"] == "overflow", "flow"].sum()
        gf = g["flow"].to_numpy()
        sat = bool(((gf > 1e-9) & fin & (gf >= cap - 1e-6)).any())
        rad = 0.12 if m == "auto" else -0.12
        p1, p2 = pos[w], pos[s]
        pts = np.array([_bez(p1, p2, rad, t) for t in np.linspace(0.1, 0.9, 40)])
        lw = 0.8 if x is None else 1.0 + 5.0 * fl / maxf
        ax.plot(pts[:, 0], pts[:, 1], color=COL[m], lw=lw,
                alpha=0.45 if x is None else 0.9, zorder=1,
                ls="-" if m == "auto" else "--")
        ax.annotate("", xy=pts[-1], xytext=pts[-3], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=COL[m], lw=lw,
                                    shrinkA=0, shrinkB=0))
        if x is None:
            txt = f"{capq:.0f}" if m == "auto" else f"кв.{capq:.0f}"
        else:
            txt = f"{fl:.0f}/{capq:.0f}" + (f" (+{ov:.0f} сверх)" if ov > 1e-6 else "")
        lp = _bez(p1, p2, rad, 0.3 + 0.13 * wi[w])
        ax.text(lp[0], lp[1], txt, fontsize=7, ha="center", va="center", zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec="red" if sat else COL[m], lw=1.3 if sat else 0.8))
    ax.legend(handles=[Line2D([0], [0], color=COL["auto"], label="авто (сплошная)"),
                       Line2D([0], [0], color=COL["rail"], ls="--", label="ж/д (пунктир)"),
                       Line2D([0], [0], marker="s", color="w", mfc="white", mec="red",
                              label="красная рамка — дуга на лимите")],
              loc="lower center", ncol=3, fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(-0.15, 1.15); ax.set_ylim(-0.12, 1.12); ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_scenarios(summary, path):
    d = summary.dropna(subset=["cost_rub_day"])
    xs = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(xs - 0.2, d["cost_rub_day"] / 1e3, 0.4, label="HiGHS (ЛП)")
    ax.bar(xs + 0.2, d["greedy_cost"] / 1e3, 0.4, label="жадная эвристика")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s}\n({t})" for s, t in zip(d["scenario"], d["status"])],
                       fontsize=8)
    ax.set_ylabel("затраты на перевозку, тыс. руб/сут"); ax.legend()
    ax.set_title("Сценарии: ЛП против жадной эвристики\n(для infeasible — стоимость доставленной части)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)