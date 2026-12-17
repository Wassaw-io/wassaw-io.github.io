"""Smug Alert! (South Park S10E2, 2006) against the measured Prius halo.

Every input below is transcribed from Sexton (2012), chapter 2, the dissertation
version of Sexton and Sexton (2014), JEEM 67(3):303-317:
  * Table 2.3: the Prius x vote-share coefficient, preferred specification.
  * Table 2.5: mean willingness to pay (WTP) for the Prius "green halo" by state
    and assumed price elasticity, with 95% intervals holding elasticity fixed.
  * Table 2.6: city WTP relative to the state mean.
  * Section 2.7: 2008 prices for the Prius ($21,500) and for the closest
    conventional Toyota, the Corolla LE ($15,615), and the implied markup Toyota
    takes from the halo ($710 to $1,925).

The script (1) checks that Table 2.5 follows from one formula, WTP = (share
shift / elasticity) x price, (2) checks the two coefficients against zero, (3)
expresses the halo as a share of the whole price and of the price gap to a
Corolla LE, for each state and for the two greenest Colorado cities, and (4)
applies the decision rules stated in the post.  No new data are estimated.

The decision rules were written after the source tables had been read.  They
sort the evidence.  They are not a test that was fixed in advance.

    python simulation.py        # prints results, writes results.json and figures/smug_alert_halo.png
"""

import json
from pathlib import Path

import numpy as np

PRIUS_PRICE_2008 = 21_500
COROLLA_LE_2008 = 15_615
PRICE_GAP = PRIUS_PRICE_2008 - COROLLA_LE_2008
ELASTICITIES = [1.6, 2.0, 4.8]
COEFFICIENT = {"Colorado": (0.0052, 0.0014), "Washington": (0.0062, 0.0026)}  # Table 2.3, lower panel: estimate, standard error
SHARE_SHIFT = {"Washington": 0.101, "Colorado": 0.329}  # percent change in Prius share from the halo
TABLE_2_5 = {  # state -> elasticity -> (point, lo, hi)
    "Washington": {1.6: (1291.34, 229.11, 2353.57), 2.0: (1033.07, 183.29, 1882.85), 4.8: (430.45, 76.37, 784.52)},
    "Colorado": {1.6: (4208.53, 2023.33, 6393.73), 2.0: (3366.83, 1618.67, 5114.99), 4.8: (1402.84, 674.44, 2131.24)},
}
TABLE_2_6 = {  # city -> (state, percent difference from state mean WTP)
    "Denver": ("Colorado", 120.75), "Boulder": ("Colorado", 81.22),
    "Longmont": ("Colorado", -7.74), "Loveland": ("Colorado", -17.63),
    "Seattle": ("Washington", 54.10), "Spokane": ("Washington", 22.54),
    "Yakima": ("Washington", -7.17), "Richland": ("Washington", -27.59),
}
TOYOTA_HALO_MARKUP = (710, 1925)
PLACES = ["Washington", "Colorado", "Boulder", "Denver"]  # two state means, then the two greenest Colorado cities


def implied_price():
    return {f"{st}|{e}": pt * e / SHARE_SHIFT[st] for st, row in TABLE_2_5.items() for e, (pt, _, _) in row.items()}


def wtp(place, e):
    """(point, lo, hi) in dollars.  A city scales its state's interval by the source's percentage difference."""
    if place in TABLE_2_5:
        return TABLE_2_5[place][e]
    st, d = TABLE_2_6[place]
    return tuple(v * (1 + d / 100) for v in TABLE_2_5[st][e])


def share_table(denominator):
    return {p: {str(e): dict(zip(("point", "lo", "hi"), (v / denominator for v in wtp(p, e)))) for e in ELASTICITIES} for p in PLACES}


def main():
    res = {}

    # 1. One formula reproduces the whole table.
    prices = implied_price()
    p_bar = float(np.mean(list(prices.values())))
    cell = lambda k: TABLE_2_5[k.split("|")[0]][float(k.split("|")[1])][0]
    recon = {k: SHARE_SHIFT[k.split("|")[0]] / float(k.split("|")[1]) * p_bar for k in prices}
    res["implied_base_price"] = round(p_bar, 2)
    res["implied_price_spread"] = round(max(prices.values()) - min(prices.values()), 2)
    res["table_2_5_max_relative_error"] = max(abs(recon[k] - cell(k)) / cell(k) for k in prices)

    # 2. The coefficient behind statements A and B, in standard errors from zero.
    res["coefficient_z"] = {s: round(b / se, 2) for s, (b, se) in COEFFICIENT.items()}
    res["lowest_lower_ci"] = min(row[e][1] for row in TABLE_2_5.values() for e in row)

    # 3. The halo against the whole price and against the gap to a Corolla LE.
    res["price_gap_to_corolla_le"] = PRICE_GAP
    whole, gap = share_table(PRIUS_PRICE_2008), share_table(PRICE_GAP)
    res["share_of_whole_price"], res["share_of_price_gap"] = whole, gap
    res["city_wtp_e1.6"] = {c: round(wtp(c, 1.6)[0], 2) for c in TABLE_2_6}

    # 4. Toyota's markup against the half-of-WTP benchmark for linear demand.
    half = [TABLE_2_5[st][e][0] / 2 for st in TABLE_2_5 for e in ELASTICITIES]
    res["half_wtp_range"] = (min(half), max(half))

    # Decision rules, as stated in the post.
    cells = [d[p][str(e)] for d in (whole, gap) for p in PLACES for e in ELASTICITIES]
    states = [d[p][str(e)] for d in (whole,) for p in TABLE_2_5 for e in ELASTICITIES]
    res["state_average_max_upper_share_of_whole_price"] = max(c["hi"] for c in states)
    if all(c["point"] >= 0.5 for c in cells):
        c_verdict = "supported"
    elif all(c["hi"] < 0.5 for c in cells):
        c_verdict = "contradicted"
    else:
        c_verdict = "unsettled"
    res["verdicts"] = {
        "A_buyers_pay_for_display": "supported" if res["lowest_lower_ci"] > 0 else "not supported",
        "B_display_rises_with_green_neighbors": (
            "supported, by the same coefficient as A" if min(b - 1.96 * se for b, se in COEFFICIENT.values()) > 0 else "not supported"),
        "C_display_is_the_main_reason": c_verdict,
        "D_display_is_a_net_harm": "not tested",
    }

    for k, v in res.items():
        if not k.startswith("share_of"):
            print(f"{k}: {v}")
    for name, d in (("whole price", whole), ("gap to a Corolla LE", gap)):
        print(f"\nhalo as % of the {name}: point (95% interval)")
        for p in PLACES:
            print(f"  {p:11}" + "  ".join(f"e={e}: {100*c['point']:5.1f} ({100*c['lo']:.1f} to {100*c['hi']:.1f})" for e, c in d[p].items()))
    Path("figures").mkdir(exist_ok=True)
    Path("results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    plot(whole, gap)


def plot(whole, gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#0c0e10", "#e6e6e6", "#8a9099", "#23272b"
    color = {"Colorado": "#d28e05", "Washington": "#00a888"}
    plt.rcParams.update({"figure.facecolor": surface, "axes.facecolor": surface, "axes.edgecolor": grid,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": ink, "text.color": ink,
                         "font.size": 10.5, "axes.axisbelow": True})
    # Stacked panels, so the text stays readable at the width of a blog column.
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 9.2), gridspec_kw={"height_ratios": [1.35, 1, 1]})
    mark = dict(fmt="o", ms=9, mec=surface, mew=1.6, elinewidth=2, capsize=0)

    x = np.arange(len(ELASTICITIES))
    for dx, st in ((-.07, "Colorado"), (.07, "Washington")):
        p, lo, hi = (np.array([TABLE_2_5[st][e][i] for e in ELASTICITIES]) for i in range(3))
        ax[0].errorbar(x + dx, p, yerr=[p - lo, hi - p], color=color[st], **mark)
    ax[0].set_xticks(x, [str(e) for e in ELASTICITIES])
    ax[0].tick_params(axis="y", colors=muted)
    ax[0].set_xlim(-.5, 2.5)
    ax[0].set_ylim(0, 7000)
    ax[0].yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax[0].set_xlabel("assumed price elasticity")
    ax[0].set_title("1. What the halo is worth to a buyer: above zero in both states", loc="left", fontsize=11)
    keys = [plt.Line2D([], [], marker="o", ls="", ms=9, color=color[st], label=st) for st in ("Colorado", "Washington")]
    ax[0].legend(handles=keys, loc="upper right", facecolor=surface, edgecolor="none", framealpha=1)
    ax[0].grid(axis="y", color=grid, lw=.8)

    names = {"Washington": "Washington average", "Colorado": "Colorado average", "Boulder": "Boulder", "Denver": "Denver"}
    for a, d, top, title in (
        (ax[1], whole, 100, f"2. Share of the whole price (${PRIUS_PRICE_2008:,}): under half on average"),
        (ax[2], gap, 250, f"3. Share of the price gap to a Corolla LE (${PRICE_GAP:,}): mixed"),
    ):
        for y, p in enumerate(PLACES):
            c = {k: 100 * v for k, v in d[p]["1.6"].items()}
            st = p if p in color else TABLE_2_6[p][0]
            a.errorbar([c["point"]], [y], xerr=[[c["point"] - c["lo"]], [c["hi"] - c["point"]]], color=color[st], **mark)
        a.axvline(50, color=muted, ls=(0, (6, 4)), lw=1.5, zorder=1)
        a.text(50 + top * .012, -.62, "half (50%)", color=muted, fontsize=9.5, va="center")
        a.set_yticks(range(len(PLACES)), [names[p] for p in PLACES])
        a.set_ylim(-.95, len(PLACES) - .5)
        a.set_xlim(0, top)
        a.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        a.set_xlabel("halo value at elasticity 1.6, with 95% interval")
        a.set_title(title, loc="left", fontsize=11)
        a.grid(axis="x", color=grid, lw=.8)

    for a in ax:
        a.tick_params(length=0)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
    fig.tight_layout(h_pad=2)
    fig.savefig("figures/smug_alert_halo.png", dpi=200)


if __name__ == "__main__":
    main()
