"""Verification & Dark-Theme Figure Generator for the May 8, 2025 Senate AI Race Hearing Score Card."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POST_DIR = Path(__file__).resolve().parent
DATA_PATH = POST_DIR / "scorecard_data.json"
FIG_DIR = POST_DIR / "figures"

BG_DARK = "#0c0e10"
SURFACE = "#14171a"
BORDER = "#262c31"
TEXT = "#e9ecef"
MUTED = "#99a3ab"
ACCENT = "#8ec7c1"
AMBER = "#e3b341"
CORAL = "#e06c75"
BLUE = "#7aa2f7"
GREEN = "#7ee787"


def gamma_poisson_summary(convictions: int, words: int, prior_alpha: float = 0.5, prior_beta: float = 1.0) -> tuple[float, float, float]:
    """Empirical Bayes fallacy rate per 1,000 words: (observed, posterior_mean, 90% upper bound)."""
    k_words = max(words / 1000.0, 1e-6)
    obs = convictions / k_words
    post_mean = (convictions + prior_alpha) / (k_words + prior_beta)
    post_sd = math.sqrt(convictions + prior_alpha) / (k_words + prior_beta)
    upper_90 = post_mean + 1.64485 * post_sd
    return round(obs, 3), round(post_mean, 3), round(upper_90, 3)


def verify_snapshot(data: dict[str, Any]) -> None:
    cutoff = data["as_of_cutoff"]
    if cutoff > "2026-11-30":
        raise AssertionError(f"Post-cutoff leak: {cutoff}")
    if data["event"]["event_date"] > cutoff:
        raise AssertionError("Event date exceeds cutoff")
    for aud in data["empirical_audits"]:
        if aud["primary_source_date"] > cutoff:
            raise AssertionError(f"Empirical source date exceeds cutoff: {aud['audit_id']}")
        if aud.get("comparison_event_date") and aud["comparison_event_date"] > cutoff:
            raise AssertionError(f"Comparison event date exceeds cutoff: {aud['audit_id']}")

    # Check cached TPP transcript verbatim grounding if run inside repository
    tpp_candidate = POST_DIR.parents[1] / "data" / "transcripts" / "pxGE41V04fs_tpp.json"
    if tpp_candidate.exists():
        raw_tpp = json.loads(tpp_candidate.read_text(encoding="utf-8"))
        joined = " ".join(t["text"] for t in raw_tpp.get("turns", []))
        for adj in data["adjudications"]:
            if adj["verbatim_quote"] not in joined:
                raise AssertionError(f"Adjudication quote missing from cached primary transcript: {adj['adjudication_id']}")

    for r in data["speaking_participants"]:
        obs, post, ub = gamma_poisson_summary(r["convictions"], r["word_count"])
        if abs(obs - r["fallacies_per_1k_words"]) > 0.002 or abs(ub - r["ci90_upper_per_1k_words"]) > 0.002:
            raise AssertionError(f"Gamma-Poisson mismatch on {r['entity_id']}")


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.grid(axis="x", color=BORDER, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)


def make_overview_figure(data: dict[str, Any]) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    key_ids = [
        "person_lisa_su",
        "person_michael_intrator",
        "sen_brian_schatz",
        "sen_todd_young",
        "sen_maria_cantwell",
        "sen_ed_markey",
        "person_sam_altman",
        "sen_ted_cruz",
        "sen_cynthia_lummis",
        "person_brad_smith",
    ]
    by_eid = {r["entity_id"]: r for r in data["speaking_participants"]}
    rows = [by_eid[eid] for eid in key_ids if eid in by_eid]
    rows.sort(key=lambda r: r["composite_score"])

    orgs = list(data["represented_organizations"])
    orgs.sort(key=lambda r: r["composite_score"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(BG_DARK)

    # Panel A: Individual vs Institutional Composite Scores (non-double-counted views)
    _style_axis(ax1)
    y_ind = np.arange(len(rows))
    vals_ind = [r["composite_score"] for r in rows]
    colors_ind = [ACCENT if v >= 75 else (AMBER if v >= 60 else CORAL) for v in vals_ind]
    bars = ax1.barh(y_ind, vals_ind, color=colors_ind, height=0.62, edgecolor=BORDER)
    ax1.set_yticks(y_ind)
    ax1.set_yticklabels([f"{r['canonical_name']} ({r['word_count']:,}w)" for r in rows], color=TEXT, fontsize=9)
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Composite 4-Pillar Score (0-100, Higher = Stronger)", color=MUTED, fontsize=9.5)
    ax1.set_title("A. Individual Speaking Participants (Non-Double-Counted)", color=TEXT, fontsize=11, pad=10, loc="left")
    for bar, r in zip(bars, rows):
        v = r["composite_score"]
        ax1.text(v + 1.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", color=TEXT, fontsize=8.5)

    # Panel B: Stacked Track 1 Adjudication Counts + Separate Organization Rollup Bars
    _style_axis(ax2)
    y_org = np.arange(len(orgs))
    org_names = [
        o["canonical_name"]
        .replace("U.S. Senate Committee on Commerce, Science, and Transportation", "Senate Commerce Comm.")
        .replace("Advanced Micro Devices (AMD)", "AMD")
        .replace("Microsoft Corporation", "Microsoft")
        for o in orgs
    ]
    conv_v = np.array([o["convictions"] for o in orgs])
    bord_v = np.array([o["borderline"] for o in orgs])
    acq_v = np.array([o["acquittals"] for o in orgs])

    ax2.barh(y_org, conv_v, color=CORAL, height=0.55, label="Convicted Fallacy")
    ax2.barh(y_org, bord_v, left=conv_v, color=AMBER, height=0.55, label="Borderline HITL")
    ax2.barh(y_org, acq_v, left=conv_v + bord_v, color=ACCENT, height=0.55, label="Acquitted (Charity)")
    ax2.set_yticks(y_org)
    ax2.set_yticklabels([f"{n}\n(Comp {o['composite_score']:.1f})" for n, o in zip(org_names, orgs)], color=TEXT, fontsize=8.8)
    ax2.set_xlabel("Track 1 Adjudicated Claims in Institutional Ledger", color=MUTED, fontsize=9.5)
    ax2.set_title("B. Official-Capacity Organization Ledger & Acquittals", color=TEXT, fontsize=11, pad=10, loc="left")
    ax2.set_xlim(0, max(conv_v + bord_v + acq_v) + 1.5)
    ax2.legend(loc="upper right", facecolor=BG_DARK, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5)

    fig.suptitle(
        "Senate Commerce AI Hearing (May 8, 2025) — Orthogonal Multi-Entity Score Card",
        color=TEXT,
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "hearing_scorecard_overview.png"
    fig.savefig(out, dpi=180, facecolor=BG_DARK)
    plt.close(fig)
    return out


def make_audit_and_rate_figure(data: dict[str, Any]) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    focus_ids = [
        "person_sam_altman",
        "person_brad_smith",
        "person_lisa_su",
        "person_michael_intrator",
        "sen_ted_cruz",
        "sen_maria_cantwell",
        "sen_ed_markey",
        "sen_cynthia_lummis",
    ]
    by_eid = {r["entity_id"]: r for r in data["speaking_participants"]}
    rows = [by_eid[eid] for eid in focus_ids if eid in by_eid]
    rows.sort(key=lambda r: r["posterior_per_1k_words"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(BG_DARK)

    # Panel A: Empirical Bayes Gamma-Poisson rate per 1k words + 90% upper bound
    _style_axis(ax1)
    y = np.arange(len(rows))
    obs = np.array([r["fallacies_per_1k_words"] for r in rows])
    post = np.array([r["posterior_per_1k_words"] for r in rows])
    ub90 = np.array([r["ci90_upper_per_1k_words"] for r in rows])

    for idx in range(len(rows)):
        ax1.plot([post[idx], ub90[idx]], [y[idx], y[idx]], color=BLUE, linewidth=2.2, alpha=0.85)
        ax1.plot(ub90[idx], y[idx], "|", color=BLUE, markersize=11)
    ax1.scatter(post, y, color=ACCENT, s=55, zorder=3, label="Posterior Mean / 1k words")
    ax1.scatter(obs, y, color=AMBER, marker="D", s=42, zorder=4, label="Observed Rate / 1k words")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['canonical_name']} ({r['convictions']}/{r['word_count']:,}w)" for r in rows], color=TEXT, fontsize=9)
    ax1.set_xlabel("Convicted Fallacy Rate per 1,000 Words (with 90% Gamma-Poisson Upper Bound)", color=MUTED, fontsize=9)
    ax1.set_title("A. Volume-Normalized Logic Rates & Exposure Uncertainty", color=TEXT, fontsize=11, pad=10, loc="left")
    ax1.set_xlim(-0.08, max(ub90) + 0.35)
    ax1.legend(loc="lower right", facecolor=BG_DARK, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5)

    # Panel B: Track 2A Empirical + Track 2B Cross-Event Verdict Summary
    _style_axis(ax2)
    categories = [
        "Track 2A: Verified Fact",
        "Track 2A: Imprecise / Context",
        "Track 2A: Contradicted",
        "Track 2B: Evolution (Excluded)",
        "Track 2B: Unack. Contradiction",
    ]
    auds = data["empirical_audits"]
    counts = [
        sum(1 for a in auds if a["verdict"] == "verified"),
        sum(1 for a in auds if a["verdict"] == "imprecise_missing_context"),
        sum(1 for a in auds if a["verdict"] == "contradicted_misinformation"),
        sum(1 for a in auds if a["verdict"] == "acknowledged_position_evolution"),
        sum(1 for a in auds if a["verdict"] == "unacknowledged_contradiction_indicator"),
    ]
    bar_colors = [GREEN, AMBER, CORAL, ACCENT, CORAL]
    y2 = np.arange(len(categories))[::-1]
    b2 = ax2.barh(y2, counts, color=bar_colors, height=0.56, edgecolor=BORDER)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(categories, color=TEXT, fontsize=9.2)
    ax2.set_xlabel("Count of Audited Claims (All Sources <= 2026-11-30)", color=MUTED, fontsize=9.2)
    ax2.set_title("B. Track 2A Empirical & Track 2B Consistency Audits", color=TEXT, fontsize=11, pad=10, loc="left")
    ax2.set_xlim(0, max(counts) + 1.2)
    for bar, c in zip(b2, counts):
        ax2.text(c + 0.12, bar.get_y() + bar.get_height() / 2, str(c), va="center", color=TEXT, fontsize=9.5)

    fig.suptitle(
        "Empirical Bayes Exposure Bounds & Pre-Cutoff Factual/Consistency Audits",
        color=TEXT,
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "cross_event_and_empirical_audit.png"
    fig.savefig(out, dpi=180, facecolor=BG_DARK)
    plt.close(fig)
    return out


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    verify_snapshot(data)
    fig1 = make_overview_figure(data)
    fig2 = make_audit_and_rate_figure(data)
    print(f"Verified {len(data['adjudications'])} adjudications and {len(data['empirical_audits'])} empirical/consistency audits (cutoff={data['as_of_cutoff']}).")
    print(f"Generated {fig1.name} and {fig2.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
