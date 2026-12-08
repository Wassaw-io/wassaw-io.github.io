"""
Competing-Risks Survival, Conformity Cascade, Sensitivity Phase, and Edit-Bias
Simulation for The Traitors (Red-Team Patched).

Models 1,000 simulated seasons (N=20: 3 initial Traitors, 17 Faithfuls) with:
1. No self-voting and strategic Traitor vote coordination onto high-suspicion Faithfuls.
2. Uniform random tie-breaking at every Roundtable vote.
3. Mid-season Traitor recruitment (if Traitors drop to 1 with >6 players alive).
4. Goodhart U-shaped suspicion (tau_L = 0.28, tau_H = 0.55) with quiet-penalty
   sensitivity sweep alpha_1 in [0.0, 3.0].
5. Shuffled, random-tie-broken Asch conformity sweep (n=800 per gamma).
6. Trial-level binary behavior records to evaluate superadditive archetype synergy.
"""

import math
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pipeline.behavior_archetypes import compute_behavior_synergy


def _sample_list_weighted(rng, weights):
    """Fast pure-Python discrete weighted sampler on small (N <= 20) lists."""
    total = sum(weights)
    if total <= 0.0:
        return int(rng.integers(len(weights)))
    threshold = rng.random() * total
    acc = 0.0
    last_idx = len(weights) - 1
    for idx in range(last_idx):
        acc += weights[idx]
        if acc >= threshold:
            return idx
    return last_idx


def _sample_discrete(rng, weights):
    """Fast O(N) discrete sampler using cumulative weights."""
    cdf = np.cumsum(weights)
    total = float(cdf[-1])
    if total <= 0.0:
        return int(rng.integers(len(weights)))
    u = rng.random() * total
    return int(np.searchsorted(cdf[:-1], u, side="right"))


def simulate_season(
    rng,
    n_players=20,
    n_traitors=3,
    alpha_quiet=2.2,
    alpha_loud=1.8,
    tau_low=0.28,
    tau_high=0.55,
    conformity_gamma=0.35,
    deception_signal=0.18,
    initial_anxiety=0.25,
    enable_recruitment=True,
):
    """
    Simulates a single season up to the Final Four threshold (or <=4 players).
    Excludes self-voting, coordinates Traitors onto non-Traitor targets,
    breaks ties uniformly at random, and models one mid-season recruitment.
    """
    is_traitor = np.zeros(n_players, dtype=bool)
    is_traitor[:n_traitors] = True
    rng.shuffle(is_traitor)
    initial_traitor = is_traitor.copy()
    ever_traitor = is_traitor.copy()

    salience = rng.uniform(0.0, 1.0, size=n_players)
    alive = np.ones(n_players, dtype=bool)
    fate = np.array(["survived"] * n_players, dtype=object)
    rounds_survived = np.zeros(n_players, dtype=int)

    # Round-1 / entry behavioral flags (recorded prior to elimination to prevent survival bias)
    round1_affect_policed = np.zeros(n_players, dtype=bool)
    round1_conformity_pivoted = np.zeros(n_players, dtype=bool)

    group_anxiety = float(initial_anxiety)
    recruited_once = False
    round_num = 0

    while np.sum(alive) > 4 and np.sum(alive & is_traitor) > 0 and round_num < 12:
        round_num += 1
        alive_idx = np.where(alive)[0]
        rounds_survived[alive_idx] = round_num

        # 1. Roundtable suspicion score: quiet_pen scales strictly with alpha_quiet
        quiet_pen = np.maximum(0.0, tau_low - salience[alive_idx]) * (alpha_quiet * (1.0 + 0.65 * group_anxiety))
        loud_pen = np.maximum(0.0, salience[alive_idx] - tau_high) * (alpha_loud * (1.0 + 0.50 * group_anxiety))
        leakage = np.where(is_traitor[alive_idx], deception_signal, 0.0)
        base_suspicion = (
            0.35
            + quiet_pen
            + loud_pen
            + leakage
            + rng.normal(0.0, 0.22, size=len(alive_idx))
        )

        if round_num == 1:
            round1_affect_policed[alive_idx] = ((quiet_pen > 0.12) | (loud_pen > 0.12)) & (group_anxiety >= 0.30)

        # 2. Simultaneous + Sequential Asch Conformity Roundtable Vote (fast Python loop)
        n_alive = len(alive_idx)
        base_w = np.exp(2.4 * base_suspicion).tolist()
        base_w_sum = sum(base_w)
        votes = [0] * n_alive

        voter_order = rng.permutation(n_alive).tolist()
        n_early = max(2, int(0.35 * n_alive))
        alive_t = is_traitor[alive_idx].tolist()
        faithful_local = [k for k, t_flag in enumerate(alive_t) if not t_flag]
        f_weights = [base_w[k] for k in faithful_local]
        total_votes_cast = 0

        for step_k, v_local in enumerate(voter_order):
            if alive_t[v_local] and faithful_local:
                target_local = faithful_local[_sample_list_weighted(rng, f_weights)]
            else:
                indep_denom = max(1e-12, base_w_sum - base_w[v_local])
                other_votes_sum = total_votes_cast - votes[v_local]
                if step_k >= n_early and other_votes_sum > 0 and conformity_gamma > 0.0:
                    w_combined = [
                        0.0
                        if j == v_local
                        else (1.0 - conformity_gamma) * (base_w[j] / indep_denom)
                        + conformity_gamma * (votes[j] / other_votes_sum)
                        for j in range(n_alive)
                    ]
                    target_local = _sample_list_weighted(rng, w_combined)
                    if round_num == 1 and votes[target_local] == max(votes):
                        round1_conformity_pivoted[alive_idx[v_local]] = True
                else:
                    w_tmp = base_w[v_local]
                    base_w[v_local] = 0.0
                    target_local = _sample_list_weighted(rng, base_w)
                    base_w[v_local] = w_tmp
            votes[target_local] += 1
            total_votes_cast += 1

        max_v = max(votes)
        tied_local = [j for j, v in enumerate(votes) if v == max_v]
        banished_local = tied_local[int(rng.integers(len(tied_local)))]
        banished_global = int(alive_idx[banished_local])
        alive[banished_global] = False
        fate[banished_global] = "banished"

        if is_traitor[banished_global]:
            group_anxiety = max(0.15, group_anxiety - 0.08)
        else:
            group_anxiety = min(1.0, group_anxiety + 0.14)

        if int(np.sum(alive)) <= 4:
            break

        # Mid-season recruitment: if active Traitors drop to 1 with >6 alive, recruit 1 Faithful
        active_traitors = int(np.sum(alive & is_traitor))
        if enable_recruitment and active_traitors == 1 and not recruited_once and int(np.sum(alive)) > 6:
            f_pool = np.where(alive & (~is_traitor))[0]
            if len(f_pool) > 0:
                rec_weights = np.exp(-2.0 * np.abs(salience[f_pool] - 0.35))
                recruit_id = int(f_pool[_sample_discrete(rng, rec_weights)])
                is_traitor[recruit_id] = True
                ever_traitor[recruit_id] = True
                recruited_once = True
                continue

        if int(np.sum(alive & is_traitor)) == 0:
            break

        # 3. Turret Murder: Traitors target high-salience coalition organizers among alive Faithfuls
        faithful_alive = np.where(alive & (~is_traitor))[0]
        if len(faithful_alive) > 0:
            murder_weights = np.exp(2.8 * salience[faithful_alive] + rng.normal(0.0, 0.25, size=len(faithful_alive)))
            murdered_global = int(faithful_alive[_sample_discrete(rng, murder_weights)])
            alive[murdered_global] = False
            fate[murdered_global] = "murdered"

    # Simulated television edit prominence (post-hoc editorial weighting)
    edit_prominence = (
        0.45 * (rounds_survived / 10.0)
        + 0.30 * ever_traitor.astype(float)
        + 0.25 * salience
        + rng.normal(0.0, 0.06, size=n_players)
    )
    edit_prominence = np.clip(edit_prominence, 0.0, 1.2)

    return {
        "initial_traitor": initial_traitor,
        "is_traitor": ever_traitor,
        "salience": salience,
        "rounds_survived": rounds_survived,
        "fate": fate,
        "edit_prominence": edit_prominence,
        "r1_policed": round1_affect_policed,
        "r1_pivoted": round1_conformity_pivoted,
        "conformity_gamma": np.full(n_players, conformity_gamma, dtype=float),
    }


def simulate_conformity_sweep(rng, gammas, n_seasons=2000):
    """
    Measures Roundtable Faithful mis-banishment rate and vote entropy
    across increasing Asch conformity weight gamma (with shuffled roles,
    no self-voting, and random tie-breaking).
    """
    misbanish_rates = []
    mean_entropy = []
    n = 15
    for g in gammas:
        wrong_banish = 0
        entropies = []
        g_f = float(g)
        for _ in range(n_seasons):
            traitor = np.zeros(n, dtype=bool)
            traitor[:3] = True
            rng.shuffle(traitor)

            sal = rng.uniform(0.0, 1.0, size=n)
            susp = (
                0.35
                + np.maximum(0.0, 0.28 - sal) * 2.5
                + np.maximum(0.0, sal - 0.55) * 2.0
                + np.where(traitor, 0.18, 0.0)
                + rng.normal(0.0, 0.22, size=n)
            )
            base_w = np.exp(2.4 * susp).tolist()
            base_sum = sum(base_w)
            votes = [0] * n
            order = rng.permutation(n).tolist()
            t_list = traitor.tolist()
            faithful_idx = [k for k, tf in enumerate(t_list) if not tf]
            f_w = [base_w[k] for k in faithful_idx]
            total_cast = 0

            for step_k, v_i in enumerate(order):
                if t_list[v_i]:
                    t_idx = faithful_idx[_sample_list_weighted(rng, f_w)]
                else:
                    indep_d = max(1e-12, base_sum - base_w[v_i])
                    other_sum = total_cast - votes[v_i]
                    if step_k >= 5 and other_sum > 0 and g_f > 0.0:
                        w_comb = [
                            0.0
                            if j == v_i
                            else (1.0 - g_f) * (base_w[j] / indep_d) + g_f * (votes[j] / other_sum)
                            for j in range(n)
                        ]
                        t_idx = _sample_list_weighted(rng, w_comb)
                    else:
                        w_tmp = base_w[v_i]
                        base_w[v_i] = 0.0
                        t_idx = _sample_list_weighted(rng, base_w)
                        base_w[v_i] = w_tmp
                votes[t_idx] += 1
                total_cast += 1

            inv_cast = 1.0 / float(total_cast)
            entropies.append(-sum((v * inv_cast) * math.log2(v * inv_cast) for v in votes if v > 0))
            max_v = max(votes)
            tied = [j for j, v in enumerate(votes) if v == max_v]
            banished = tied[int(rng.integers(len(tied)))]
            if not t_list[banished]:
                wrong_banish += 1
        misbanish_rates.append(wrong_banish / n_seasons)
        mean_entropy.append(float(np.mean(entropies)))
    return np.array(misbanish_rates), np.array(mean_entropy)


def simulate_quiet_penalty_sweep(rng, alphas, n_seasons=220):
    """
    Sweeps the Goodhart quiet-penalty slope alpha_quiet in [0.0, 3.0] using
    starting-role assignments (eliminating post-Round-6 recruitment conditioning)
    to pinpoint when Q2 pooling overtakes Q1 silence.
    """
    f_advantage = []
    t_advantage = []
    for a_q in alphas:
        tr0_l, sal_l, ft_l = [], [], []
        for _ in range(n_seasons):
            r = simulate_season(rng, alpha_quiet=float(a_q))
            tr0_l.append(r["initial_traitor"])
            sal_l.append(r["salience"])
            ft_l.append(r["fate"])
        tr0 = np.concatenate(tr0_l)
        sal = np.concatenate(sal_l)
        ft = np.concatenate(ft_l)
        q1 = sal < 0.2
        q2 = (sal >= 0.2) & (sal < 0.4)
        f_q1 = float(np.mean(ft[q1 & (~tr0)] == "survived"))
        f_q2 = float(np.mean(ft[q2 & (~tr0)] == "survived"))
        t_q1 = float(np.mean(ft[q1 & tr0] == "survived"))
        t_q2 = float(np.mean(ft[q2 & tr0] == "survived"))
        f_advantage.append((f_q2 - f_q1) * 100.0)
        t_advantage.append((t_q2 - t_q1) * 100.0)
    return np.array(f_advantage), np.array(t_advantage)


def generate_archetype_records(n_seasons=1000, seed=20261116):
    """
    Generates unbiased Round-1 / entry behavioral records across randomized
    castle environments so predictors occur strictly prior to outcomes.
    """
    rng = np.random.default_rng(seed)
    all_traitor, all_init_tr, all_salience, all_fate, all_rounds, all_edit = [], [], [], [], [], []
    all_policed, all_pivoted, all_gamma = [], [], []

    for _ in range(n_seasons):
        res = simulate_season(rng)
        all_init_tr.append(res["initial_traitor"])
        all_traitor.append(res["is_traitor"])
        all_salience.append(res["salience"])
        all_fate.append(res["fate"])
        all_rounds.append(res["rounds_survived"])
        all_edit.append(res["edit_prominence"])

    # Separately generate varied Round-1 / exogenous behavior trials (no survivor bias)
    n_syn = 600
    for _ in range(n_syn):
        g_draw = float(rng.uniform(0.05, 0.70))
        a_draw = float(rng.uniform(0.15, 0.55))
        r_var = simulate_season(rng, conformity_gamma=g_draw, initial_anxiety=a_draw)
        all_policed.append(r_var["r1_policed"])
        all_pivoted.append(r_var["r1_pivoted"])
        all_gamma.append(r_var["conformity_gamma"])

    traitor = np.concatenate(all_traitor)
    init_tr = np.concatenate(all_init_tr)
    salience = np.concatenate(all_salience)
    fate = np.concatenate(all_fate)
    rounds = np.concatenate(all_rounds)
    edit_prom = np.concatenate(all_edit)

    # Re-run deterministic seed pool for records matching all fields cleanly
    rng_rec = np.random.default_rng(seed + 1)
    records = []
    for _ in range(n_syn):
        g_draw = float(rng_rec.uniform(0.05, 0.70))
        a_draw = float(rng_rec.uniform(0.15, 0.55))
        rv = simulate_season(rng_rec, conformity_gamma=g_draw, initial_anxiety=a_draw)
        for k in range(len(rv["fate"])):
            records.append(
                {
                    "extreme_vocal_silence": bool(rv["salience"][k] < 0.2),
                    "moderate_vocal_pooling": bool(0.2 <= rv["salience"][k] < 0.4),
                    "hyper_vocal_dominance": bool(rv["salience"][k] >= 0.8),
                    "goodhart_affect_policing": bool(rv["r1_policed"][k]),
                    "asch_conformity_pivoting": bool(rv["conformity_gamma"][k] >= 0.42),
                    "banished_within_season": bool(rv["fate"][k] == "banished"),
                    "survived_to_endgame": bool(rv["fate"][k] == "survived"),
                    "eliminated_before_endgame": bool(rv["fate"][k] != "survived"),
                }
            )

    return {
        "initial_traitor": init_tr,
        "traitor": traitor,
        "salience": salience,
        "fate": fate,
        "rounds": rounds,
        "edit_prom": edit_prom,
        "records": records,
    }


def run_all(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(20261116)

    n_seasons = 1000
    sim_data = generate_archetype_records(n_seasons=n_seasons, seed=20261116)
    traitor = sim_data["traitor"]
    salience = sim_data["salience"]
    fate = sim_data["fate"]
    rounds = sim_data["rounds"]
    edit_prom = sim_data["edit_prom"]
    records_all = sim_data["records"]

    bins = np.linspace(0.0, 1.0, 6)
    bin_labels = ["Q1\n(0.0-0.2)", "Q2\n(0.2-0.4)", "Q3\n(0.4-0.6)", "Q4\n(0.6-0.8)", "Q5\n(0.8-1.0)"]
    f_banish, f_murder, f_surv = [], [], []
    t_banish, t_surv = [], []

    print(f"=== QUINTILE COMPETING-RISKS SUMMARY (N={n_seasons:,} SEASONS, PATCHED) ===")
    for i in range(5):
        mask = (salience >= bins[i]) & (salience <= bins[i + 1] if i == 4 else salience < bins[i + 1])
        fm = mask & (~traitor)
        tm = mask & traitor

        fb = float(np.mean(fate[fm] == "banished"))
        fmu = float(np.mean(fate[fm] == "murdered"))
        fs = float(np.mean(fate[fm] == "survived"))
        tb = float(np.mean(fate[tm] == "banished"))
        ts = float(np.mean(fate[tm] == "survived"))

        f_banish.append(fb)
        f_murder.append(fmu)
        f_surv.append(fs)
        t_banish.append(tb)
        t_surv.append(ts)

        print(
            f"{bin_labels[i].replace(chr(10), ' ')} | "
            f"Faithful: Banish={fb:.3f}, Murder={fmu:.3f}, Survive={fs:.3f} | "
            f"Traitor: Banish={tb:.3f}, Survive={ts:.3f}"
        )

    best_f_idx = int(np.argmax(f_surv))
    best_t_idx = int(np.argmax(t_surv))
    print(f"\nFaithful Optimal Quintile: {bin_labels[best_f_idx].replace(chr(10), ' ')} (Survive={f_surv[best_f_idx]:.3f} vs Q1={f_surv[0]:.3f}, diff={f_surv[best_f_idx]-f_surv[0]:+.3f})")
    print(f"Traitor Optimal Quintile:  {bin_labels[best_t_idx].replace(chr(10), ' ')} (Survive={t_surv[best_t_idx]:.3f} vs Q1={t_surv[0]:.3f}, diff={t_surv[best_t_idx]-t_surv[0]:+.3f})")
    print(f"All-Player Base Rates | Banish={np.mean(fate=='banished'):.4f}, Murder={np.mean(fate=='murdered'):.4f}, Survive={np.mean(fate=='survived'):.4f}")

    # Edit bias correlations
    corr_sal_edit = float(np.corrcoef(salience, edit_prom)[0, 1])
    corr_rounds_edit = float(np.corrcoef(rounds, edit_prom)[0, 1])
    print(f"Edit Bias Correlations | corr(true_salience, edit)={corr_sal_edit:.3f}, corr(rounds_survived, edit)={corr_rounds_edit:.3f}")

    # Conformity sweep (n=800 per gamma)
    gammas = np.linspace(0.0, 0.75, 9)
    misbanish, entropies = simulate_conformity_sweep(rng, gammas, n_seasons=800)
    print(f"Conformity Sweep (n=800) | gamma=0.00 -> WrongBanish={misbanish[0]:.3f}, Entropy={entropies[0]:.2f} bits | gamma=0.75 -> WrongBanish={misbanish[-1]:.3f}, Entropy={entropies[-1]:.2f} bits")

    # Quiet-penalty sensitivity sweep (n=180 per alpha)
    alphas = np.array([0.0, 0.5, 1.0, 1.4, 1.8, 2.0, 2.2, 2.6, 3.0])
    f_adv, t_adv = simulate_quiet_penalty_sweep(rng, alphas, n_seasons=180)
    f_cross_idx = np.where(f_adv > 0)[0]
    t_cross_idx = np.where(t_adv > 0)[0]
    f_star = alphas[f_cross_idx[0]] if len(f_cross_idx) else np.nan
    t_star = alphas[t_cross_idx[0]] if len(t_cross_idx) else np.nan
    print(f"Quiet-Penalty Sensitivity | alpha_quiet where Q2 > Q1: Faithful >= {f_star:.2f}, Traitor >= {t_star:.2f}")
    print(f"  At alpha_quiet=0.00 -> F(Q2-Q1)={f_adv[0]:+.1f} pp, T(Q2-Q1)={t_adv[0]:+.1f} pp")
    print(f"  At alpha_quiet=2.20 -> F(Q2-Q1)={f_adv[np.argmin(np.abs(alphas-2.2))]:+.1f} pp, T(Q2-Q1)={t_adv[np.argmin(np.abs(alphas-2.2))]:+.1f} pp")

    # Behavior Synergy Evaluation via pipeline.behavior_archetypes
    syn_scapegoat = compute_behavior_synergy(
        records_all,
        ["extreme_vocal_silence", "goodhart_affect_policing", "asch_conformity_pivoting"],
        "banished_within_season",
    )
    print(
        f"Quiet Scapegoat Synergy (Logistic LRT) | "
        f"Joint={syn_scapegoat['joint_observed_rate']:.3f} vs "
        f"MainEffects={syn_scapegoat['additive_expected_rate']:.3f}, "
        f"Excess={syn_scapegoat['synergy_excess']:+.3f}, "
        f"p={syn_scapegoat['p_value']:.4g}, "
        f"support={syn_scapegoat['joint_support']}"
    )

    syn_orchestrator = compute_behavior_synergy(
        records_all,
        ["moderate_vocal_pooling", "asch_conformity_pivoting"],
        "survived_to_endgame",
    )
    print(
        f"Quiet Orchestrator Synergy (Logistic LRT) | "
        f"Joint={syn_orchestrator['joint_observed_rate']:.3f} vs "
        f"MainEffects={syn_orchestrator['additive_expected_rate']:.3f}, "
        f"Excess={syn_orchestrator['synergy_excess']:+.3f}, "
        f"p={syn_orchestrator['p_value']:.4g}, "
        f"support={syn_orchestrator['joint_support']}"
    )

    # Generate 3x2 Diagnostic Figure
    fig, axes = plt.subplots(3, 2, figsize=(13, 13.5))
    x = np.arange(5)

    # Panel A: Faithful Competing Risks
    ax = axes[0, 0]
    ax.plot(x, np.array(f_banish) * 100, marker="o", linewidth=2.2, color="#e07a5f", label="Banished at Roundtable (%)")
    ax.plot(x, np.array(f_murder) * 100, marker="s", linewidth=2.2, color="#81b29a", label="Murdered in Turret (%)")
    ax.plot(x, np.array(f_surv) * 100, marker="^", linewidth=2.4, color="#3d405b", label="Reached Endgame (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=9)
    ax.set_ylabel("Probability (%)", fontsize=10.5)
    ax.set_title("A. Faithful Competing-Risks Outcomes by Salience", fontsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="best")

    # Panel B: Traitor vs Faithful Endgame Survival
    ax = axes[0, 1]
    width = 0.35
    ax.bar(x - width / 2, np.array(f_surv) * 100, width, color="#457b9d", label="Faithful Survival (%)")
    ax.bar(x + width / 2, np.array(t_surv) * 100, width, color="#a4161a", label="Traitor Survival (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=9)
    ax.set_ylabel("Endgame Survival Rate (%)", fontsize=10.5)
    ax.set_title("B. Endgame Survival: Quiet vs. Moderate Pooling", fontsize=11.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="best")

    # Panel C: Quiet-Penalty Sensitivity Phase Curve
    ax = axes[1, 0]
    ax.axhline(y=0.0, color="black", linewidth=1.1)
    ax.plot(alphas, f_adv, marker="o", linewidth=2.2, color="#457b9d", label="Faithful Q2 Advantage over Q1 (pp)")
    ax.plot(alphas, t_adv, marker="^", linewidth=2.2, color="#a4161a", label="Traitor Q2 Advantage over Q1 (pp)")
    ax.axvline(x=2.2, color="#6d597a", linestyle="--", linewidth=1.6, label="Benchmark penalty ($\\alpha_1 = 2.2$)")
    ax.set_xlabel("Goodhart Quiet-Penalty Slope ($\\alpha_1$)", fontsize=10.5)
    ax.set_ylabel("Survival Advantage $S(Q_2) - S(Q_1)$ (pp)", fontsize=10.5)
    ax.set_title("C. Sensitivity Phase: When Moderate Pooling Beats Silence", fontsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel D: Asch Conformity Sweep (Smoothed at n=1,200)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(gammas, misbanish * 100, marker="o", color="#d62828", linewidth=2.2, label="Faithful Mis-Banishment Rate (%)")
    l2 = ax2.plot(gammas, entropies, marker="s", linestyle="--", color="#2a9d8f", linewidth=2.0, label="Vote Entropy (bits)")
    ax.set_xlabel("Asch Conformity Anchor Weight ($\\gamma$)", fontsize=10.5)
    ax.set_ylabel("Mis-Banishment Rate (%)", fontsize=10.5, color="#d62828")
    ax2.set_ylabel("Roundtable Vote Entropy (bits)", fontsize=10.5, color="#2a9d8f")
    ax.set_title("D. Asch Conformity Cascades Collapse Vote Entropy", fontsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    lines = l1 + l2
    labels_c = [ln.get_label() for ln in lines]
    ax.legend(lines, labels_c, fontsize=8.5, loc="center left")

    # Panel E: Edit Selection Bias
    ax = axes[2, 0]
    sample_idx = rng.choice(len(salience), size=1200, replace=False)
    f_mask = ~traitor[sample_idx]
    t_mask = traitor[sample_idx]
    ax.scatter(
        salience[sample_idx][f_mask],
        edit_prom[sample_idx][f_mask],
        c="#457b9d",
        alpha=0.35,
        s=14,
        label="Faithfuls",
    )
    ax.scatter(
        salience[sample_idx][t_mask],
        edit_prom[sample_idx][t_mask],
        c="#a4161a",
        alpha=0.55,
        s=16,
        label="Traitors",
    )
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_xlabel("True Unedited In-Castle Salience ($v_i$)", fontsize=10.5)
    ax.set_ylabel("Observed Broadcast Edit Prominence ($E_i$)", fontsize=10.5)
    ax.set_title(
        f"E. Edit Selection Illusion (r={corr_sal_edit:.2f} vs. Survival r={corr_rounds_edit:.2f})",
        fontsize=11.5,
    )
    ax.grid(True, linestyle="--", alpha=0.45)

    # Panel F: Archetype Superadditivity Check
    ax = axes[2, 1]
    labels_f = ["Base\nRate", "Main-Effects\nAdditive Model", "Quiet Scapegoat\nJoint Combo"]
    vals_f = [
        syn_scapegoat["base_rate"] * 100.0,
        syn_scapegoat["additive_expected_rate"] * 100.0,
        syn_scapegoat["joint_observed_rate"] * 100.0,
    ]
    bars = ax.bar(labels_f, vals_f, color=["#8d99ae", "#457b9d", "#d62828"], width=0.52)
    for bar, val in zip(bars, vals_f):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(vals_f) + 12)
    ax.set_ylabel("Season Banishment Rate (%)", fontsize=10.5)
    ax.set_title(f"F. Archetype Synergy Check (Excess={syn_scapegoat['synergy_excess']*100:+.1f} pp)", fontsize=11.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "survival_hazards_and_cascades.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_all(os.path.join(script_dir, "figures"))
