"""
Multi-Agent Extensive-Form Fire of Truth Simulation (Red-Team Patched).

Implements:
1. Unanimous Green stopping rule across all n in {4, 3} players.
2. Endogenous simultaneous slate voting at temperature 1.0 with Traitor
   strategic deflection, bilateral trust covariances, and tie-break revotes.
3. Exact observable-only Bayesian posterior updating (zero label peeking)
   comparing Classic F4 Role Reveal (R_4 in {F, T}) vs. 2025+ Non-Reveal rules.
4. Econometric decomposition of Pot Concentration ('Greed') vs. Security ('Risk Mitigation').
5. Separation of Bohnet-Zeckhauser betrayal aversion (lambda > 1) and
   Prelec (1998) tail-risk probability weighting (gamma = 0.65) relative to H_0.
6. Trial-level endgame behavior synergy checks via pipeline.behavior_archetypes.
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


def _sample_discrete(rng, weights):
    cdf = np.cumsum(weights)
    total = float(cdf[-1])
    if total <= 0.0:
        return int(rng.integers(len(weights)))
    u = rng.random() * total
    return int(np.searchsorted(cdf[:-1], u, side="right"))


def prelec_weight(p, gamma=1.0):
    """Prelec (1998) single-parameter probability weighting function."""
    p_clip = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    if abs(gamma - 1.0) < 1e-9:
        return p_clip
    return float(np.exp(-((-np.log(p_clip)) ** gamma)))


def bayes_update_opponents(prior_q, opp_suspicion, signal_lift, sigma=0.55):
    """
    Exact observable-only Bayesian posterior over opponents {1, 2, 3}.
    Returns (q_post, bf_per_opponent, raw_traitor_numerators) without reading ground truth.
    """
    m = len(opp_suspicion)
    if prior_q <= 1e-9:
        return 0.0, np.ones(m), np.zeros(m)
    mu_t = np.log(signal_lift)
    log_bf = (mu_t * opp_suspicion - 0.5 * (mu_t ** 2)) / (sigma ** 2)
    bf = np.exp(np.clip(log_bf, -20.0, 20.0))
    numerators = (prior_q / float(m)) * bf
    denom = (1.0 - prior_q) + float(np.sum(numerators))
    q_post = float(np.clip(np.sum(numerators) / max(1e-9, denom), 0.001, 0.999))
    return q_post, bf, numerators


def _fast_banishment_vote(roles, suspicion, trust_matrix, vote_noise, tie_noise, u_vote, strategic_traitor=True):
    """Fast pure-Python banishment vote using pre-sampled noise and uniform draws."""
    n = len(roles)
    susp_l = suspicion.tolist()
    trust_l = trust_matrix.tolist()
    vn_l = vote_noise.tolist()
    roles_l = roles.tolist()
    votes = [0] * n
    faithful_idx = [j for j in range(n) if not roles_l[j]]
    f_best = max(faithful_idx, key=lambda j: susp_l[j]) if faithful_idx else 0

    for i in range(n):
        if roles_l[i] and strategic_traitor and faithful_idx:
            votes[f_best] += 1
        else:
            ti = trust_l[i]
            vni = vn_l[i]
            cands = []
            rvals = []
            for j in range(n):
                if j != i:
                    cands.append(j)
                    rvals.append(susp_l[j] - 0.65 * ti[j] + vni[j])
            m = max(rvals)
            w = [math.exp(v - m) for v in rvals]
            thresh = float(u_vote[i]) * sum(w)
            acc = 0.0
            chosen = cands[-1]
            for idx_k in range(len(cands) - 1):
                acc += w[idx_k]
                if acc >= thresh:
                    chosen = cands[idx_k]
                    break
            votes[chosen] += 1

    max_v = max(votes)
    tied = [j for j in range(n) if votes[j] == max_v]
    if len(tied) == 1:
        return tied[0]
    tn_l = tie_noise.tolist()
    return max(tied, key=lambda j: susp_l[j] + tn_l[j])


def run_banishment_vote(rng, roles, suspicion, trust_matrix, strategic_traitor=True):
    """
    Executes a simultaneous slate vote among n_alive players at unit temperature (1.0),
    so +log(signal_lift) induces an exact signal_lift pairwise odds multiplier.
    """
    n = len(roles)
    return _fast_banishment_vote(
        roles,
        suspicion,
        trust_matrix,
        rng.normal(0.0, 0.25, size=(n, n)),
        rng.normal(0.0, 0.15, size=n),
        rng.random(n),
        strategic_traitor=strategic_traitor,
    )


def expected_value_decomposition(q_traitor, r_self, h_hit, n=3):
    """
    Decomposes Delta EV = EV(Banish) - EV(End) into:
      1. Pot Concentration ('Greed') component
      2. Security / Risk-Mitigation component
    """
    pot_conc = ((1.0 - r_self) / (n - 1.0)) - (1.0 / n)
    security = q_traitor * ((1.0 / n) - ((1.0 - r_self) * (1.0 - h_hit) / (n - 1.0)))
    return pot_conc, security, pot_conc + security


def calibrate_empirical_risks(rng, signal_lift=2.2, sigma=0.55, n_cal=2000):
    """
    Estimates state-dependent self-banishment and hit rates directly from
    _fast_banishment_vote with pre-sampled RNG batches.
    """
    def _probe(n, with_traitor):
        self_ban, hits = 0, 0
        t_pos = rng.integers(1, n, size=n_cal)
        trust_raw = rng.uniform(0.1, 0.45, size=(n_cal, n, n))
        trust_all = 0.5 * (trust_raw + np.swapaxes(trust_raw, 1, 2))
        diag_idx = np.arange(n)
        trust_all[:, diag_idx, diag_idx] = 1.0
        susp_all = rng.normal(0.0, sigma, size=(n_cal, n))
        vote_n = rng.normal(0.0, 0.25, size=(n_cal, n, n))
        tie_n = rng.normal(0.0, 0.15, size=(n_cal, n))
        u_v = rng.random((n_cal, n))
        log_lift = np.log(signal_lift)

        for k in range(n_cal):
            roles = np.zeros(n, dtype=bool)
            if with_traitor:
                roles[int(t_pos[k])] = True
                susp_all[k, int(t_pos[k])] += log_lift
            b = _fast_banishment_vote(roles, susp_all[k], trust_all[k], vote_n[k], tie_n[k], u_v[k])
            if b == 0:
                self_ban += 1
            elif with_traitor and roles[b]:
                hits += 1
        return self_ban / float(n_cal), hits / float(n_cal)

    r4_T, h4_T = _probe(4, True)
    r4_F, _ = _probe(4, False)
    r3_T, h3_T = _probe(3, True)
    r3_F, _ = _probe(3, False)
    return {
        "r4_T": r4_T,
        "h4_T": h4_T,
        "r4_F": r4_F,
        "r3_T": r3_T,
        "h3_T": h3_T,
        "r3_F": r3_F,
    }


def simulate_fire_of_truth_multiagent(
    rng,
    q_traitor_f4,
    cal_risks,
    focal_strategy="bayesian_nash",
    other_banish_propensity=0.35,
    signal_lift=2.2,
    betrayal_lambda=1.0,
    prelec_gamma=1.0,
    reveal_roles=True,
    n_trials=1500,
    collect_records=False,
):
    """
    Simulates n_trials multi-agent Final Four games (n=4 -> n=3 -> n=2) with:
    - Pre-sampled random arrays outside the inner loop for sub-second speed.
    - Unanimous Green pouch stopping rule across all alive players.
    - Observable-only Bayesian updating on suspicion and F4 reveal rule.
    """
    payouts = np.zeros(n_trials)
    stop_sizes = np.zeros(n_trials)
    focal_banished_f4 = 0
    f4_vote_trials = 0
    banish_f4_with_traitor = 0
    hit_traitor_f4 = 0

    if collect_records:
        green_pool_flags = np.zeros(n_trials, dtype=bool)
        false_cert_flags = np.zeros(n_trials, dtype=bool)
        high_aversion_flags = np.zeros(n_trials, dtype=bool)
        mod_vocal_flags = np.zeros(n_trials, dtype=bool)
        red_disc_flags = np.zeros(n_trials, dtype=bool)
        lost_endgame_flags = np.zeros(n_trials, dtype=bool)
        won_endgame_flags = np.zeros(n_trials, dtype=bool)

    r4_T = cal_risks["r4_T"]
    r4_F = cal_risks["r4_F"]
    h4_est = cal_risks["h4_T"]
    r3_T = cal_risks["r3_T"]
    r3_F = cal_risks["r3_F"]
    h3_est = cal_risks["h3_T"]

    # Pre-sample all RNG batches outside trial loop
    has_traitor_arr = rng.random(n_trials) < q_traitor_f4
    traitor_pos_arr = rng.integers(1, 4, size=n_trials)
    trust_raw = rng.uniform(0.1, 0.45, size=(n_trials, 4, 4))
    trust_all = 0.5 * (trust_raw + np.swapaxes(trust_raw, 1, 2))
    trust_all[:, np.arange(4), np.arange(4)] = 1.0
    susp_all = rng.normal(0.0, 0.55, size=(n_trials, 4))
    log_lift = float(np.log(signal_lift))
    for k in range(n_trials):
        if has_traitor_arr[k]:
            susp_all[k, int(traitor_pos_arr[k])] += log_lift

    vote4_noise_all = rng.normal(0.0, 0.25, size=(n_trials, 4, 4))
    vote3_noise_all = rng.normal(0.0, 0.25, size=(n_trials, 3, 3))
    tie4_noise_all = rng.normal(0.0, 0.15, size=(n_trials, 4))
    tie3_noise_all = rng.normal(0.0, 0.15, size=(n_trials, 3))
    u_vote4_all = rng.random((n_trials, 4))
    u_vote3_all = rng.random((n_trials, 3))
    u_other4_all = rng.random((n_trials, 4))
    u_other3_all = rng.random((n_trials, 3))

    # Vectorized observable-only Bayesian posterior across all trials at once
    if q_traitor_f4 <= 1e-9:
        q4_est_arr = np.zeros(n_trials)
        raw_nums_all = np.zeros((n_trials, 3))
    else:
        log_bf_all = (log_lift * susp_all[:, 1:] - 0.5 * (log_lift ** 2)) / (0.55 ** 2)
        bf_all = np.exp(np.clip(log_bf_all, -20.0, 20.0))
        raw_nums_all = (q_traitor_f4 / 3.0) * bf_all
        denom_all = np.maximum(1e-9, (1.0 - q_traitor_f4) + np.sum(raw_nums_all, axis=1))
        q4_est_arr = np.clip(np.sum(raw_nums_all, axis=1) / denom_all, 0.001, 0.999)

    for t_idx in range(n_trials):
        has_traitor = bool(has_traitor_arr[t_idx])
        roles = [False, False, False, False]
        if has_traitor:
            roles[int(traitor_pos_arr[t_idx])] = True
        roles_arr = np.array(roles, dtype=bool)
        trust = trust_all[t_idx]
        suspicion = susp_all[t_idx]
        q4_est = float(q4_est_arr[t_idx])
        q4_perc = prelec_weight(q4_est, gamma=prelec_gamma)
        raw_nums = raw_nums_all[t_idx]

        r4_est = q4_perc * r4_T + (1.0 - q4_perc) * r4_F
        pouches_red = [False, False, False, False]
        if focal_strategy == "trusting_early":
            pouches_red[0] = False
        elif focal_strategy == "always_final2":
            pouches_red[0] = True
        else:
            q3_if_f = (q4_perc * (1.0 - h4_est)) / max(1e-6, 1.0 - q4_perc * h4_est)
            ev_stop4 = (1.0 - q4_perc) * 0.25
            ev_cont3 = max(
                (1.0 - q3_if_f) / 3.0,
                (1.0 - r3_T) * (1.0 - q3_if_f * (1.0 - h3_est)) / 2.0,
            )
            ev_after_hit = (1.0 / 3.0) if reveal_roles else ev_cont3
            expected_after_f4 = (q4_perc * h4_est) * ev_after_hit + (1.0 - q4_perc * h4_est) * ev_cont3
            guilt_cost = max(0.0, betrayal_lambda - 1.0) * 0.10 * (1.0 - q4_perc)
            pouches_red[0] = ((1.0 - r4_est) * expected_after_f4 - guilt_cost) > ev_stop4

        if collect_records:
            if not pouches_red[0]:
                green_pool_flags[t_idx] = True
            if (not pouches_red[0]) and q4_est >= 0.25:
                false_cert_flags[t_idx] = True
            if betrayal_lambda >= 1.5:
                high_aversion_flags[t_idx] = True
            if abs(betrayal_lambda - 1.0) < 0.2 and q4_est > 0.0:
                mod_vocal_flags[t_idx] = True

        thresh4 = other_banish_propensity * (0.4 + 0.8 * q4_est)
        for j in range(1, 4):
            if not roles[j]:
                pouches_red[j] = u_other4_all[t_idx, j] < thresh4

        if not any(pouches_red):
            stop_sizes[t_idx] = 4
            pay = 0.0 if has_traitor else 0.25
            payouts[t_idx] = pay
            if collect_records:
                lost_endgame_flags[t_idx] = (pay == 0.0)
                won_endgame_flags[t_idx] = (pay > 0.0)
            continue

        # --- Final Four Banishment Vote ---
        f4_vote_trials += 1
        banished4 = _fast_banishment_vote(
            roles_arr, suspicion, trust, vote4_noise_all[t_idx], tie4_noise_all[t_idx], u_vote4_all[t_idx]
        )
        if has_traitor:
            banish_f4_with_traitor += 1
            if roles[banished4]:
                hit_traitor_f4 += 1

        if banished4 == 0:
            focal_banished_f4 += 1
            stop_sizes[t_idx] = 4
            payouts[t_idx] = 0.0
            if collect_records:
                lost_endgame_flags[t_idx] = True
            continue

        revealed_traitor_f4 = roles[banished4]
        keep = [idx for idx in range(4) if idx != banished4]
        roles3 = roles_arr[keep]
        susp3 = suspicion[keep]
        trust3 = trust[np.ix_(keep, keep)]

        surv_opp_nums = [float(raw_nums[idx - 1]) for idx in keep if idx != 0]
        if reveal_roles:
            if revealed_traitor_f4:
                q3_est = 0.0
            else:
                denom_f = (1.0 - q_traitor_f4) + sum(surv_opp_nums)
                q3_est = float(np.clip(sum(surv_opp_nums) / max(1e-9, denom_f), 0.0, 0.999))
        else:
            q3_est = float(np.clip(q4_est * (1.0 - h4_est), 0.001, 0.999))

        q3_perc = prelec_weight(q3_est, gamma=prelec_gamma)

        # --- Pouch Throw at Final Three ---
        pouches3_red = [False, False, False]
        if focal_strategy == "trusting_early":
            pouches3_red[0] = False
        elif focal_strategy == "always_final2":
            pouches3_red[0] = True
        else:
            if reveal_roles and revealed_traitor_f4:
                # Exact symmetric equilibrium self-risk among 3 known Faithfuls is 1/3 -> zero net EV gain
                _, _, net_c = expected_value_decomposition(0.0, 1.0 / 3.0, h3_est, n=3)
                pouches3_red[0] = (net_c - max(0.0, betrayal_lambda - 1.0) * 0.08) > 1e-4
            else:
                r3_use = q3_perc * r3_T + (1.0 - q3_perc) * r3_F
                _, _, net_c = expected_value_decomposition(q3_perc, r3_use, h3_est, n=3)
                guilt_cost3 = max(0.0, betrayal_lambda - 1.0) * 0.08 * (1.0 - q3_perc)
                pouches3_red[0] = (net_c - guilt_cost3) > 1e-4

        if collect_records and (pouches3_red[0] or (reveal_roles and revealed_traitor_f4 and not pouches3_red[0])):
            red_disc_flags[t_idx] = (pouches3_red[0] and q3_est > 0.15) or (not pouches3_red[0] and q3_est <= 0.15)

        if not (reveal_roles and revealed_traitor_f4):
            thresh3 = other_banish_propensity * (0.3 + 0.8 * q3_est)
            for j in range(1, 3):
                if not roles3[j]:
                    pouches3_red[j] = u_other3_all[t_idx, j] < thresh3

        if not any(pouches3_red):
            stop_sizes[t_idx] = 3
            pay = 0.0 if any(roles3) else (1.0 / 3.0)
            payouts[t_idx] = pay
            if collect_records:
                lost_endgame_flags[t_idx] = (pay == 0.0)
                won_endgame_flags[t_idx] = (pay > 0.0)
            continue

        # --- Final Three Banishment Vote ---
        banished3 = _fast_banishment_vote(
            roles3, susp3, trust3, vote3_noise_all[t_idx], tie3_noise_all[t_idx], u_vote3_all[t_idx]
        )
        if banished3 == 0:
            stop_sizes[t_idx] = 3
            payouts[t_idx] = 0.0
            if collect_records:
                lost_endgame_flags[t_idx] = True
            continue

        keep2 = [idx for idx in range(3) if idx != banished3]
        stop_sizes[t_idx] = 2
        pay = 0.0 if any(roles3[keep2]) else 0.50
        payouts[t_idx] = pay
        if collect_records:
            lost_endgame_flags[t_idx] = (pay == 0.0)
            won_endgame_flags[t_idx] = (pay > 0.0)

    emp_r4 = (focal_banished_f4 / float(f4_vote_trials)) if f4_vote_trials > 0 else 0.0
    emp_h4 = (hit_traitor_f4 / float(banish_f4_with_traitor)) if banish_f4_with_traitor > 0 else 0.0

    records = []
    if collect_records:
        records = [
            {
                "green_pouch_trust_pooling": bool(green_pool_flags[k]),
                "false_certainty_splitting": bool(false_cert_flags[k]),
                "high_betrayal_aversion": bool(high_aversion_flags[k]),
                "moderate_vocal_pooling": bool(mod_vocal_flags[k]),
                "bayesian_red_pouch_discipline": bool(red_disc_flags[k]),
                "lost_endgame_to_traitor": bool(lost_endgame_flags[k]),
                "won_endgame_pot": bool(won_endgame_flags[k]),
            }
            for k in range(n_trials)
        ]

    return {
        "mean_pot": float(np.mean(payouts)),
        "win_rate": float(np.mean(payouts > 0.0)),
        "mean_stop_size": float(np.mean(stop_sizes)),
        "emp_r4": emp_r4,
        "emp_h4": emp_h4,
        "records": records,
    }


def generate_endgame_archetype_records(n_trials_per_arm=800, seed=20261123):
    """Generates pooled multi-strategy trial records for endgame synergy tests."""
    rng = np.random.default_rng(seed)
    cal = calibrate_empirical_risks(rng, signal_lift=2.2, n_cal=1500)
    pooled = []
    for q in [0.33, 0.62, 0.81]:
        for strat, bl in [("bayesian_nash", 1.0), ("bayesian_nash", 2.0), ("trusting_early", 1.5)]:
            out = simulate_fire_of_truth_multiagent(
                rng,
                q,
                cal,
                focal_strategy=strat,
                betrayal_lambda=bl,
                n_trials=n_trials_per_arm // 3,
                collect_records=True,
            )
            pooled.extend(out["records"])
    return pooled


def run_all(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(20261123)

    cal = calibrate_empirical_risks(rng, signal_lift=2.2, n_cal=2000)
    print(
        f"=== EMPIRICAL VOTE CALIBRATION (UNIT TEMP 1.0, SL=2.2) ===\n"
        f"F4 | r4_T={cal['r4_T']:.3f}, r4_F={cal['r4_F']:.3f}, h4_T={cal['h4_T']:.3f}\n"
        f"F3 | r3_T={cal['r3_T']:.3f}, r3_F={cal['r3_F']:.3f}, h3_T={cal['h3_T']:.3f}\n"
    )

    # 1. Exact Econometric Decomposition at Final Three using empirical h3_T
    h3 = cal["h3_T"]
    print(f"=== ECONOMETRIC DECOMPOSITION AT FINAL THREE (h={h3:.3f}) ===")
    for r in [0.25, 0.3333, 0.40, 0.45]:
        pot_c, sec_c, net_c = expected_value_decomposition(0.30, r, h3, n=3)
        denom = (1.0 / 3.0) - ((1.0 - r) * (1.0 - h3) / 2.0)
        q_star = max(0.0, -pot_c / denom) if denom > 0 else 1.0
        print(
            f"r={r:.2f} | PotConc('Greed')={pot_c:+.4f}, Security(@q=0.30)={sec_c:+.4f}, "
            f"NetDeltaEV={net_c:+.4f} | q*={q_star:.3f}"
        )

    # 2. Multi-Agent Unanimous-Stopping Simulation across full prior range q in [0.05, 0.90]
    q_grid = np.linspace(0.05, 0.90, 10)
    res_trust = [simulate_fire_of_truth_multiagent(rng, q, cal, focal_strategy="trusting_early", betrayal_lambda=1.5) for q in q_grid]
    res_nash = [simulate_fire_of_truth_multiagent(rng, q, cal, focal_strategy="bayesian_nash", betrayal_lambda=1.0) for q in q_grid]
    res_attach = [simulate_fire_of_truth_multiagent(rng, q, cal, focal_strategy="bayesian_nash", betrayal_lambda=2.0) for q in q_grid]
    res_prelec = [simulate_fire_of_truth_multiagent(rng, q, cal, focal_strategy="bayesian_nash", betrayal_lambda=1.0, prelec_gamma=0.65) for q in q_grid]
    res_always2 = [simulate_fire_of_truth_multiagent(rng, q, cal, focal_strategy="always_final2", betrayal_lambda=1.0) for q in q_grid]
    res_norev = [simulate_fire_of_truth_multiagent(rng, q, cal, focal_strategy="bayesian_nash", betrayal_lambda=1.0, reveal_roles=False) for q in q_grid]

    ev_trust = np.array([x["mean_pot"] for x in res_trust])
    ev_nash = np.array([x["mean_pot"] for x in res_nash])
    ev_attach = np.array([x["mean_pot"] for x in res_attach])
    ev_prelec = np.array([x["mean_pot"] for x in res_prelec])
    ev_always2 = np.array([x["mean_pot"] for x in res_always2])
    ev_norev = np.array([x["mean_pot"] for x in res_norev])

    win_trust = np.array([x["win_rate"] for x in res_trust])
    win_nash = np.array([x["win_rate"] for x in res_nash])
    win_always2 = np.array([x["win_rate"] for x in res_always2])
    win_norev = np.array([x["win_rate"] for x in res_norev])

    stop_nash = np.array([x["mean_stop_size"] for x in res_nash])
    stop_norev = np.array([x["mean_stop_size"] for x in res_norev])

    idx_mod = int(np.argmin(np.abs(q_grid - 0.33)))
    idx_prod = int(np.argmin(np.abs(q_grid - 0.81)))

    print(f"\n=== MODERATE DOUBT REGIME (q={q_grid[idx_mod]:.2f}, N=1,500 MULTI-AGENT TRIALS) ===")
    print(f"Trusting Early Stopper | MeanPot={ev_trust[idx_mod]:.4f}, WinRate={win_trust[idx_mod]:.3f}")
    print(f"Bayesian-Nash (Reveal) | MeanPot={ev_nash[idx_mod]:.4f}, WinRate={win_nash[idx_mod]:.3f}, EmpR4={res_nash[idx_mod]['emp_r4']:.3f}, EmpH4={res_nash[idx_mod]['emp_h4']:.3f}, Stop={stop_nash[idx_mod]:.2f}")
    print(f"Bayesian-Nash (No-Rev) | MeanPot={ev_norev[idx_mod]:.4f}, WinRate={win_norev[idx_mod]:.3f}, Stop={stop_norev[idx_mod]:.2f}")
    print(f"Prelec Weighting (g=.65)| MeanPot={ev_prelec[idx_mod]:.4f}, WinRate={res_prelec[idx_mod]['win_rate']:.3f}, Stop={res_prelec[idx_mod]['mean_stop_size']:.2f}")
    print(f"Betrayal-Averse (L=2)  | MeanPot={ev_attach[idx_mod]:.4f}, WinRate={res_attach[idx_mod]['win_rate']:.3f}")
    print(f"Always Banish to F2    | MeanPot={ev_always2[idx_mod]:.4f}, WinRate={win_always2[idx_mod]:.3f}")

    print(f"\n=== REALISTIC PRODUCTION-RECRUITMENT REGIME (q={q_grid[idx_prod]:.2f}) ===")
    print(f"Trusting Early Stopper | MeanPot={ev_trust[idx_prod]:.4f}, WinRate={win_trust[idx_prod]:.3f}")
    print(f"Bayesian-Nash (Reveal) | MeanPot={ev_nash[idx_prod]:.4f}, WinRate={win_nash[idx_prod]:.3f}, MeanStopSize={stop_nash[idx_prod]:.2f}")
    print(f"Bayesian-Nash (No-Rev) | MeanPot={ev_norev[idx_prod]:.4f}, WinRate={win_norev[idx_prod]:.3f}, MeanStopSize={stop_norev[idx_prod]:.2f}")
    print(f"Always Banish to F2    | MeanPot={ev_always2[idx_prod]:.4f}, WinRate={win_always2[idx_prod]:.3f}")
    print(f"Bayesian-Nash EV Advantage over Trusting at q={q_grid[idx_prod]:.2f}: {ev_nash[idx_prod] - ev_trust[idx_prod]:+.4f} ({(ev_nash[idx_prod]/ev_trust[idx_prod]-1)*100:+.1f}%)")

    # Endgame Archetype Synergy Check
    pooled_records = generate_endgame_archetype_records(n_trials_per_arm=800, seed=20261123)

    syn_loyalist = compute_behavior_synergy(
        pooled_records,
        ["false_certainty_splitting", "green_pouch_trust_pooling", "high_betrayal_aversion"],
        "lost_endgame_to_traitor",
    )
    print(
        f"\nBlindsided Loyalist Synergy (Logistic LRT) | "
        f"Joint={syn_loyalist['joint_observed_rate']:.3f} vs "
        f"MainEffects={syn_loyalist['additive_expected_rate']:.3f}, "
        f"Excess={syn_loyalist['synergy_excess']:+.3f}, "
        f"p={syn_loyalist['p_value']:.4g}"
    )

    syn_broker = compute_behavior_synergy(
        pooled_records,
        ["moderate_vocal_pooling", "bayesian_red_pouch_discipline"],
        "won_endgame_pot",
    )
    print(
        f"Measured Coalition Broker Synergy (Logistic LRT) | "
        f"Joint={syn_broker['joint_observed_rate']:.3f} vs "
        f"MainEffects={syn_broker['additive_expected_rate']:.3f}, "
        f"Excess={syn_broker['synergy_excess']:+.3f}, "
        f"p={syn_broker['p_value']:.4g}"
    )

    # 3. Plot 2x2 Diagnostic Panels
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.8))

    # Panel A: Expected Pot Share across realistic q in [0.05, 0.90]
    ax = axes[0, 0]
    ax.plot(q_grid * 100, ev_nash * 100, marker="o", linewidth=2.4, color="#1d3557", label="Bayesian-Nash (Classic Reveal, $H_0$)")
    ax.plot(q_grid * 100, ev_norev * 100, marker="v", linewidth=2.0, linestyle="-.", color="#2a9d8f", label="Bayesian-Nash (2025+ No-Reveal)")
    ax.plot(q_grid * 100, ev_prelec * 100, marker="x", linewidth=1.8, linestyle="--", color="#e9c46a", label="Prelec Tail Weighting ($\\gamma=0.65$)")
    ax.plot(q_grid * 100, ev_always2 * 100, marker="^", linewidth=1.8, linestyle="--", color="#e63946", label="Always Banish to Final 2")
    ax.plot(q_grid * 100, ev_attach * 100, marker="d", linewidth=1.8, linestyle=":", color="#6d597a", label="Bohnet-Zeckhauser Guilt ($\\lambda=2.0$)")
    ax.plot(q_grid * 100, ev_trust * 100, marker="s", linewidth=2.0, linestyle=":", color="#457b9d", label="Trusting Early Stopper")
    ax.axvspan(70, 90, color="#f4a261", alpha=0.14, label="Production recruitment regime ($q \\in [70,90]\\%$)")
    ax.set_xlabel("Prior Probability a Traitor Reaches Final Four $q$ (%)", fontsize=10.5)
    ax.set_ylabel("Expected Pot Share (% of Total Prize)", fontsize=10.5)
    ax.set_title("A. Multi-Agent Stopping EV & Rule-Change Sensitivity", fontsize=11.5)
    ax.set_ylim(9.0, 30.0)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=7.2, loc="lower left", ncol=2, frameon=True)

    # Panel B: Classic Reveal vs. 2025+ No-Reveal Win Rate & Stopping Size
    ax = axes[0, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(q_grid * 100, win_nash * 100, marker="o", linewidth=2.2, color="#1d3557", label="Win Rate: Classic Reveal (%)")
    l2 = ax.plot(q_grid * 100, win_norev * 100, marker="v", linewidth=2.0, linestyle="--", color="#e63946", label="Win Rate: 2025+ No-Reveal (%)")
    l3 = ax2.plot(q_grid * 100, stop_nash, marker="s", linewidth=1.8, linestyle=":", color="#2a9d8f", label="Mean Stop Size: Reveal ($N$)")
    l4 = ax2.plot(q_grid * 100, stop_norev, marker="d", linewidth=1.8, linestyle="-.", color="#f4a261", label="Mean Stop Size: No-Reveal ($N$)")
    ax.set_xlabel("Prior Probability a Traitor Reaches Final Four $q$ (%)", fontsize=10.5)
    ax.set_ylabel("Focal Faithful Win Probability (%)", fontsize=10.5, color="#1d3557")
    ax2.set_ylabel("Mean Stopping Coalition Size ($N$)", fontsize=10.5, color="#2a9d8f")
    ax.set_ylim(46.0, 76.5)
    ax2.set_ylim(2.45, 3.35)
    ax.set_title("B. Classic Reveal vs. 2025+ Non-Reveal Finale Shift", fontsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    lines_b = l1 + l2 + l3 + l4
    ax.legend(lines_b, [ln.get_label() for ln in lines_b], fontsize=7.2, loc="upper right", ncol=2, frameon=True)

    # Panel C: Econometric Decomposition of Pot Concentration ('Greed') vs Security
    ax = axes[1, 0]
    r_vals = np.linspace(0.15, 0.50, 71)
    pot_comp = [expected_value_decomposition(0.35, r, h3, n=3)[0] * 100 for r in r_vals]
    sec_comp_35 = [expected_value_decomposition(0.35, r, h3, n=3)[1] * 100 for r in r_vals]
    sec_comp_80 = [expected_value_decomposition(0.80, r, h3, n=3)[1] * 100 for r in r_vals]
    ax.axhline(y=0.0, color="black", linewidth=1.0)
    ax.axvline(x=33.3, color="#e76f51", linestyle="--", linewidth=1.5, label="Symmetric F3 Risk ($r=33.3\\%$)")
    ax.plot(r_vals * 100, pot_comp, linewidth=2.2, color="#2a9d8f", label="Pot Concentration ('Greed', $q=0$)")
    ax.plot(r_vals * 100, sec_comp_35, linewidth=2.2, linestyle="--", color="#264653", label="Security Gain ($q=35\\%$)")
    ax.plot(r_vals * 100, sec_comp_80, linewidth=2.2, linestyle="-.", color="#e63946", label="Security Gain ($q=80\\%$)")
    ax.set_xlabel("Focal Player Self-Banishment Risk $r$ (%)", fontsize=10.5)
    ax.set_ylabel("Marginal EV Component (% of Pot)", fontsize=10.5)
    ax.set_ylim(-10.0, 27.0)
    ax.set_title("C. Econometric Split: Pot Concentration vs. Security", fontsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    # Panel D: Critical Doubt Threshold q*(r)
    ax = axes[1, 1]
    q_crit = []
    for r in r_vals:
        pot_c = ((1.0 - r) / 2.0) - (1.0 / 3.0)
        denom = (1.0 / 3.0) - ((1.0 - r) * (1.0 - h3) / 2.0)
        q_crit.append(max(0.0, -pot_c / denom) * 100 if denom > 1e-9 else 100.0)
    ax.plot(r_vals * 100, q_crit, linewidth=2.4, color="#1d3557", label="Critical Threshold $q^*(r)$")
    ax.fill_between(r_vals * 100, q_crit, 100, color="#2a9d8f", alpha=0.16, label="'Banish Again' Strictly Dominates")
    ax.axvline(x=33.3, color="#e76f51", linestyle="--", linewidth=1.5, label="Pot-concentration boundary ($r=33.3\\%$)")
    ax.set_xlabel("Focal Player Self-Banishment Risk $r$ (%)", fontsize=10.5)
    ax.set_ylabel("Minimum Residual Traitor Risk $q^*$ (%)", fontsize=10.5)
    ax.set_title("D. Critical Suspicion Threshold at Final Three", fontsize=11.5)
    ax.set_ylim(-2, 45)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "fire_of_truth_equilibrium.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\nPlot saved to {out_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_all(os.path.join(script_dir, "figures"))
