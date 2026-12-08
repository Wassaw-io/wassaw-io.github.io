# The Fire of Truth as a Multi-Player Centipede Game: Why Rational Faithfuls Over-Banish at Final Four

Four players stand around the Fire of Truth with a six-figure prize pot resting inches away.  They have spent two weeks eating breakfast together, surviving midnight murders, and arguing across the Roundtable.  When they toss their pouches into the fire, green flames rise if everyone throws Green, whereas even a single Red pouch forces another banishment vote.  Minutes later, an eliminated Faithful stands at the podium while commentators online accuse the Red-pouch voter of irrational paranoia or greed.

In this evaluation, we test the recurring fansite and player claim that Faithfuls who vote “Banish Again” at the Final Four or Final Three act out of irrational paranoia or greed rather than strategic necessity.  Our multi-lens framework integrates extensive-form game theory, econometric payoff decomposition, observable-only Bayesian posterior updating, Bohnet and Zeckhauser betrayal aversion, Prelec probability weighting, and Kripke epistemic logic.  The accompanying simulation `simulation.py` evaluates `1,500` multi-agent endgames across ten prior Traitor levels under both Classic Role Reveal rules and the 2025+ Non-Reveal format.  Applying our explicit decision rule yields a **Falsified** verdict on the fan claim: in the realistic production-recruitment regime (`q = 0.81`), Bayesian-Nash stopping improves expected pot share by `+78.9%` (`0.2607` vs. `0.1457`) and raises Faithful win probability by `+23.3` percentage points (`65.4%` vs. `42.1%`).

## 1. Spotting the Iffiness and Structuring the Evaluation

Fan discussions across UK, US, Australian, and New Zealand finales repeatedly combine the **Outcome Bias & Small-Sample Variance Fallacy** with the in-castle **False Epistemic Certainty Fallacy** whenever an innocent Faithful is cut at Final Three.  Four structural red flags point toward an underlying mechanism rather than mere paranoia.

1.  **Unanimous Stopping Asymmetry:**  Ending the game requires every alive player to choose Green, whereas one Red choice triggers another banishment vote.  Because any concealed Traitor earns maximum payoff when Faithfuls stop early, Traitors pool on Green and push all downside stopping risk onto trusting Faithfuls [1].
2.  **Conflating Security with Greed:**  Public criticism treats cutting an ally as synonymous with greedily shrinking the prize split from `1/3` to `1/2`, ignoring the orthogonal risk-mitigation term.
3.  **Ignoring Recruitment Boundary Conditions:**  Production blackmail and mid-season recruitment mechanics ensure that at least one Traitor typically reaches the Final Four (`q in [0.70, 0.90]`), making zero-risk assumptions unrealistic.
4.  **Broadcast Hindsight Distortion:**  Audiences know every cloak color in advance and watch warm friendship edits, concealing the harsh payoff matrix facing uninformed contestants [2].

We modeled the Fire of Truth as a multi-agent stopping game calibrated with endogenous simultaneous slate voting at unit softmax temperature (`1.0`) rather than pooling small counts of aired finales that confound strategy with cast charisma.  Our adversarial audit also closed four modeling pitfalls: enforcing unanimous Green stopping, eliminating ground-truth label peeking from player posteriors, replacing exogenous banishment constants with state-dependent calibrated risks, and comparing Classic Role Reveal against the 2025+ Non-Reveal format.

Under our pre-specified quantitative decision rule in the production-recruitment regime (`q = 0.81`), the “irrational paranoia or greed” claim is **Falsified** if Bayesian-Nash stopping beats a Trusting Early Stopper by more than `15%` in expected pot share and more than `10` percentage points in win probability, **Conditional** if both lie within `5` percentage points, and **Confirmed** if early Green stopping outperforms on both metrics.

## 2. Theoretical and Multi-Lens Formulation

### 2.1 Extensive-Form Game Theory & Epistemic Logic

Under *The Traitors* rules, the Fire of Truth stops at size $n \in \{4, 3\}$ only when every player throws Green ($a_j = G$) [1, 3]:

$$\Pr(\text{Stop at } n) = \prod_{j=1}^{n} \mathbb{1}\{a_j = G\}$$

Any single Red pouch forces an immediate banishment vote over targets $j \neq i$.  Within a Kripke epistemic frame, Faithfuls observe only public pouch colors and verbal promises [2].  Because any Traitor $\theta_i = T$ collects the pot upon premature termination (`1` share vs. `0` if banished), pooling on $a_i = G$ weakly dominates throwing Red, turning Green promises into pure cheap talk [1].

### 2.2 Econometric Decomposition: Pot Concentration vs. Security

At Final Three ($n = 3$), let $q \in [0, 1]$ denote residual Traitor probability among the two opponents, $r \in (0, 1)$ personal banishment risk upon a revote, and $h$ the conditional probability of eliminating the Traitor when one exists.  Stopping yields expected share $\frac{1 - q}{3}$, whereas banishing again yields $(1 - r)\frac{1 - q(1 - h)}{2}$.  Subtracting isolates two distinct incentives:

$$\Delta \mathrm{EV}(q, r, n=3) = \underbrace{\left(\frac{1 - r}{2} - \frac{1}{3}\right)}_{\text{Pot Concentration / Greed}} + \underbrace{q\left(\frac{1}{3} - \frac{(1 - r)(1 - h)}{2}\right)}_{\text{Security / Risk Mitigation}}$$

When retaliation risk stays below symmetric risk (`r < 1/3`), pot concentration alone favors another vote even at $q = 0$.  Whenever personal risk exceeds `1/3`, pot concentration turns negative, and rational banishing requires suspecting a Traitor above the critical security threshold:

$$q^*(r) = \max\!\left(0,\; \frac{\frac{1}{3} - \frac{1 - r}{2}}{\frac{1}{3} - \frac{(1 - r)(1 - h)}{2}}\right)$$

Because a single surviving Traitor reduces every Faithful payout to zero, $q^*(r)$ remains modest even under substantial personal vote exposure.

### 2.3 Bayesian Revelation, Betrayal Aversion, and Probability Weighting

Under **Classic Role Reveal** rules, eliminating a player at Final Four reveals role $R_4 \in \{F, T\}$ publicly.  Observing opponent suspicions $s_{1:3}$ yields an exact observable-only Bayes factor $BF_k$ per opponent, updating $q_4$ without reading hidden truth, and Final Four disclosure splits residual Final Three doubt $q_3$:

$$q_3 = \begin{cases} 0, & \text{if } R_4 = T \\ \dfrac{q_4(1 - h_4)}{1 - q_4 h_4}, & \text{if } R_4 = F \end{cases}$$

Under the **2025+ Non-Reveal** format adopted in UK Series 3 and US Season 3, eliminated players depart without disclosing $R_4$.  Integrating out the hidden identity leaves unconditional residual risk near $q_3 = q_4(1 - h_4)$, keeping residual doubt positive even after Faithfuls actually eliminated the Traitor at Final Four.

Two behavioral preferences further distort decisions away from risk-neutral $H_0$.  First, Bohnet and Zeckhauser betrayal aversion ($\lambda_{\text{betrayal}} > 1$) paired with Kleinian splitting imposes moral guilt when cutting an innocent partner, pushing players toward Green pooling even at high $q$ [4, 5].  Second, Prelec probability weighting ($w(p) = \exp(-(-\ln p)^\gamma)$, $\gamma = 0.65$) inside Prospect Theory overweights small tail risks $q < e^{-1}$ relative to objective probability, amplifying caution near low $q$ [6, 7].

## 3. Empirical Simulation and Diagnostics

The script `simulation.py` calibrates state-dependent voting risks across `2,000` empirical probes at unit softmax temperature (`1.0`, Traitor log-odds lift `2.2`, giving Final Four `r4_T = 0.181`, `r4_F = 0.253`, `h4_T = 0.482`, and Final Three `r3_T = 0.218`, `r3_F = 0.331`, `h3_T = 0.558`), using exact symmetric risk `1/3` once a Traitor reveal clears the Final Three table.  It then simulates `1,500` multi-agent endgames at each of ten $q$ values in `[0.05, 0.90]`.

![Multi-Agent Fire of Truth Equilibrium and Econometric Decomposition](figures/fire_of_truth_equilibrium.png)

| Self-Risk `r` (at `h3 = 0.558`) | Pot Concentration (`q = 0`) | Security Gain (`q = 0.30`) | Net Delta EV (`q = 0.30`) | Critical Threshold `q*` |
| :--- | :--- | :--- | :--- | :--- |
| `0.25` | `+0.0417` | `+0.0503` | `+0.0919` | `0.000` |
| `0.3333` | `+0.0000` | `+0.0558` | `+0.0558` | `0.000` |
| `0.40` | `-0.0333` | `+0.0602` | `+0.0269` | `0.166` |
| `0.45` | `-0.0583` | `+0.0635` | `+0.0052` | `0.275` |

| Endgame Strategy | Mean Pot (`q = 0.33`) | Win Rate (`q = 0.33`) | Mean Pot (`q = 0.81`) | Win Rate (`q = 0.81`) |
| :--- | :--- | :--- | :--- | :--- |
| **Bayesian-Nash (Reveal)** | `0.2477` | `54.7%` | **`0.2607`** | **`65.4%`** |
| **Bayesian-Nash (2025+ No-Rev)** | `0.2577` | `51.5%` | `0.2560` | `51.2%` |
| **Prelec Weighting (`gamma = 0.65`)** | `0.2438` | `54.3%` | `—` | `—` |
| **Betrayal-Averse (`lambda = 2.0`)** | `0.2464` | `70.7%` | `—` | `—` |
| **Always Banish to F2** | `0.2587` | `51.7%` | `0.2583` | `51.7%` |
| **Trusting Early Stopper** | `0.1961` | `63.6%` | `0.1457` | `42.1%` |

Note that at `r = 0.40` along the curves plotted in Panel C (`q = 0.35` and `q = 0.80`), Security Gain reaches `+7.03%` (`net +3.69%`) at `q = 0.35` and `+16.06%` (`net +12.73%`) at `q = 0.80`, exceeding the `-3.33%` Pot Concentration term by wide margins.

## 4. Evaluation Findings and Decision Stance

Under our quantitative decision rule at `q = 0.81`, the claim that Faithfuls throw Red out of irrational paranoia or greed is **Falsified**.  Bayesian-Nash stopping earns `+0.1149` more expected pot share (`+78.9%` relative improvement, above the `15%` falsification bar) and wins `23.3` percentage points more often (`65.4%` vs. `42.1%`, well past the `10`-point threshold).

1.  **Downside Asymmetry Dominates Retaliation Risk (Panels C & D):**  Even at `r = 0.40`, where Pot Concentration subtracts `-3.33%` of expected pot share, banishing remains optimal whenever residual doubt exceeds `q* = 16.6%`.  At `r = 0.45`, the break-even risk threshold rises only to `27.5%`.
2.  **Why Classic Reveal Prevents Wasteful Final Two Votes (Panels A & B):**  At `q = 0.81`, Classic Role Reveal Bayesian-Nash wins `65.4%` of endgames (`MeanStopSize = 2.87`) vs. `51.7%` for Always Banish to Final Two, because seeing `R_4 = T` lets surviving Faithfuls stop cleanly at Final Three.
3.  **Effect of the 2025+ Non-Reveal Rule (Panel B):**  Removing Final Four disclosures eliminates the safe `R_4 = T` exit.  At `q = 0.81`, Bayesian win probability drops by `-14.2` percentage points (`65.4%` down to `51.2%`) and mean stopping coalition size shrinks from `2.87` to `2.60`, pushing rational players toward Final Two even when a Traitor already left at Final Four.
4.  **Separating Betrayal Aversion from Probability Distortion:**  In the moderate-doubt regime (`q = 0.33`), Bohnet and Zeckhauser guilt (`lambda = 2.0`) stops early on clean signals and lifts raw win rate to `70.7%` (`MeanPot = 0.2464`), whereas Prelec probability weighting (`gamma = 0.65`) tracks Bayesian caution closely (`54.3%` win rate, `MeanPot = 0.2438`) [4, 6, 7].
5.  **Archetype Synergy Tests:**  Across `2,394` pooled multi-strategy endgame trials spanning `q in {0.33, 0.62, 0.81}`, **The Measured Coalition Broker** (`moderate_vocal_pooling` + `bayesian_red_pouch_discipline`) converts wins at `81.9%` vs. `79.1%` main-effects logistic expectation (`synergy_excess = +2.8` pp, `p = 0.001005`), confirming a modest statistically reliable positive interaction.  Meanwhile, **The Blindsided Loyalist** (`false_certainty_splitting` + `green_pouch_trust_pooling` + `high_betrayal_aversion`) loses `50.8%` vs. `50.8%` additive expectation (`Excess = +0.000`, `p = 1.0`), indicating that unconditional Green pooling alone already explains its elevated loss risk without additional interaction.

## 5. Strategic, Behavioral, and Methodological Implications

### What to Watch For Next Episode

During the next Fire of Truth, check whether the format discloses the Final Four eliminated player’s role [2].  Under Classic Reveal, if the eliminated player declares they are Faithful (`R_4 = F`), watch whether tired allies throw Green immediately out of friendship or guilt while a concealed Traitor smiles quietly right before the pot flames burn **green**.  Under the 2025+ Non-Reveal rule, expect rational finalists to push toward Final Two almost automatically whenever suspicion lingered past Episode 9.

### Generalization Beyond *The Traitors*

Unanimous sign-off requirements in security vetting, corporate board approvals, and multi-agent AI consensus protocols generate the same Centipede-style fragility whenever one adversarial insider spoils collective payoff [3].  Without verified disclosure between verification steps, rational defenders repeat costly vetoes rather than trusting unverified assurances.

### Limitations and Alternative Interpretations

*   **Exact Risk Measurement Note:**  Table values inspect `q = 0.30`, whereas Panel C plots `q = 0.35` and `q = 0.80`.  All slices evaluate the same calibrated vote hit probability (`h_3 = 0.558`).
*   **Single-Traitor Endgame Prior:**  Our closed-form update assumes at most one Traitor reaches Final Four (`q <= 1` Traitor).  Seasons ending with two intact Traitors at Final Four amplify stopping urgency even further.
*   **Static Pre-Pouch Alliance Matrix:**  Roundtable exchanges between Final Four and Final Three can shock bilateral trust scores mid-finale, shifting individual self-risk `r` before pouches are thrown [4, 5].

## 6. Next Analytical Directions

1.  **Historical Endgame Calibration:**  Populate `data/franchise_endgames_template.csv` with aired US, UK, Australia, Canada, and New Zealand finales to estimate empirical `q_4`, `h_4`, and Final Three elimination rates directly across reveal vs. non-reveal seasons.
2.  **Two-Traitor Endgame Modeling:**  Extend the observable Bayes filter to allow zero, one, or two concealed Traitors at Final Four under Traitor-on-Traitor betrayal dynamics [3].
3.  **Pre-Finale Trust Network Extraction:**  Infer bilateral trust covariances from late-season Roundtable speaking patterns and co-voting transcripts to parameterize `T_ij` empirically [2, 4].

## References

1. Cho, I.-K., & Kreps, D. M. (1987). Signaling games and stable equilibria. *The Quarterly Journal of Economics*, 102(2), 179–221. https://doi.org/10.2307/1885060
2. Fagin, R., Halpern, J. Y., Moses, Y., & Vardi, M. Y. (1995). *Reasoning About Knowledge*. MIT Press.
3. McKelvey, R. D., & Palfrey, T. R. (1992). An experimental study of the centipede game. *Econometrica*, 60(4), 803–836. https://doi.org/10.2307/2951567
4. Bohnet, I., & Zeckhauser, R. (2004). Trust, risk and betrayal. *Journal of Economic Behavior & Organization*, 55(4), 467–484. https://doi.org/10.1016/j.jebo.2003.11.004
5. Klein, M. (1946). Notes on some schizoid mechanisms. *International Journal of Psycho-Analysis*, 27, 99–110.
6. Prelec, D. (1998). The probability weighting function. *Econometrica*, 66(3), 497–527. https://doi.org/10.2307/2998573
7. Kahneman, D., & Tversky, A. (1979). Prospect theory: An analysis of decision under risk. *Econometrica*, 47(2), 263–291. https://doi.org/10.2307/1914185
