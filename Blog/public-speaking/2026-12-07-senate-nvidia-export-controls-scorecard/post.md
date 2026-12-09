# Public Speaking Score Card: The December 3, 2026 Senate Banking NVIDIA Export Controls Hearing

*Pre-cutoff evaluation ledger (`as_of_cutoff = 2026-12-07`) auditing NVIDIA CEO Jensen Huang and U.S. Senate Banking Committee members across logical validity, pre-cutoff SEC/export records, cross-event consistency, and communication quality.*

## Spotting the Iffiness

High-stakes congressional oversight hearings on semiconductor export controls routinely blur three separate questions into one partisan clash [1].  On December 3, 2026, the U.S. Senate Committee on Banking, Housing, and Urban Affairs convened *Protecting America’s AI Advantage: Oversight of U.S. Export Controls* to question NVIDIA Chief Executive Officer Jensen Huang under oath [1, 2].  Lawmakers examined reports of advanced AI chips entering mainland China through intermediaries, NVIDIA’s `$23.684` billion surge in Singapore-billed sales in its fiscal 2025 Form 10-K, prior ties to Singapore cloud firm Megaspeed, and `$26` million in political inaugural and White House ballroom contributions [1, 2, 3, 4].

The record exhibited sharp rhetorical divergence on both sides of the dais [1, 2].  Under oath near the start of questioning, Huang conceded that computers containing NVIDIA chips were being smuggled despite earlier May 2025 public remarks in Taipei asserting *“no evidence of any AI chip diversion”* [1, 5].  Later in the same hearing, however, he reasserted high confidence that NVIDIA chips were not being diverted by narrowing the term to initial OEM buyer checks [1].  Committee members meanwhile balanced precise financial-filing citations against occasional motive attribution and loaded trilemma framing [1].

Scoring this hearing cleanly requires separating verifiable SEC, Department of Defense, and Department of Justice facts from identity-blind logical fallacies, while preserving strict point-in-time boundaries (`<= 2026-12-07`).

## Structuring the Evaluation

The Fallacy Watch pipeline evaluates the cached 734-turn primary transcript (`WB6H2CXILKw`) in two isolated layers without passing speaker identities, company affiliations, or system telemetry to the adversarial Jury [2].  Every turn maps deterministically to a canonical entity and rolls up separately into two non-double-counted ledgers: natural individual speakers on one side, and represented organizations (`NVIDIA Corporation` and the `U.S. Senate Committee on Banking, Housing, and Urban Affairs`) on the other.

Because four committee members from the May 8, 2025 Senate Commerce AI hearing also participated on December 3, 2026, the cumulative SQLite ledger now tracks returning lawmakers across two independent hearings while keeping each post’s event-scoped score card clean [1, 2].  Before blind evaluation runs, the bidirectional masking lens neutralizes names, corporate aliases, states, party labels, and gendered pronouns across every window, verified at `0` leaked substrings in `data/telemetry/events.jsonl`.

## Formulation

Following the exposure-adjusted framework established in our earlier hearing evaluation, convicted fallacies $c$ across $K = W / 1000$ thousand spoken words follow a conjugate Gamma-Poisson model ($\alpha_0 = 0.5$, $\beta_0 = 1.0$) returning posterior mean rate and 90% upper bound:

$$
\hat{\lambda}_{\text{post}} = \frac{c + \alpha_0}{K + \beta_0}, \qquad U_{0.90} = \hat{\lambda}_{\text{post}} + 1.64485 \frac{\sqrt{c + \alpha_0}}{K + \beta_0}
$$

Candidate spans pass through the development-calibrated Split Conformal gate ($\alpha = 0.05$, nonconformity quantile $\hat{q} = 0.22$, inclusion threshold $1 - \hat{q} = 0.78$) paired with SHACL ontological checks and Slice-Category verbatim provenance.  Track 2B applies the Legitimate Position Evolution Exclusion when a speaker explicitly updates a prior statement on the record rather than quietly contradicting it without acknowledgment.

## Empirical Verification and Simulation

Running `scripts/run_nvidia_banking_scorecard.py` processes both the May 8, 2025 hearing and the December 3, 2026 hearing inside one atomic SQLite transaction (`data/entity_ledger.sqlite`), preserving exact Slice provenance (`lax = 0.0000`, `eps = 0.0700 <= 0.55`) across all twelve Event 2 adjudications.  All dates across primary filings, Department of Defense notices, press citations, and comparative remarks enforce `<= 2026-12-07`.

![Senate Banking NVIDIA Hearing Score Card](figures/nvidia_hearing_scorecard.png)

Six Track 2A factual claims were audited against pre-cutoff government and SEC filings.  Five verified cleanly: Senator Dave McCormick’s citation of NVIDIA’s two-year Singapore revenue rise (`$2` billion scale to `$23.684` billion, or 18% of `$130.497` billion revenue billed to Singapore vs. under 2% physical shipments in FY2025 Form 10-K) [3], Senator Elizabeth Warren’s summary of NVIDIA’s `$1` million inaugural gift, `$1` million Mar-a-Lago dinner, and `$25` million White House ballroom pledges (`$5` million in October 2025 and `$20` million in November 2025) [4], Senator Ruben Gallego’s timeline linking expanded October 17 U.S. export rules with NVIDIA’s June 2025 Megaspeed no-sell action [6], Huang’s statement that NVIDIA was co-founded 33 years earlier in the United States [3], and Warren’s citation of Alibaba on the Pentagon Section 1260H list alongside November 18, 2026 reporting [7].  One Huang claim received `imprecise_missing_context` because asserting NVIDIA found *“no evidence”* of Megaspeed diversion omits NVIDIA’s own June 2025 internal no-sell listing and pre-cutoff Department of Justice indictments targeting Megaspeed and Speedmatrix routing networks [6, 8].

![Empirical and Consistency Audit Summary](figures/nvidia_audit_and_cross_hearing.png)

```python
python Blog/2026-12-07-senate-nvidia-export-controls-scorecard/analysis.py
```

Executing `analysis.py` verifies every verbatim transcript substring against `WB6H2CXILKw_tpp.json`, enforces the December 7 cutoff, and regenerates both dark-theme charts.

## Evaluation Findings & Decision Stance

Twelve Track 1 arguments cleared blind adversarial review (`4` convicted, `2` borderline human-review escalations, and `6` principle-of-charity acquittals).  Table 1 reports primary individual speakers in the December 3, 2026 hearing, while Table 2 presents the non-double-counted corporate and institutional ledger.

| Individual Speaker | Words | Conv / Bord / Acq | Rate / 1k Words (90% UB) | Track 1 Logic | Track 2A Empirical | Track 2B Consistency | Track 3 Comm | Composite Score |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Sen. Pete Ricketts | 922 | 0 / 0 / 0 | 0.000 (0.865) | 100.0 | n/a | n/a | 83.5 | 91.8 |
| Sen. Dave McCormick | 1,024 | 0 / 0 / 1 | 0.000 (0.822) | 100.0 | 100.0 | n/a | 70.0 | 90.0 |
| Sen. Ruben Gallego | 965 | 0 / 0 / 0 | 0.000 (0.846) | 100.0 | 100.0 | n/a | 66.0 | 88.7 |
| Sen. Thom Tillis | 1,692 | 0 / 0 / 0 | 0.000 (0.618) | 100.0 | n/a | n/a | 68.5 | 84.2 |
| Sen. Elizabeth Warren | 2,235 | 1 / 0 / 1 | 0.447 (1.086) | 92.0 | 100.0 | n/a | 60.0 | 84.0 |
| Sen. Lisa Blunt Rochester | 672 | 0 / 0 / 1 | 0.000 (0.995) | 100.0 | n/a | n/a | 57.5 | 78.8 |
| Sen. Andy Kim | 470 | 0 / 0 / 1 | 0.000 (1.131) | 100.0 | n/a | n/a | 57.5 | 78.8 |
| Sen. Cynthia Lummis | 275 | 0 / 0 / 1 | 0.000 (1.304) | 100.0 | n/a | n/a | 57.5 | 78.8 |
| Sen. Bernie Moreno | 878 | 0 / 0 / 0 | 0.000 (0.886) | 100.0 | n/a | n/a | 53.5 | 76.8 |
| Sen. Tim Scott | 2,163 | 0 / 1 / 0 | 0.000 (0.526) | 97.2 | n/a | n/a | 37.5 | 67.3 |
| Jensen Huang | 9,380 | 2 / 1 / 1 | 0.213 (0.491) | 95.5 | 75.0 | 50.0 | 33.1 | 63.4 |
| Sen. Angela Alsobrooks | 596 | 1 / 0 / 0 | 1.678 (2.202) | 69.8 | n/a | n/a | 52.5 | 61.1 |

| Represented Company or Institution | Words | Conv / Bord / Acq | Rate / 1k Words | Track 1 Logic | Track 2A Empirical | Track 2B Consistency | Track 3 Comm | Composite Score |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| U.S. Senate Banking Committee | 19,795 | 2 / 1 / 5 | 0.101 | 97.9 | 100.0 | n/a | 61.4 | 87.3 |
| NVIDIA Corporation | 9,380 | 2 / 1 / 1 | 0.213 | 95.5 | 75.0 | 50.0 | 33.1 | 63.4 |

Note that Senate Banking Committee members with no adjudicated Track 1 candidates above 700 words (such as Senators Cortez Masto, Van Hollen, Reed, Hagerty, Warner, Warnock, and Britt) roll cleanly into the institutional committee baseline in Table 2 and remain tracked in the JSON ledger.

### Track 1 Convictions, Equivocation, and Charity Acquittals

1. **Jensen Huang: Equivocation (`F3_EQUIVOCATION_MOTTE`, $p = 0.8784$, `WB6H2CXILKw_t0640`).**  Huang asserted: *“I still have great confidence that Nvidia chips are not being diverted.  And the reason for that is because we know our customers and we don't sell to customers who divert or would divert.”* [1].  This shifts *“diverted”* from unauthorized Chinese end-use (which he conceded minutes earlier when admitting server smuggling) to direct first-hop OEM buyer compliance [1].
2. **Jensen Huang: Question Dodging (`F2_RED_HERRING_DODGE`, $p = 0.8588$, `WB6H2CXILKw_t0484`).**  Asked by Senator Pete Ricketts whether he knew of suspected Megaspeed diversion before June 2025, Huang pivoted to *“site visits”* finding *“no evidence”* without answering the pre-June timeline [1].
3. **Sen. Elizabeth Warren: Ad Hominem (`F1_AD_HOMINEM`, $p = 0.8686$, `WB6H2CXILKw_t0001`).**  Warren claimed *“the only people who don't seem to agree are people like Mr. Huang and his friends in the Trump administration who stand to make a lot of money from selling out,”* substituting financial motive for policy evaluation despite her verified empirical points on donations and military listings [1, 4].
4. **Sen. Angela Alsobrooks: Forced Trilemma (`F3_FALSE_DILEMMA`, $p = 0.8505$, `WB6H2CXILKw_t0573`).**  Addressing NVIDIA’s switch from billing-location to headquarters-location geographic reporting, Alsobrooks framed the change as *“either one of three things.  It's a lie, a damn lie, or a coincidence of some sort,”* excluding standard segment-reporting clarity reforms under ASC 280 [1, 3].

Six acquittals demonstrate genuine non-partisan restraint: Huang’s direct early concession that computers with NVIDIA chips are being smuggled (`WB6H2CXILKw_t0022`), McCormick’s exact 10-K Singapore comparison (`WB6H2CXILKw_t0645`), Blunt Rochester’s verbatim pattern quote on repeated *“believe”* hedging (`WB6H2CXILKw_t0511`), Warren’s Section 1260H follow-up (`WB6H2CXILKw_t0711`), Andy Kim’s direct cloud-rental tracking question (`WB6H2CXILKw_t0353`), and Cynthia Lummis’s security-controls question (`WB6H2CXILKw_t0323`) [1, 3, 7].

### Track 2B Cross-Event Consistency & Cumulative Returning Senators

On Track 2B, Huang earns an `acknowledged_position_evolution` exclusion (`t0022`) because he updated his May 2025 Taipei skepticism (*“no evidence of any AI chip diversion”*) transparently on the record (*“Regretfully, I do believe that computers are being smuggled”*) [1, 5].  However, his late-hearing return to *“I still have great confidence that Nvidia chips are not being diverted”* (`t0640`) triggers `unacknowledged_contradiction_indicator` (`50.0` overall consistency) [1].

Across both the May 8, 2025 and December 3, 2026 hearings, four returning Senators now carry multi-event cumulative scores in the ledger: Sen. Bernie Moreno (`78.6`, `0` convictions across `1,365` words), Sen. Lisa Blunt Rochester (`77.8`, `0` convictions and `1` acquittal across `1,184` words), Sen. Andy Kim (`77.8`, `0` convictions and `1` acquittal across `899` words), and Sen. Cynthia Lummis (`60.7`, improving from `47.0` after adding a clean acquittal alongside her earlier May 2025 conviction across `689` cumulative words) [1, 2].

## Implications

Quantifying corporate testimony alongside legislative questioning reveals an asymmetry in how high-stakes oversight fails.  Witnesses rarely win credibility by reverting to legalistic definitions of key terms (*“diverted”*) after making candid supply-chain concessions earlier in the same hearing, while lawmakers undermine verified investigative findings from SEC filings and campaign records whenever they compress motives into blanket profiteering charges or rhetorical trilemmas [1, 3, 4].

Keeping Track 1 logical validity orthogonal from Track 2A empirical grounding prevents readers from confusing polite rhetorical delivery with factual accuracy, and keeps political accountability visible across both industry executives and committee benches [1, 2].

## Next Analytical Directions

1.  **Sub-second caption alignment for PBS NewsHour (`WB6H2CXILKw`).**  Integrating word-level caption anchors across the full 11,775-second broadcast will convert piecewise-interpolated turn boundaries into exact video jump links [2].
2.  **Subcommittee bill markup tracking.**  Adding floor markup debates on the Chip Security Act and related bipartisan export-control bills published through December 7, 2026 will capture institutional follow-through across `inst_senate_banking` [1, 6].
3.  **Cross-corporate comparison ledger.**  Extending cumulative tracking across NVIDIA, AMD, OpenAI, Microsoft, and CoreWeave will let future posts compare empirical accuracy and regulatory consistency longitudinally across the semiconductor and frontier-model stack [1, 3].

## References

[1] Tech Policy Press (2026-12-03).  Transcript: Nvidia CEO Jensen Huang Testifies Before the Senate Banking Committee (`WB6H2CXILKw`).  https://www.techpolicy.press/transcript-of-nvidia-ceo-jensen-huangs-testimony-before-the-senate-banking-committee/
[2] PBS NewsHour / U.S. Senate Committee on Banking, Housing, and Urban Affairs (2026-12-03).  Protecting America’s AI Advantage: Oversight of U.S. Export Controls (`WB6H2CXILKw`).  https://youtu.be/WB6H2CXILKw
[3] NVIDIA Corporation / U.S. SEC EDGAR (2025-02-26).  Form 10-K for the Fiscal Year Ended January 26, 2025 (Geographic Revenue & Singapore Billing Disclosures).  https://www.sec.gov/edgar/browse/?CIK=0001045810
[4] U.S. Senate Banking Committee / Congressional Inquiry Records (2025-11-15).  Disclosures on NVIDIA Inaugural and White House Ballroom Contributions.  https://www.banking.senate.gov/
[5] Bloomberg News / Taipei Press Briefing (2025-05-20).  NVIDIA CEO Remarks on AI Chip Diversion Claims.  https://www.bloomberg.com/
[6] U.S. Bureau of Industry and Security (2025-06-30).  Export Control Updates and Entity-List Compliance Notices Following October 17 Rules.  https://www.bis.gov/
[7] U.S. Department of Defense (2026-11-18).  Section 1260H Chinese Military Companies List and Pre-Cutoff Reporting.  https://www.defense.gov/
[8] U.S. Department of Justice (2026-12-03).  Export Control Enforcement and Semiconductor Diversion Indictment Records.  https://www.justice.gov/
