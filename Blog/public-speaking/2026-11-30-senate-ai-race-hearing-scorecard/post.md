# Public Speaking Score Card: The May 8, 2025 Senate AI Race Hearing

*Pre-cutoff evaluation ledger (`as_of_cutoff = 2026-11-30`) measuring logical discipline, empirical accuracy, cross-event consistency, and communication quality without silent double-counting across individuals and represented institutions.*

## Spotting the Iffiness

Public debates over under-regulated artificial intelligence systems frequently compress complicated statutory, economic, and governance questions into theatrical binaries [1].  On May 8, 2025, the U.S. Senate Committee on Commerce, Science, and Transportation convened *Winning the AI Race: Strengthening U.S. Capabilities in Computing and Innovation* [1, 2].  Four prominent industry executives testified together before committee senators: OpenAI Chief Executive Officer Sam Altman, Microsoft Vice Chair and President Brad Smith, Advanced Micro Devices (AMD) Chair and Chief Executive Officer Dr. Lisa Su, and CoreWeave Co-Founder and Chief Executive Officer Michael Intrator [1].

That hearing was consequential not merely because it assembled leading model developers, cloud infrastructure builders, and semiconductor executives in one room, but because two of the witnesses had testified under oath in Senate Judiciary AI oversight hearings two years earlier [3, 4].  In May 2023 and September 2023, Sam Altman and Brad Smith advocated federal licensing gates, pre-deployment model evaluations, and independent oversight bodies [3, 4].  By May 2025, both witnesses aligned closely with deregulatory framing against pre-approval requirements, while Senator Ted Cruz framed technical standards as covert bans and attributed thirty years of macroeconomic divergence solely to regulatory posture [1, 2].

Evaluating political and corporate testimony reliably requires more than quoting memorable soundbites.  It requires separating identity-blind logical structure from prior institutional history, verifying quantitative claims strictly against documents published before the cutoff date, and crediting speakers when they clarify ambiguities or update positions openly on the record.

## Structuring the Evaluation

The Fallacy Watch pipeline organizes evaluation across twelve nodes and six multiplex graph layers with a strict information firewall between identity lookup and logical adjudication.  Before any candidate argument enters scoring, the transcript ingestor cleans inline turn boundaries across the 325 spoken turns (`pxGE41V04fs`) and aligns word positions against fifteen verified YouTube caption anchors [1, 2].  Turn boundaries retain exact speaker attribution and Question Under Discussion (QUD) state, distinguishing direct answers from partial pivots and evasions.

Next, an identity-masking bidirectional lens strips proper names, corporate entities, state labels, political party identifiers, and gendered pronouns before the Specialist Detector and Charity Skeptic inspect the text in a single simultaneous round.  In the run verified by `data/telemetry/events.jsonl`, zero forbidden entity strings leaked past the firewall across all fourteen adjudicated candidate segments.  Simultaneously, each Judge ruling enforces three compositional invariants: Slice provenance against the exact raw transcript string, Pullback target agreement between Detector and Skeptic on the same claim and QUD identifier, and zero identity leakage when inverting piecewise span offsets back to verbatim quotes.

Finally, the accounting layer separates every metric cleanly into two non-double-counted scopes.  Individual score cards aggregate words, minutes, fallacies, empirical checks, and cross-event consistency strictly for each natural speaker.  A second institutional rollup aggregates official-capacity testimony for OpenAI, Microsoft, AMD, CoreWeave, and participating members of the U.S. Senate Committee on Commerce, Science, and Transportation so one spoken remark never silently inflates two entities inside the same comparison table.

## Formulation

To prevent short speaking turns from appearing artificially distorted or overly clean, raw fallacy counts are modeled as a conjugate Gamma-Poisson exposure process over thousands of words spoken ($K = W / 1000$).  With a weakly informative prior $\alpha_0 = 0.5$ and $\beta_0 = 1.0$, a speaker with $c$ convicted fallacies over $K$ thousand words has posterior mean rate and 90% approximate upper bound:

$$
\hat{\lambda}_{\text{post}} = \frac{c + \alpha_0}{K + \beta_0}, \qquad U_{0.90} = \hat{\lambda}_{\text{post}} + 1.64485 \frac{\sqrt{c + \alpha_0}}{K + \beta_0}
$$

Each Track 1 candidate passage passes through a Split Conformal risk-control layer calibrated on the development bundle (`alpha = 0.05`, giving nonconformity quantile $\hat{q} = 0.22$ and singleton prediction inclusion threshold $1 - \hat{q} = 0.78$).  Arguments whose aggregated Dawid-Skene probability meets SHACL structural slot constraints and reaches the singleton publish deadband ($\ge 0.72$) enter `convicted`, while conditional or base-rate-contested passages with multi-label conformal sets fall into `borderline_hitl`.  Cases where the Charity Skeptic dominates (calibrated `BENIGN` probability $\ge 0.78$) record formal `acquitted` decisions alongside the steelman rationale.

In parallel, each speaker’s Track 1 logic score, Track 2A empirical accuracy score, Track 2B cross-event consistency score, and Track 3 communication quality score combine only across evaluated tracks (each mapped to $[0, 100]$).  Track 2B explicitly enforces a Legitimate Position Evolution Exclusion: when a witness contradicts prior testimony while openly acknowledging an empirical update on the record, the event logs `acknowledged_position_evolution` rather than penalizing undisclosed hypocrisy.

## Empirical Verification and Simulation

Running `scripts/run_senate_ai_scorecard.py` executes the full pipeline over the cached Tech Policy Press transcripts (`pxGE41V04fs`, `TO0J2Yw7usM`, and `fF89vgPgI_w`) and commits an atomic SQLite ledger before exporting `scorecard_data.json` [2, 3, 4].  All fourteen Slice-Category provenance checks passed with zero Lax Triangle Defect (`lax = 0.0000`) and low bounded compositional distortion (`eps = 0.0700` below the `0.55` threshold).  Two dark-theme summary verification scripts in `analysis.py` check transcript grounding, date ceilings (`<= 2026-11-30`), and Gamma-Poisson interval bounds while generating both figures below.

![Hearing Scorecard Overview](figures/hearing_scorecard_overview.png)

Seven Track 2A factual checks tested verifiable quantitative claims made during the May 8 hearing against pre-cutoff primary government, multilateral, and SEC filings.  Three witness assertions verified cleanly against primary benchmarks: Sam Altman’s late-March 2025 disclosure of over 500 million weekly active ChatGPT users [5], Dr. Lisa Su’s statement that AMD hardware powers both Oak Ridge Frontier and Lawrence Livermore El Capitan at the top of the November 2024 TOP500 list [6], and Michael Intrator’s CoreWeave Form S-1 metrics showing over 250,000 GPUs across more than 30 data centers, \$1.9 billion in 2024 revenue, and the March 28, 2025 Nasdaq public listing [7].

Two empirical claims warranted `imprecise_missing_context`, and two directly contradicted public records.  First, Brad Smith cited a 56% fossil and 44% carbon-free US electricity generation split while naming only nuclear, wind, and solar [1].  U.S. Energy Information Administration 2024 utility-scale figures place carbon-free generation near 41% to 42% (about 18% to 19% nuclear and 23% to 24% total renewables, including hydropower omitted from Smith’s list) and fossil generation near 58% to 59% (about 43% natural gas and 15% to 16% coal) [8].  By contrast, Senator Maria Cantwell’s hedged warning that data centers “could be up to 12% of electricity demand in the very near future” matches Lawrence Berkeley National Laboratory’s December 2024 projection range of 6.7% to 12% of U.S. electricity by 2028 [9].

Second, Chairman Ted Cruz stated three factual claims that failed primary verification.  He stated that Congress enacted a “10-year internet tax moratorium” in 1998, whereas Title XI of Public Law 105-277 enacted an initial 3-year moratorium from October 1998 through October 2001 before later congressional extensions and permanent codification in 2016 [10].  He described California SB 1047 as having been “overwhelmingly defeated,” whereas California legislative roll calls show SB 1047 passed both chambers cleanly (Assembly 48 to 16 on August 28, 2024 and Senate 30 to 9 on August 29, 2024) before Governor Gavin Newsom vetoed the bill on September 29, 2024 [11].  Finally, he asserted that identical 1993 US and European economies diverged solely through tech and shale to a greater than 50% US lead today [1].  World Bank WDI nominal current-dollar GDP (`NY.GDP.MKTP.CD`) does show the US (`$6.859T` to `$29.298T`) exceeding the current EU-27 aggregate (`$6.748T` to `$19.501T`) by 50.2% in 2024, yet adding the post-Brexit United Kingdom (`$1.061T` in 1993 and `$3.696T` in 2024) narrows the nominal gap to 26.3%, while Purchasing Power Parity series place US and EU-27 aggregate output within roughly 4% to 7% [12].

![Cross-Event and Empirical Audit](figures/cross_event_and_empirical_audit.png)

```python
python Blog/2026-11-30-senate-ai-race-hearing-scorecard/analysis.py
```

Running `analysis.py` directly reproduces every figure and validates all fourteen verbatim transcript spans against the cached primary source inside the repository.

## Evaluation Findings & Decision Stance

Fourteen Track 1 passages entered blind adversarial screening, producing six convictions, two borderline human-review escalations, and six genuine acquittals across both parties and industry witnesses.  Table 1 reports every primary individual speaker with substantive adjudicated turns or empirical audits, sorted by composite score, alongside exposure-adjusted fallacy bounds.

| Individual Speaker | Words | Conv / Bord / Acq | Rate / 1k Words (90% UB) | Track 1 Logic | Track 2A Empirical | Track 2B Consistency | Track 3 Comm | Composite Score |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Dr. Lisa Su | 2,628 | 0 / 0 / 1 | 0.000 (0.458) | 100.0 | 100.0 | n/a | 76.7 | 92.2 |
| Michael Intrator | 1,982 | 0 / 0 / 1 | 0.000 (0.558) | 100.0 | 100.0 | n/a | 75.5 | 91.8 |
| Sen. Brian Schatz | 665 | 0 / 0 / 1 | 0.000 (0.999) | 100.0 | n/a | n/a | 80.0 | 90.0 |
| Sen. Todd Young | 606 | 0 / 0 / 1 | 0.000 (1.036) | 100.0 | n/a | n/a | 80.0 | 90.0 |
| Sen. Maria Cantwell | 1,394 | 0 / 0 / 1 | 0.000 (0.695) | 100.0 | n/a | n/a | 65.0 | 82.5 |
| Sen. Amy Klobuchar | 1,110 | 0 / 0 / 0 | 0.000 (0.788) | 100.0 | n/a | n/a | 53.5 | 76.8 |
| Sen. Ed Markey | 800 | 0 / 1 / 0 | 0.000 (0.924) | 92.5 | n/a | n/a | 60.0 | 76.2 |
| Sam Altman | 6,910 | 2 / 1 / 0 | 0.289 (0.645) | 93.9 | 100.0 | 50.0 | 55.7 | 74.9 |
| Sen. Ted Cruz | 1,826 | 3 / 0 / 0 | 1.643 (2.327) | 70.4 | 16.7 | n/a | 75.0 | 54.0 |
| Sen. Cynthia Lummis | 414 | 1 / 0 / 0 | 2.415 (2.486) | 56.5 | n/a | n/a | 37.5 | 47.0 |
| Brad Smith | 4,340 | 0 / 0 / 1 | 0.000 (0.311) | 100.0 | 50.0 | 0.0 | 25.8 | 44.0 |

Table 2 displays the separate official-capacity rollup for represented companies and congressional institutions so corporate accountability remains visible without inflating per-speaker totals.

| Represented Company or Institution | Words | Conv / Bord / Acq | Rate / 1k Words | Track 1 Logic | Track 2A Empirical | Track 2B Consistency | Track 3 Comm | Composite Score |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Advanced Micro Devices (AMD) | 2,628 | 0 / 0 / 1 | 0.000 | 100.0 | 100.0 | n/a | 76.7 | 92.2 |
| CoreWeave | 1,982 | 0 / 0 / 1 | 0.000 | 100.0 | 100.0 | n/a | 75.5 | 91.8 |
| OpenAI | 6,910 | 2 / 1 / 0 | 0.289 | 93.9 | 100.0 | 50.0 | 55.7 | 74.9 |
| Microsoft Corporation | 4,340 | 0 / 0 / 1 | 0.000 | 100.0 | 50.0 | 0.0 | 25.8 | 44.0 |
| U.S. Senate Commerce Committee | 13,589 | 4 / 1 / 3 | 0.294 | 94.3 | 16.7 | n/a | 9.8 | 40.3 |

Notice an important methodological lesson illustrated by Brad Smith and Microsoft [1, 4].  Smith scored 100.0 on Track 1 logical validity (including a crisp C2PA acquittal at [4181s](https://youtu.be/pxGE41V04fs?t=4181)), yet dropped to 44.0 overall because his Track 2B cross-event audit hit 0.0 and his deterministic Track 3 communication score landed at 25.8 across 42 Q&A turns with 0/1 strictly verified empirical claims (`imprecise_missing_context` on the electricity split) [1, 4, 8].  Separating the tracks keeps rhetorical restraint distinct from factual precision and historical consistency.

### Track 1 Convictions & Countermodel Witnesses

1. **Sen. Ted Cruz: False Dilemma (`F3_FALSE_DILEMMA`, $p = 0.8698$, $b=0.747, d=0.108, u=0.146$, [t=82s](https://youtu.be/pxGE41V04fs?t=82)).**  Cruz stated: *“In this race, the United States is facing a folk in the road: do we go down the path that embraces our history of entrepreneurial freedom and technological innovation, or do we adopt the command and control policies of Europe?”* [1].  Countermodel witness: narrow U.S. testing, incident disclosure, and sectoral rules (e.g., NIST safety benchmarks and medical device clearance) coexist with commercial growth without European horizontal bans [1, 2].
2. **Sen. Ted Cruz: Causal Leap (`F4_CAUSAL_LEAP`, $p = 0.8795$, `exact_caption_anchor`, [t=188s](https://youtu.be/pxGE41V04fs?t=188)).**  Cruz claimed tech deregulation and shale explain *“virtually the entirety”* of a greater than 50% U.S. GDP lead over Europe since 1993 [1].  Countermodel witness: Brexit composition, USD exchange-rate appreciation, post-2004 EU enlargement, and World Bank PPP convergence falsify single-cause attribution [12].
3. **Sen. Ted Cruz: Strawman (`F1_STRAWMAN`, $p = 0.8602$, [t=3873s](https://youtu.be/pxGE41V04fs?t=3873)).**  He declared: *“And I will say standards is often code word for regulations.  And indeed the EU stifling standards concerning the internet is what killed tech in Europe.”* [1].  This MA-attributed framing collapsed voluntary NIST interoperability standards proposed by Cantwell and Young into European pre-approval prohibitions [1].
4. **Sen. Cynthia Lummis: False Dilemma (`F3_FALSE_DILEMMA`, $p = 0.8588$, `exact_caption_anchor`, [t=8162s](https://youtu.be/pxGE41V04fs?t=8162)).**  Lummis argued: *“The world has presented us with two paths.  On one hand, the EU has chosen to regulate first and asked questions later... On the other hand, China appears to be fast-tracking AI development, standing up large amounts of energy very quickly in an attempt to outcompete America.”* [1].  Notice her tiny spoken sample (`414` words) keeps the Gamma-Poisson 90% upper bound high (`2.486` per 1,000 words).
5. **Sam Altman: Question Dodging (`F2_RED_HERRING_DODGE`, $p = 0.8698$, `exact_caption_anchor`, [t=7147s](https://youtu.be/pxGE41V04fs?t=7147)).**  Asked directly by Senator Lisa Blunt Rochester what considerations influenced the timing of OpenAI’s Delaware Public Benefit Corporation switch following Attorney General review, Altman answered: *“We never planned to have the nonprofit convert into anything.  The nonprofit was always going to be the nonprofit.  And we also planned for A PBC from the very beginning.”* [1, 2].
6. **Sam Altman: False Dilemma (`F3_FALSE_DILEMMA`, $p = 0.8505$, `exact_caption_anchor`, [t=8247s](https://youtu.be/pxGE41V04fs?t=8247)).**  Prompted on state bills, Altman replied: *“I think it would be quite bad.  I think it is very difficult to imagine us figuring out how to comply with 50 different sets of regulation.”* [1].  Cooperative federal floors, narrow state consumer enforcement, and interstate harmonization are omitted from the 50-way clash binary [1, 11].

### Track 2B Cross-Event Consistency & Evolution Exclusion

Two pre-cutoff benchmarks from 2023 illustrate why our cross-event detector enforces the Legitimate Position Evolution Exclusion rather than flagging every reversal automatically [3, 4].  On May 16, 2023, Sam Altman told Senate Judiciary members he would *“form a new agency that licenses any effort above a certain scale of capabilities”* with *“specific tests that a model has to pass before it can be deployed”* ([t=5958s](https://youtu.be/TO0J2Yw7usM?t=5958)), adding later *“I have no equity in OpenAI”* ([t=6035s](https://youtu.be/TO0J2Yw7usM?t=6035)) [3].  When Cruz asked in May 2025 how harmful prior-approval rules would be, Altman called them *“disastrous”* ([t=3904s](https://youtu.be/pxGE41V04fs?t=3904)) [1].  Crucially, under questioning from Senator Brian Schatz moments later ([t=4092s](https://youtu.be/pxGE41V04fs?t=4092)), Altman explicitly acknowledged shifting his stance (*“as I’ve learned more about how the world works, I’m more afraid that it could go too far”*), so the system excludes that reversal as `acknowledged_position_evolution` [1].

By contrast, Altman’s categorical assertion to Blunt Rochester (*“We never planned to have the nonprofit convert into anything”*) draws `unacknowledged_contradiction_indicator` against OpenAI’s own December 27, 2024 post proposing to remove nonprofit board control and its May 5, 2025 reversal announcement retaining nonprofit oversight [1, 13].  Similarly, Brad Smith testified on September 12, 2023 ([t=1757s](https://youtu.be/fF89vgPgI_w?t=1757)) that frontier AI developers *“can’t make the model or the application available until you pass through that gate”* and compared licensing to FAA aircraft certification ([t=6813s](https://youtu.be/fF89vgPgI_w?t=6813)), while noting sensibly at [t=1813s](https://youtu.be/fF89vgPgI_w?t=1813) that no single monolithic agency fits every sector [4].  In May 2025 ([t=4030s](https://youtu.be/pxGE41V04fs?t=4030)), Smith endorsed Cruz’s warning against pre-approval rules without acknowledging his prior 2023 gatekeeping framework [1, 4].

### Borderline Escalations & Principle-of-Charity Acquittals

Two claims remained in `borderline_hitl` under the Conformal split (`conformal_set` length 2): Sam Altman’s conditional statement at [t=3948s](https://youtu.be/pxGE41V04fs?t=3948) (*“if we have rules about what data we can train on that are not competitive with the rest of the world, then things can fall apart”*, $p = 0.6471$) and Senator Ed Markey’s broad statement at [t=9704s](https://youtu.be/pxGE41V04fs?t=9704) (*“Artificial intelligence is already supercharging the bias and discrimination prevalent in our society”*, $p = 0.6442$) [1].  Six other contested excerpts cleared full acquittals: Dr. Lisa Su balancing export controls and allied adoption ([t=1508s](https://youtu.be/pxGE41V04fs?t=1508)), Michael Intrator’s bounded observation on regulatory friction ([t=4045s](https://youtu.be/pxGE41V04fs?t=4045)), Senator Maria Cantwell’s hedged 12% data-center power range ([t=638s](https://youtu.be/pxGE41V04fs?t=638)), Brad Smith’s direct C2PA answer ([t=4181s](https://youtu.be/pxGE41V04fs?t=4181)), Senator Brian Schatz distinguishing guardrails from EU bans ([t=4061s](https://youtu.be/pxGE41V04fs?t=4061)), and Senator Todd Young introducing the bipartisan AI Public Awareness and Education Campaign Act (`S. 1699`) ([t=6975s](https://youtu.be/pxGE41V04fs?t=6975)) [1, 2, 14].

## Implications

These findings separate three phenomena that political commentary frequently conflates: logical binary construction, selective macroeconomic framing, and quiet corporate policy reversals ahead of deregulatory windows.  Because OpenAI, Microsoft, AMD, CoreWeave, and individual Senators appear on non-double-counted ledgers, readers can inspect where corporate lobbying shifted while still seeing where witnesses and lawmakers argued carefully and substantiated hardware or adoption facts [1, 5, 6, 7].

Equally important, keeping an active Charity Skeptic alongside Split Conformal bounds keeps genuine policy disagreements and acknowledged learning out of the fallacy count [1, 3].  Without those acquittals and evolution exclusions, any adversarial scoring pipeline quickly degrades into partisan keyword matching.

## Next Analytical Directions

1.  **Caption VTT alignment for all mirror broadcasts.**  Aligning verbatim Tech Policy Press transcripts against PBS NewsHour (`Fikh6Bi9wyA`) and CNBC (`jOqTg1W_F5Q`) timestamps would convert remaining piecewise-interpolated segments into sub-second exact caption anchors [2].
2.  **Cross-hearing tracking across 2025 to 2026 floor debates.**  Adding subsequent Senate Commerce markup transcripts and written questions for the record before `2026-11-30` will tighten Gamma-Poisson exposure intervals for shorter Senate interventions like Senator Lummis and Senator Young [1, 14].
3.  **Calibration audit on committee written testimony.**  Comparing extemporaneous Q&A fallacies against pre-submitted written statements can test whether logical discipline diverges systematically when witnesses leave prepared scripts [1, 3, 4].

## References

[1] CBS News / U.S. Senate Committee on Commerce, Science, and Transportation (2025-05-08).  Winning the AI Race: Strengthening U.S. Capabilities in Computing and Innovation (`pxGE41V04fs`).  https://youtu.be/pxGE41V04fs
[2] Tech Policy Press (2025-05-09).  Transcript: Sam Altman Testifies at US Senate Hearing on AI Competitiveness.  https://www.techpolicy.press/transcript-sam-altman-testifies-at-us-senate-hearing-on-ai-competitiveness/
[3] CBS News / Tech Policy Press (2023-05-16).  Senate Judiciary Subcommittee Hearing on Oversight of AI (`TO0J2Yw7usM`).  https://www.techpolicy.press/transcript-senate-judiciary-subcommittee-hearing-on-oversight-of-ai/
[4] CNBC Television / Tech Policy Press (2023-09-12).  US Senate Judiciary Hearing on Oversight of A.I. (`fF89vgPgI_w`).  https://www.techpolicy.press/transcript-us-senate-judiciary-hearing-on-oversight-of-a-i/
[5] OpenAI (2025-03-31).  March Funding Updates (500 Million Weekly Active Users).  https://openai.com/index/march-funding-updates/
[6] TOP500.org (2024-11-18).  64th TOP500 Supercomputer List: #1 El Capitan (LLNL) and #2 Frontier (ORNL).  https://www.top500.org/lists/top500/2024/11/
[7] CoreWeave, Inc. / U.S. SEC EDGAR (2025-03-28).  Form S-1 Registration Statement and Nasdaq IPO Listing Disclosures.  https://www.sec.gov/edgar/searchedgar/companysearch
[8] U.S. Energy Information Administration (2025-02-26).  What is U.S. electricity generation by energy source? (2024 Utility-Scale Generation).  https://www.eia.gov/tools/faqs/faq.php?id=427&t=3
[9] Lawrence Berkeley National Laboratory (2024-12-20).  2024 United States Data Center Energy Usage Report.  https://eta.lbl.gov/publications/2024-lbnl-data-center-energy-usage
[10] U.S. Congress (1998-10-21).  Internet Tax Freedom Act, Title XI of Public Law 105-277.  https://www.congress.gov/105/plaws/publ277/PLAW-105publ277.pdf
[11] California State Legislature (2024-09-29).  SB 1047 Safe and Secure Innovation for Frontier Artificial Intelligence Models Act: Floor Votes and Governor Veto.  https://leginfo.legislature.ca.gov/faces/billVotesClient.xhtml?bill_id=202320240SB1047
[12] World Bank Group (2025-04-30).  World Development Indicators: Nominal GDP Current US Dollars (`NY.GDP.MKTP.CD`) and PPP Current International Dollars (`NY.GDP.MKTP.PP.CD`).  https://data.worldbank.org/indicator/NY.GDP.MKTP.CD
[13] OpenAI (2025-05-05).  Why Our Structure Must Evolve to Advance Our Mission (2024-12-27) and Evolving Our Structure (2025-05-05).  https://openai.com/index/why-our-structure-must-evolve-to-advance-our-mission/
[14] U.S. Senate (2025-05-08).  S. 1699 Artificial Intelligence Public Awareness and Education Campaign Act.  https://www.congress.gov/bill/119th-congress/senate-bill/1699
