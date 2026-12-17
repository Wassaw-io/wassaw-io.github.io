# Smug Alert! Against the Measured Prius Halo: What South Park Got Right About Green Signaling, and What Is Still Unsettled

## 1. The Episode and the Claim

In “Smug Alert!” (season 10, episode 2, first aired March 29, 2006), Kyle’s father Gerald buys a hybrid car and moves his family to San Francisco [1].  The rest of South Park then buys hybrids too.  A ranger explains that emissions are down, but that hybrid drivers give off “smug,” which gathers into a storm cloud.  South Park now has the second-highest levels in the country, after San Francisco.

Read as a claim about the world, the episode makes four separable statements:

- **A.**  People who buy a conspicuous hybrid are paying in part for being seen to own one.
- **B.**  That display is worth more where the neighbors share the owner’s values.
- **C.**  Display is the main reason people buy the car.
- **D.**  The display does more harm than the car does good, which is close to what the ranger says.

Several years after the episode, Sexton and Sexton estimated what buyers pay for the green signal of the Toyota Prius, using vehicle registration records from Colorado and Washington [2, 3].  This post takes its numbers from the dissertation version [3], checks how the willingness to pay table was built, and asks which of the four statements the estimates support.  They support (A) and (B), though as one measurement rather than two.  Whether display is the main reason (C) depends on the place and on what the halo is compared with.  The harm claim (D) was not measured.

## 2. Spotting the Iffiness and Structuring the Evaluation

The step to be careful with is the one from “some of the price is display” to “display is the point.”  That is a claim about size, and the episode does not give a size.  Statement D needs care for a different reason.  The ranger grants that emissions are down and says that hybrids still do more harm than good, so a test of D would have to measure a harm and a benefit and compare the two.  In fairness to the episode, it ends with Kyle saying that the problem is the people who drive the cars and not the cars themselves [1].

The status motive has a long history in economics, from Veblen’s conspicuous consumption [4] to laboratory evidence that people choose green products more often when status is on their mind and the choice is public [5].  However, the episode’s claim needs a field measurement that separates display from the car’s other virtues.

The Sexton design gets at that with a comparison.  At the time of the study, the Prius had a body shape used by no other car.  The Honda Civic Hybrid had green ratings that the authors call virtually identical to the Prius, but it shared its body with the other Civics, apart from a small badge [3].  If buyers care only about fuel economy and emissions, then the two should gain market share together as a community gets greener.  If buyers also care about being seen, then the Prius should gain more.

The table below gives the rules used to sort the evidence.  They were written after the tables in the source had been read, so they are a way of organizing the results and not a test that was fixed in advance.

| Statement | Supported if | Contradicted if |
| --- | --- | --- |
| A. Buyers pay for display | the 95% interval for willingness to pay is above $0 in both states | the interval is at or below $0 |
| B. Display is worth more among green neighbors | the Prius gains extra share as the community gets greener, in both states | it gains no extra share, or loses share |
| C. Display is the main reason | the halo is worth at least half of what it is compared with, in every case checked | the 95% interval is below half in every case checked |
| D. Display is a net harm | a measured net loss | a measured net gain |

## 3. Formulation and Model

Markets are zip codes.  The sample is the car models sold since 2002 by nine brands, 356 products in total, and it covers 27% of the cars registered in Colorado and 25% of those in Washington [3].  For product $j$ in zip code $i$, Sexton and Sexton estimate

$$
s_{ij} = \delta_j D_j + \xi_i V_i + \gamma \, \mathrm{GREEN}_j \times \mathrm{VOTE}_i + \beta \, \mathrm{PRIUS}_j \times \mathrm{VOTE}_i + \varepsilon_{ij}
$$

where $s_{ij}$ is market share, $D_j$ and $V_i$ are product and market fixed effects, $\mathrm{GREEN}_j$ is the car’s green rating, and $\mathrm{VOTE}_i$ is the Democratic share of registered voters (Colorado) or of the 2008 presidential vote (Washington), used as a proxy for how green a community is [3].  The term $\gamma$ accounts for the ordinary pull of a green car in a green place.  The coefficient $\beta$ is what is left over for the Prius alone, and the authors interpret it as display.

In plain terms, $\beta$ is how much more share the Prius gains than its green rating would predict as the neighbors get greener.  This has a consequence for the scoring.  Since display is identified by its growing with greener neighbors, statement B is built into how A is measured, and these data cannot score the two separately.

Market share is not a price.  To convert the share shift into dollars, the authors treat the halo as a parallel shift in a locally linear demand curve and borrow price elasticities $\epsilon$ for comparable cars.  These are about 1.6 for the Toyota Corolla, 2.0 for the Honda Accord, and 4.8 for the Accord in Berry, Levinsohn, and Pakes [3, 6].  They consider 1.6 to 2.0 the more realistic range for the Prius and use 4.8 to get a lower bound.  With $\Delta s/s$ the percent change in Prius share attributable to the halo,

$$
\mathrm{WTP} = \frac{\Delta s / s}{\epsilon} \, \bar{P}.
$$

The published table does not state $\bar{P}$.  Solving the formula for it across all six table cells gives the same value each time, to within about ten dollars, so this is very likely the calculation behind the table.

Regarding (C), “main reason” has to be compared with something, and there are at least two fair choices.  One is the whole price of a 2008 Prius, 21,500 dollars.  The other is the extra cost over the closest conventional Toyota, the Corolla LE at 15,615 dollars [3], for a gap of 5,885 dollars.  The first asks whether display is most of the reason to buy the car at all.  The second asks whether it is most of the reason to buy a Prius instead of a Corolla.

## 4. Empirical Simulation and Code

The script `simulation.py` contains inputs transcribed from the source tables and estimates nothing new.  It reproduces the willingness to pay table from the formula above and checks the two coefficients against zero.  It then expresses the halo as a share of each comparison, for the two state averages and for the two greenest Colorado cities in the source.

```python
PRIUS_PRICE_2008, COROLLA_LE_2008 = 21_500, 15_615
TABLE_2_5 = {"Colorado": {1.6: (4208.53, 2023.33, 6393.73), ...}, ...}  # point, lower, upper

prices = {k: wtp * e / SHARE_SHIFT[state] for ...}  # mean 20,461.96, spread 10.22
share_of_price = wtp / PRIUS_PRICE_2008
share_of_gap = wtp / (PRIUS_PRICE_2008 - COROLLA_LE_2008)
```

Results:

1.  One implied base price, 20,461.96 dollars, reproduces all six willingness to pay cells to within 0.03%.
2.  The Prius coefficient is positive in both states.  It is 3.7 standard errors from zero in Colorado and 2.4 in Washington.  The source marks both as significant at the 1% level, although its own standard error for Washington gives a p-value of about 0.02.
3.  At the point estimates, the halo is worth between 430 dollars (Washington, elasticity 4.8) and 4,209 dollars (Colorado, elasticity 1.6).  The lowest lower bound is 76 dollars.
4.  The table below gives the halo as a share of each comparison, with the upper end of the 95% interval in parentheses.

| Compared with | Place | Elasticity 1.6 | Elasticity 2.0 | Elasticity 4.8 |
| --- | --- | --- | --- | --- |
| Whole price, $21,500 | Washington average | 6% (11%) | 5% (9%) | 2% (4%) |
| Whole price, $21,500 | Colorado average | 20% (30%) | 16% (24%) | 7% (10%) |
| Whole price, $21,500 | Boulder | 35% (54%) | 28% (43%) | 12% (18%) |
| Whole price, $21,500 | Denver | 43% (66%) | 35% (53%) | 14% (22%) |
| Gap to a Corolla LE, $5,885 | Washington average | 22% (40%) | 18% (32%) | 7% (13%) |
| Gap to a Corolla LE, $5,885 | Colorado average | 72% (109%) | 57% (87%) | 24% (36%) |

The city rows scale the Colorado interval by the source’s percentage for each city (Denver is 121% above the state mean and Boulder is 81% above it).  They are the model’s prediction for a community that green, and not separate measurements.

![Dollar value of the Prius halo by state and elasticity, then the halo as a share of the whole price and of the price gap to a Corolla LE](figures/smug_alert_halo.png)

## 5. Evaluation Findings and Decision Stance

**A and B.  Supported, as one measurement.**  Willingness to pay is above zero in both states at all three elasticities, and the Prius gains extra share as the community gets greener.  The look-alike comparison points the same way.  Putting the Civic Hybrid in the place of the Prius gives a negative coefficient in both states, and the authors read this as buyers in greener places choosing the Prius instead [3].  The evidence from Washington is weaker than the evidence from Colorado.

**C.  Unsettled.**  Against the whole price, the halo is a minority for the average buyer in both states, with upper bounds of 30% or less.  In Denver the best estimate at elasticity 1.6 is 43%, and the interval runs from 21% to 66%, so a majority is not ruled out there.  Against the extra cost over a Corolla LE, the two states differ.  The halo comes to 72% of the gap in Colorado and 22% in Washington.  Thus “display is the main reason” is overstated as a description of the average buyer’s whole purchase.  It may be right as a description of why a typical Colorado buyer paid extra for this car.

**D.  Not tested.**  The source does not measure social annoyance, and it does not measure welfare either.  It argues that conspicuous conservation “may improve social welfare,” since the competition for status is over something that benefits other people.  It then adds that the welfare implications “depend upon substitution effects,” because a homeowner might overspend on solar panels that the neighbors can see and underspend on insulation that they cannot [3].  As a result, the sign is open.

Loopholes considered:

- **Greenness proxy.**  Democratic vote share is a political measure, not an environmental one.  If what the Prius signals is partisan identity rather than environmental concern, then A is still a finding about display, but its content changes.  The source reports that the Colorado result also appears with Green Party registration, in a simpler version of the model [3].
- **Elasticity borrowed, not estimated.**  The authors found no published elasticity for the Prius [3].  The three borrowed values span a factor of three, and the answer to C moves with them.
- **Value is not price.**  What the halo is worth to a buyer is not the same as what the buyer paid for it.  The source puts Toyota’s markup from the halo at 710 to 1,925 dollars [3], or 3% to 9% of the price.
- **Timing.**  The records cover models sold from 2002 to about 2010, so the estimates describe the years around the episode.  Nothing here says that the episode changed anyone’s purchase.
- **Two states.**  Colorado is the right state for the town of South Park, but the study does not include California.  The San Francisco part of the joke is an extrapolation.

## 6. Implications and What to Watch For

For reading satire, it helps to split a joke into separate claims and ask which of them depend on a size.  In this case the evidence supports the episode on whether green signaling exists and on where it is strongest.  It does not settle how much of the purchase the signaling explains, and it does not say whether the signaling is harmful on balance.

For product design, the result suggests that looking different can be a feature in itself when buyers want their choice to be noticed.  On these estimates, the distinctive body of the Prius was worth hundreds to thousands of dollars per car to the average buyer [3].

For policy, the authors suggest a second look at subsidies for conspicuous green products such as green cars and solar panels.  Their examples of conservation that status is less likely to pay for are home insulation, efficient heating and cooling systems, and window sealing [3].

In a later episode that mocks a virtuous purchase, a useful first question is whether other people can see the purchase.  If they cannot, then a display premium of this kind is less likely.

## 7. Next Analytical Directions

1.  Estimate the episode’s own effect on Prius demand with an event study on monthly registrations or Google search volume around March 29, 2006, against a synthetic control built from other hybrids.
2.  Repeat the Prius versus Civic Hybrid comparison for battery electric cars, where distinctive models and conventional-looking ones are now sold side by side, to see whether the halo is still there once green cars are common.
3.  Replace the Democratic share proxy with a direct environmental measure, such as local ballot results on environmental spending, to separate environmental display from partisan display.

## References

1. “Smug Alert!” South Park, season 10, episode 2.  Written and directed by Trey Parker.  Comedy Central, first aired March 29, 2006.
2. Sexton, S. E., and Sexton, A. L. (2014).  Conspicuous conservation: The Prius halo and willingness to pay for environmental bona fides.  Journal of Environmental Economics and Management, 67(3), 303–317.  https://doi.org/10.1016/j.jeem.2013.11.004
3. Sexton, S. E. (2012).  Essays in Behavioral Economics and Environmental Policy, chapter 2.  PhD dissertation, University of California, Berkeley.  https://escholarship.org/uc/item/04x0f3cc
4. Veblen, T. (1899).  The Theory of the Leisure Class.  New York: Macmillan.
5. Griskevicius, V., Tybur, J. M., and Van den Bergh, B. (2010).  Going green to be seen: Status, reputation, and conspicuous conservation.  Journal of Personality and Social Psychology, 98(3), 392–404.  https://doi.org/10.1037/a0017346
6. Berry, S., Levinsohn, J., and Pakes, A. (1995).  Automobile prices in market equilibrium.  Econometrica, 63(4), 841–890.  https://doi.org/10.2307/2171802
