# A/B Test Analysis: did moving the gate hurt retention?

[![ci](https://github.com/VasilenData/ab-test-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/VasilenData/ab-test-analysis/actions/workflows/ci.yml)

**An A/B testing toolkit and Cookie Cats analysis for checking whether moving a progression gate changed player retention.**

[Decision report](reports/decision-cookie-cats/report.json) · [Lift plot](reports/lift.png) · [Full evidence](docs/DETAILS.md)

## Result

- **Moving the gate lowered day-7 retention by 0.82 percentage points:** 19.02% to 18.20%, 95% CI -1.33 to -0.31, p = 0.0016, surviving Holm correction. Recommendation: keep the gate at level 30.
- **Naive peeking raised false positives in simulation.** It reached 18.8%; O'Brien-Fleming had 5.6% false positives and 51.6% power.
- **CUPED reduced simulated variance.** At covariate correlation 0.9, variance was 0.19 of unadjusted, with 94.0% 95% CI coverage.

![Lift with 95% confidence intervals](reports/lift.png)

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python -m src.analyze
python -m src.simulate
```

## Decisions

1. **Use Lan-DeMets alpha spending rather than a fixed look schedule.** Look timing can vary without breaking the error rate, but information fractions must be planned in advance; data-dependent schedules are not covered.
2. **Use O'Brien-Fleming as the default boundary.** It spends little alpha early and ends near the fixed-sample cutoff. The trade-off in simulation was about 2.5 percentage points of power versus one final look.
3. **Write the boundary solver instead of adding a library.** Regression checks against the textbook Pocock constant and a null-path simulation help test it, but do not establish validity for every outcome distribution or monitoring schedule.

## Limits

- This is one public dataset, one game and one test. The game studio assigned players; I did not run the experiment.
- Cookie Cats has no pre-experiment metric, so CUPED is validated on simulated data only. The rounds-played segment is post-treatment and descriptive, not causal.
- The sequential replay is illustrative: the data has no timestamps, so players were replayed in random order. Monte Carlo error rates are estimates, not guarantees; the normal-mixture mSPRT is an approximation, not an exact anytime-valid guarantee.
- Simulations use idealized normal and binomial data. Heavy tails and novelty effects may behave less cleanly. The mSPRT prior width was not tuned.
- Retention is binary; revenue and lifetime value are not in the data. The SRM result is a yellow flag, not proof of a broken split.

More: [full evidence](docs/DETAILS.md) · [Cookie Cats decision report](reports/decision-cookie-cats/report.json) · [CUPED simulation](reports/cuped.json) · [SciPy Welch inference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)

**Stack:** Python, NumPy, pandas, SciPy, matplotlib, pytest, ruff, GitHub Actions.
