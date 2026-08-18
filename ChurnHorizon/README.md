# ChurnHorizon

Survival analysis of Google Play Store app churn: Kaplan-Meier estimation
and Cox Proportional Hazards regression used together to answer both "what
fraction of apps are still alive at month X" and "which factors actually
predict churn, and by how much."

## Why this isn't just a classification problem

The obvious approach is to label every app "churned" or "not churned" and
run logistic regression. That throws away the *timing* information (an app
that churned in month 2 and one that churned in month 47 get treated
identically) and handles apps still active at the end of the observation
window badly, either drop them (losing over a third of the dataset here)
or wrongly label them "survived" as if they'll never churn. Survival
analysis is built specifically for this: it uses the partial information
in a censored observation ("this app was alive for at least 34 months")
without pretending it's complete information.

## Repo layout

```
data_generation.py          synthetic Play Store-style app dataset with simulated churn timing
scripts/survival_analysis.py   Kaplan-Meier estimation + Cox Proportional Hazards
data/                        generated CSV (not committed)
```

## Why the dataset is synthetic

Real Play Store data is available from Google's own listings and various
scraped datasets, but doesn't include a reliable "time to churn" or removal
date field usable for survival analysis out of the box, and scraped
datasets carry their own licensing questions. This dataset is generated
with a known, documented churn hazard function (rating, installs, price,
and update recency all affect hazard, in the direction real app-store
intuition would predict), so the Cox model's recovered coefficients can be
checked against the ground truth that generated them, the same way a
statistics course would validate the technique on a dataset where the
"right answer" is known.

## Key decisions

- **Right-censoring is handled explicitly, not worked around.** 37.5% of apps in this dataset are still active at the end of the 48-month observation window. Both Kaplan-Meier and Cox PH take a `duration` and an `event_observed` (0/1) column specifically so censored apps contribute their known survival time without being counted as a churn event they haven't actually had yet.
- **Installs is log-transformed before entering the Cox model.** Raw install counts span from 1,000 to 10,000,000, four orders of magnitude. Fitting on the raw scale would let a handful of mega-popular apps dominate the coefficient estimate; `log10(installs)` puts install count on a scale comparable to the other predictors.
- **A log-rank test backs the Kaplan-Meier category comparison**, not just eyeballing two survival curves. Two curves can look different on a chart and still not be statistically distinguishable at a given sample size; the log-rank test is the appropriate significance test for comparing survival curves specifically (a t-test would be the wrong tool here, since it doesn't account for censoring).
- **Hazard ratios are reported alongside raw coefficients.** `exp(coefficient)` in a Cox model is a hazard ratio: "apps with one more star of rating have 0.78x the churn hazard of otherwise-identical apps," a business-readable statement a raw coefficient of -0.25 isn't.

## Running it locally

```bash
pip install pandas numpy lifelines

python3 data_generation.py                # generates data/playstore_apps.csv
python3 scripts/survival_analysis.py      # Kaplan-Meier + Cox PH + log-rank test
```

## Stack

Python, pandas, NumPy, lifelines (Kaplan-Meier, Cox Proportional Hazards, log-rank test).
