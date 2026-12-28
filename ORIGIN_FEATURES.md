# Forecast-origin features

The published LightGBM features delay every load value by at least 168 hours, so a
forecast for tomorrow ignores what happened today. This study adds the load known at
the forecast origin: the same hour of the last observed day, the mean of the last day
and week, the change from the previous week, and the horizon hour.

```bash
make origin-study   # about 20 minutes on a laptop
```

## Design

- 52 weekly folds from 5 August 2016 to 4 August 2017, immediately before the
  historical holdout. The holdout is removed before features are built.
- Five years of training history, with training origins every 48 hours. Each training
  horizon ends before the evaluated week starts.
- Same LightGBM parameters for every variant.
- Recent temperature is not used, because ERA5 is published with a delay of days.
- Two planned comparisons per experiment, four-week circular block bootstrap, Bonferroni adjustment.

## Results

| Model | MAE (MW) | Day 1 MAE (MW) |
|---|---:|---:|
| Daily seasonal naive | 3,303 | **1,730** |
| LightGBM, load only | 2,989 | 2,856 |
| LightGBM, load only + origin | 2,849 | 2,450 |
| LightGBM, exogenous | 2,938 | 2,813 |
| LightGBM, exogenous + origin | **2,843** | 2,401 |

| Comparison | Improvement | Adjusted interval (MW) | Weekly wins | Conclusion |
|---|---:|---:|---:|---|
| Load only | 139 MW (4.7%) | [7, 284] | 32 / 52 | Supported in this sequence |
| Exogenous | 95 MW (3.2%) | [-3, 203] | 30 / 52 | Uncertain |

## Interpretation

Origin features help mostly on the first day (about 14%) and fade after day four.
The daily naive forecast is still better on day one, but every fold starts on a
Friday, which resembles the Thursday it copies. Over the same year the daily naive
error is 1,730 MW on Fridays, 2,181 MW on average, and 3,107 MW on Mondays.

## Follow-up: predicting the difference from the last observed day

The second experiment keeps the origin features and trains LightGBM on the difference
from the same hour of the last observed day. It was planned after the results above,
so its two comparisons form a separate family.

| Model | MAE (MW) | Day 1 | Day 6 | Day 7 |
|---|---:|---:|---:|---:|
| Load only + origin | 2,849 | 2,450 | 2,870 | 2,965 |
| Load only + origin, difference | 2,860 | 2,184 | 3,009 | 3,079 |
| Exogenous + origin | 2,843 | 2,401 | 2,897 | 2,967 |
| Exogenous + origin, difference | 2,865 | 2,126 | 3,058 | 3,141 |

| Comparison | Improvement | Adjusted interval (MW) | Weekly wins | Conclusion |
|---|---:|---:|---:|---|
| Load only | -10 MW (-0.4%) | [-124, 100] | 31 / 52 | No improvement shown |
| Exogenous | -22 MW (-0.8%) | [-168, 122] | 28 / 52 | No improvement shown |

The difference target lowers the day-one error by about 11% but raises it on the last
days, so the weekly error does not improve. It is not adopted. Using it only for the
first day is a hypothesis suggested by this table, and needs different data to test.

## Confirmation on earlier years with rotating start days

The third experiment tests the same comparisons on 8 August 2014 to 3 August 2016,
before the first study year. Origins are 192 hours apart, giving 91 folds, 13 for each
start weekday. The design and the three comparisons were committed before running it.

```bash
make origin-confirmation   # about 30 minutes on a laptop
```

| Model | MAE (MW) | Day 1 MAE (MW) |
|---|---:|---:|
| Daily seasonal naive | 3,300 | 2,058 |
| LightGBM, load only | 2,486 | 2,288 |
| LightGBM, load only + origin | 2,387 | 1,935 |
| LightGBM, load only + origin, difference on day 1 | 2,373 | 1,838 |
| LightGBM, exogenous | 2,456 | 2,296 |
| LightGBM, exogenous + origin | 2,372 | 1,980 |

| Comparison | Improvement | Adjusted interval (MW) | Fold wins | Conclusion |
|---|---:|---:|---:|---|
| Origin features, load only | 99 MW (4.0%) | [10, 193] | 58 / 91 | Supported again |
| Origin features, exogenous | 84 MW (3.4%) | [-0.1, 168] | 62 / 91 | Uncertain, by a small margin |
| Difference on day 1 only | 14 MW (0.6%) | [-2, 30] | 50 / 91 | Uncertain; not adopted |

Averaged over start days, the load-only origin model beats the daily naive forecast on
day one. The naive forecast is still better when day one is a Tuesday, Wednesday,
Thursday, or Friday, and much worse on Mondays. These weekday splits have 13 folds
each and are descriptive.

## Use in the serving model

The serving bundle (format 3) uses the load-only origin features. It differs from the
studies in two ways: it trains on the whole history, as the previous bundle did, and
its training origins rotate through every hour of the week, because clients can ask
for a forecast at any hour.

| Period | Previous bundle MAE (MW) | New bundle MAE (MW) | Improvement | 95% interval (MW) |
|---|---:|---:|---:|---:|
| August 2016 to August 2017 | 2,808 | 2,669 | 139 MW (4.9%) | [-23, 344] |
| August 2014 to August 2016 | 2,495 | 2,296 | 199 MW (8.0%) | [112, 290] |

Models are refit about every four weeks and compared on the same hours. A first version
kept the five-year training limit of the studies and was 4.4% worse than the previous
bundle in 2016-2017. The limit was removed after seeing that year, so 2014-2016 is the
check of the final choice. These intervals are not adjusted for multiple comparisons.
In 2016-2017 the out-of-sample coverage of the nominal 80% interval was 77.3%, against
77.5% before, measured on slightly different hours.

## Limitations

- The last 12 folds were already used in earlier validation work and in a pilot of
  this idea, so the year is not entirely fresh evidence.
- Folds in the first two experiments start on a Friday. The confirmation rotates the
  weekday, but the start hour is always 01:00 in the naive local timestamps.
- The confirmation years precede the first study year, so they show stability on
  different data, not performance on recent load.
- The published benchmark is unchanged.
