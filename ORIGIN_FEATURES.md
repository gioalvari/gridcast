# Forecast-origin features

The published LightGBM features delay every load value by at least 168 hours, so a
forecast for tomorrow ignores what happened today. This study adds the load known at
the forecast origin: the same hour of the last observed day, the mean of the last day
and week, the change from the previous week, and the horizon hour.

```bash
make origin-study   # about 12 minutes on a laptop
```

## Design

- 52 weekly folds from 5 August 2016 to 4 August 2017, immediately before the
  historical holdout. The holdout is removed before features are built.
- Five years of training history, with training origins every 48 hours. Each training
  horizon ends before the evaluated week starts.
- Same LightGBM parameters for every variant.
- Recent temperature is not used, because ERA5 is published with a delay of days.
- Two planned comparisons, four-week circular block bootstrap, Bonferroni adjustment.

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
The daily naive forecast is still much better on day one, so LightGBM does not yet
exploit recent load fully. Predicting the difference from the last observed day is a
candidate for a separate study.

## Limitations

- The last 12 folds were already used in earlier validation work and in a pilot of
  this idea, so the year is not entirely fresh evidence.
- All origins start at the same hour of day. Other hours are untested.
- The published benchmark and the serving model are unchanged.
