# Housing Price Predictor — results

Rows: 20640 · Train: 16512 · Test: 4128 · Features: 16

## Metrics (test set)

| model | mae | rmse | r2 |
|---|---|---|---|
| baseline_mean | 90606.855 | 114485.635 | -0.000 |
| linear_regression | 50888.660 | 72668.538 | 0.597 |
| ridge | 50888.323 | 72666.322 | 0.597 |
| random_forest | 32187.515 | 50100.507 | 0.808 |

## Top 5 random-forest feature importances

| feature | importance |
|---|---|
| median_income | 0.481 |
| ocean_INLAND | 0.138 |
| population_per_household | 0.121 |
| longitude | 0.058 |
| latitude | 0.056 |
