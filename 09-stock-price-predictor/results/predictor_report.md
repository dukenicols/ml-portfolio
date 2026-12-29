# Stock Price Predictor — results

Rows: 2305 · After features: 2295 · Train: 1836 · Test: 459 · Features: 6

Test period: 2014-05-02 to 2016-02-26

## Metrics (test set, next-day AAPL close, USD)

| model | mae | rmse | r2 |
|---|---|---|---|
| naive_tomorrow_is_today | 1.2731 | 1.7221 | 0.9826 |
| linear_regression | 1.2661 | 1.7191 | 0.9826 |
| ridge | 1.2860 | 1.7454 | 0.9821 |
| random_forest | 17.4880 | 21.2585 | -1.6540 |

## Random-forest feature importances

| feature | importance |
|---|---|
| close | 0.7918 |
| rolling_mean_5 | 0.0903 |
| lag_1 | 0.0669 |
| rolling_mean_10 | 0.0406 |
| lag_2 | 0.0104 |
| rolling_std_5 | 0.0000 |
