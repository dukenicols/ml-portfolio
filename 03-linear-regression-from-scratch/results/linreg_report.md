# Linear regression from scratch vs. sklearn — diabetes dataset

| model | fit (s) | train MSE | test MSE | train R² | test R² |
|---|---|---|---|---|---|
| scratch (normal equation) | 0.0003 | 2734.75 | 3424.26 | 0.5539 | 0.3322 |
| scratch (gradient descent) | 0.0545 | 2734.75 | 3424.26 | 0.5539 | 0.3322 |
| sklearn LinearRegression | 0.0012 | 2734.75 | 3424.26 | 0.5539 | 0.3322 |

Normal equation vs. sklearn: max |coefficient diff| = 1.96e-12, intercept diff = 2.84e-14.
Gradient descent vs. normal equation (same data, 5000 iterations, lr=0.1): max |coefficient diff| = 0.0024.

## Coefficients (standardized features)

| feature | normal equation | gradient descent | sklearn |
|---|---|---|---|
| age | -1.721 | -1.721 | -1.721 |
| sex | -11.586 | -11.586 | -11.586 |
| bmi | 27.511 | 27.511 | 27.511 |
| bp | 14.371 | 14.371 | 14.371 |
| s1 | -31.221 | -31.219 | -31.221 |
| s2 | 15.265 | 15.263 | 15.265 |
| s3 | 1.168 | 1.167 | 1.168 |
| s4 | 8.184 | 8.184 | 8.184 |
| s5 | 35.838 | 35.837 | 35.838 |
| s6 | 2.123 | 2.123 | 2.123 |
| **intercept** | 151.606 | 151.606 | 151.606 |
