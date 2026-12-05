# Forecast comparison: GLD and gold futures (GC=F), h = 1 and h = 5

Produced by `python forecast_comparison.py` (about 10 minutes on 4 cores). Mean race only.

## Design

- **Split:** last 20% of observations evaluated (GLD: 838 forecasts, 20 July 2023 to 30 November 2026;
  GC=F: 837, from 21 July 2023). The first 80% is the estimation window. OLS regressors, ARMA order and
  GARCH variant are chosen by AIC on the estimation window only; the OLS candidates are compared on a
  common sample (rows where every candidate regressor exists).
- **Forecasts:** rolling window of fixed length (the estimation size), every model re-estimated at every
  origin. $h = 5$ forecasts the single-day return $y_{t+5}$.
- **Models:** Naive $\hat y_{t+h|t} = 0$ (benchmark), HistMean (window mean), OLS (direct $h$-step
  regression), ARIMA (AIC order) and ARIMA_alt (best order with $p + q \ge 1$).
  Selected: GLD OLS = market (own lag, DXY, VIX, Brent; no yield), ARIMA(0,0,0) (identical to HistMean),
  ARIMA_alt (0,0,1); GC=F OLS = market, ARIMA(0,0,1) (so ARIMA and ARIMA_alt coincide).
- **Losses:** $\text{RMSE} = \sqrt{\tfrac1T \sum_t e_t^2}$ and $\text{MAE} = \tfrac1T \sum_t |e_t|$,
  with $e_t = y_{t+h} - \hat y_{t+h|t}$, returns in % (100 × log return). Ratio = model / Naive;
  above 1 means the model loses to Naive.
- **Diebold-Mariano:** $d_t = L(e^{m}_t) - L(e^{\text{Naive}}_t)$,
  $\text{DM} = \bar d / \sqrt{\widehat{\text{LRV}}/T}$ with a Newey-West long-run variance
  ($L = \max(h-1, \lfloor 4(T/100)^{2/9} \rfloor) = 6$ lags) and the Harvey-Leybourne-Newbold correction,
  two-sided $p$ from $t_{T-1}$. Negative DM favours the model.
- **Direction:** hit rate $\tfrac1n\sum_t \mathbf 1[\operatorname{sign}\hat y_{t+h|t} = \operatorname{sign} y_{t+h}]$
  on days with $y_{t+h} \ne 0$, a binomial test against 50%, and the Pesaran-Timmermann (1992) test
  (one-sided). PT is undefined when a forecast never changes sign. Naive (0) has no sign; "AlwaysUp" is
  the matching direction benchmark. PT assumes independent forecasts, which is only approximate at $h = 5$.
- **Mincer-Zarnowitz:** $y_{t+h} = a + b\,\hat y_{t+h|t} + u$ with Newey-West errors, Wald test of $a = 0, b = 1$
  (`mincer_zarnowitz.csv`).

## Results: GLD

| h | Model | RMSE | RMSE ratio | DM (SE) | p | MAE | MAE ratio | DM (AE) | p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive | 1.3649 | 1.0000 | – | – | 0.9664 | 1.0000 | – | – |
| 1 | HistMean | 1.3645 | 0.9997 | -0.56 | 0.575 | 0.9648 | 0.9983 | -2.35 | 0.019 |
| 1 | OLS | 1.3653 | 1.0002 | 0.20 | 0.845 | 0.9648 | 0.9983 | -1.29 | 0.199 |
| 1 | ARIMA | 1.3645 | 0.9997 | -0.56 | 0.575 | 0.9648 | 0.9983 | -2.35 | 0.019 |
| 1 | ARIMA_alt | 1.3650 | 1.0001 | 0.08 | 0.934 | 0.9650 | 0.9985 | -1.82 | 0.069 |
| 5 | Naive | 1.3678 | 1.0000 | – | – | 0.9689 | 1.0000 | – | – |
| 5 | HistMean | 1.3674 | 0.9997 | -0.57 | 0.566 | 0.9672 | 0.9983 | -2.41 | 0.016 |
| 5 | OLS | 1.3694 | 1.0011 | 1.13 | 0.260 | 0.9693 | 1.0005 | 0.33 | 0.739 |
| 5 | ARIMA | 1.3674 | 0.9997 | -0.57 | 0.567 | 0.9672 | 0.9983 | -2.41 | 0.016 |
| 5 | ARIMA_alt | 1.3674 | 0.9997 | -0.57 | 0.566 | 0.9672 | 0.9983 | -2.41 | 0.016 |

## Results: GC=F (with the corrected, target-specific timing)

| h | Model | RMSE | RMSE ratio | DM (SE) | p | MAE | MAE ratio | DM (AE) | p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive | 1.3728 | 1.0000 | – | – | 0.9648 | 1.0000 | – | – |
| 1 | HistMean | 1.3722 | 0.9996 | -0.66 | 0.509 | 0.9632 | 0.9983 | -2.23 | 0.026 |
| 1 | OLS | 1.3734 | 1.0005 | 0.33 | 0.742 | 0.9648 | 1.0000 | -0.02 | 0.981 |
| 1 | ARIMA | 1.3720 | 0.9994 | -0.38 | 0.704 | 0.9633 | 0.9985 | -0.84 | 0.403 |
| 1 | ARIMA_alt | 1.3720 | 0.9994 | -0.38 | 0.704 | 0.9633 | 0.9985 | -0.84 | 0.403 |
| 5 | Naive | 1.3760 | 1.0000 | – | – | 0.9684 | 1.0000 | – | – |
| 5 | HistMean | 1.3754 | 0.9996 | -0.67 | 0.501 | 0.9668 | 0.9983 | -2.25 | 0.025 |
| 5 | OLS | 1.3765 | 1.0004 | 0.32 | 0.749 | 0.9698 | 1.0014 | 0.83 | 0.409 |
| 5 | ARIMA | 1.3754 | 0.9996 | -0.67 | 0.502 | 0.9668 | 0.9983 | -2.24 | 0.025 |
| 5 | ARIMA_alt | 1.3754 | 0.9996 | -0.67 | 0.502 | 0.9668 | 0.9983 | -2.24 | 0.025 |

## Directional accuracy: GLD

| h | Model | Hit rate | Forecast up | Binomial p (vs 50%) | PT stat | PT p |
|---|---|---|---|---|---|---|
| 1 | AlwaysUp | 0.551 | 1.00 | 0.004 | – | – |
| 1 | HistMean | 0.551 | 1.00 | 0.004 | – | – |
| 1 | OLS | 0.534 | 0.80 | 0.053 | 0.27 | 0.395 |
| 1 | ARIMA | 0.551 | 1.00 | 0.004 | – | – |
| 1 | ARIMA_alt | 0.551 | 0.98 | 0.004 | 0.41 | 0.340 |
| 5 | AlwaysUp | 0.552 | 1.00 | 0.003 | – | – |
| 5 | HistMean | 0.552 | 1.00 | 0.003 | – | – |
| 5 | OLS | 0.514 | 0.76 | 0.446 | -0.91 | 0.818 |
| 5 | ARIMA | 0.552 | 1.00 | 0.003 | – | – |
| 5 | ARIMA_alt | 0.552 | 1.00 | 0.003 | – | – |

## Directional accuracy: GC=F

| h | Model | Hit rate | Forecast up | Binomial p (vs 50%) | PT stat | PT p |
|---|---|---|---|---|---|---|
| 1 | AlwaysUp | 0.549 | 1.00 | 0.006 | – | – |
| 1 | HistMean | 0.549 | 1.00 | 0.006 | – | – |
| 1 | OLS | 0.510 | 0.68 | 0.580 | -0.43 | 0.667 |
| 1 | ARIMA | 0.533 | 0.70 | 0.062 | 0.84 | 0.202 |
| 1 | ARIMA_alt | 0.533 | 0.70 | 0.062 | 0.84 | 0.202 |
| 5 | AlwaysUp | 0.549 | 1.00 | 0.005 | – | – |
| 5 | HistMean | 0.549 | 1.00 | 0.005 | – | – |
| 5 | OLS | 0.509 | 0.69 | 0.627 | -0.62 | 0.731 |
| 5 | ARIMA | 0.549 | 1.00 | 0.005 | – | – |
| 5 | ARIMA_alt | 0.549 | 1.00 | 0.005 | – | – |

## Sensitivity: GLD with a strict 16:00 origin

Brent known; DXY and VIX lagged one day (VIX closes at 16:15); FRED yields lagged two days.
AIC again picks the market specification. Only the OLS rows change.

| h | Model | RMSE | RMSE ratio | DM (SE) | p | MAE | MAE ratio | DM (AE) | p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive | 1.3649 | 1.0000 | – | – | 0.9664 | 1.0000 | – | – |
| 1 | HistMean | 1.3645 | 0.9997 | -0.56 | 0.575 | 0.9648 | 0.9983 | -2.35 | 0.019 |
| 1 | OLS | 1.3657 | 1.0006 | 0.56 | 0.578 | 0.9651 | 0.9986 | -1.38 | 0.169 |
| 1 | ARIMA | 1.3645 | 0.9997 | -0.56 | 0.575 | 0.9648 | 0.9983 | -2.35 | 0.019 |
| 1 | ARIMA_alt | 1.3650 | 1.0001 | 0.08 | 0.934 | 0.9650 | 0.9985 | -1.82 | 0.069 |
| 5 | Naive | 1.3678 | 1.0000 | – | – | 0.9689 | 1.0000 | – | – |
| 5 | HistMean | 1.3674 | 0.9997 | -0.57 | 0.566 | 0.9672 | 0.9983 | -2.41 | 0.016 |
| 5 | OLS | 1.3691 | 1.0009 | 0.84 | 0.399 | 0.9691 | 1.0002 | 0.16 | 0.875 |
| 5 | ARIMA | 1.3674 | 0.9997 | -0.57 | 0.567 | 0.9672 | 0.9983 | -2.41 | 0.016 |
| 5 | ARIMA_alt | 1.3674 | 0.9997 | -0.57 | 0.566 | 0.9672 | 0.9983 | -2.41 | 0.016 |

## Look-ahead check: GC=F with the GLD timing

Day-$t$ DXY, VIX and Brent are treated as known, although they are measured after the 13:30 gold settle.
This run contains look-ahead and is kept only to show what the timing fix changes.

| h | Model | RMSE | RMSE ratio | DM (SE) | p | MAE | MAE ratio | DM (AE) | p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Naive | 1.3728 | 1.0000 | – | – | 0.9648 | 1.0000 | – | – |
| 1 | HistMean | 1.3722 | 0.9996 | -0.66 | 0.509 | 0.9632 | 0.9983 | -2.23 | 0.026 |
| 1 | OLS | 1.3713 | 0.9989 | -0.55 | 0.584 | 0.9646 | 0.9998 | -0.09 | 0.930 |
| 1 | ARIMA | 1.3720 | 0.9994 | -0.38 | 0.704 | 0.9633 | 0.9985 | -0.84 | 0.403 |
| 1 | ARIMA_alt | 1.3720 | 0.9994 | -0.38 | 0.704 | 0.9633 | 0.9985 | -0.84 | 0.403 |
| 5 | Naive | 1.3760 | 1.0000 | – | – | 0.9684 | 1.0000 | – | – |
| 5 | HistMean | 1.3754 | 0.9996 | -0.67 | 0.501 | 0.9668 | 0.9983 | -2.25 | 0.025 |
| 5 | OLS | 1.3768 | 1.0006 | 0.44 | 0.661 | 0.9692 | 1.0007 | 0.47 | 0.638 |
| 5 | ARIMA | 1.3754 | 0.9996 | -0.67 | 0.502 | 0.9668 | 0.9983 | -2.24 | 0.025 |
| 5 | ARIMA_alt | 1.3754 | 0.9996 | -0.67 | 0.502 | 0.9668 | 0.9983 | -2.24 | 0.025 |

## Findings

1. **No model beats the zero-return benchmark significantly on RMSE**, for either series or horizon.
   HistMean and ARIMA are ahead (ratios 0.9994 to 0.9997, smallest p = 0.50); OLS is behind in every
   correctly timed run (ratios 1.0002 to 1.0011). No squared-error DM test is significant at 10%.
2. **HistMean (and ARIMA where it equals the mean) wins on MAE by about 0.17%**, significant at 5%
   (DM ≈ −2.2 to −2.4). This comes from gold's steady rise over the evaluation window: a small positive
   forecast is right on most days. It is a drift effect, not predictability from the regressors.
3. **OLS against ARIMA:** for GLD no difference is significant at 5% (smallest p = 0.07, absolute error,
   h = 5). For GC=F OLS is significantly worse at h = 1 on both losses (p = 0.044 and 0.040) and at
   h = 5 on absolute error (p = 0.044). See `dm_ols_vs_arima.csv`.
4. **Direction:** the best hit rate is 55% for both series, achieved by always forecasting "up", which is
   exactly the share of up days. OLS gets 50% to 53%, below that. No Pesaran-Timmermann test rejects
   (smallest p = 0.20), so no model shows market-timing ability.
5. **Mincer-Zarnowitz:** the test rejects for HistMean (p ≈ 0.01, slope about −14): its small day-to-day
   changes move against the next return. It does not reject for OLS on GLD at h = 1 (p = 0.29), only
   because the slope is too imprecise to tell from 0 or 1.
6. **Timing fix matters a little for GC=F:** with the GLD timing (look-ahead run above) OLS shows an
   h = 1 RMSE ratio of 0.9989 and a 53.1% hit rate; with the corrected timing it is 1.0005 and 51.0%.
   The apparent edge was look-ahead.
7. The GLD results equal `results/scoreboard_mean.csv` exactly (same design and information set).

## Files

| File | Contents |
|---|---|
| `scoreboard_rmse_mae.csv` | RMSE, MAE, ratios to Naive, DM against Naive, every run, model and horizon |
| `dm_vs_naive.csv` | The DM tests against Naive only |
| `dm_ols_vs_arima.csv` | DM of OLS against ARIMA (SE and AE losses) |
| `directional_accuracy.csv` | Hit rates, binomial and Pesaran-Timmermann tests |
| `mincer_zarnowitz.csv` | Mincer-Zarnowitz regressions and Wald tests |
| `forecasts_<run>_h<h>.csv` | Every forecast, with origin and target dates |
| `selection_ols_<run>.csv` | AIC comparison of the OLS specifications on the estimation window |
| `run_config.json` | Splits, selected models and run times |
