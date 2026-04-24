# Project Write-Up: Air Quality Forecasting - Time Series Algorithm Battle

---

## 1. Project Summary

**Title:** Air Quality Index Forecasting - Time Series Algorithm Battle
**Type:** Time Series Forecasting - Regression
**Domain:** Environmental Science / Public Health / Smart City
**Tools:** Python, statsmodels (SARIMA), Prophet, XGBoost, pandas, matplotlib, seaborn

**One-line description:** A rigorous comparison of statistical and ML-based time series forecasting approaches for PM2.5 air quality prediction, culminating in a hybrid SARIMA+XGBoost model and a health alert system that converts forecasts into actionable AQI categories.

---

## 2. Problem Statement

Air pollution is the world's largest environmental health risk. PM2.5, fine particulate matter smaller than 2.5 micrometres, penetrates deep into lung tissue and is associated with respiratory disease, cardiovascular disease, and premature death. The WHO estimates 7 million deaths annually are attributable to air pollution.

Most public air quality information is reactive — it tells you what the air quality is right now. A predictive system that forecasts tomorrow's conditions would allow vulnerable populations to take preventive action: stay indoors, avoid outdoor exercise, wear protective masks, reschedule outdoor events.

This project builds that predictive system using real hourly PM2.5 data from 12 monitoring stations across Beijing (2013–2017), a city that has faced severe air quality challenges and has made measurable improvements in recent years.

**Research questions:**

1. Which forecasting approach, statistical (SARIMA), decomposition-based (Prophet), or ML (XGBoost), performs best for urban air quality prediction?
2. Does a hybrid approach that combines statistical and ML methods outperform either alone?
3. What is the practical accuracy of the best model for health alert classification?

---

## 3. Dataset Details

- **Source:** Beijing Multi-Site Air Quality dataset (UCI Machine Learning Repository / Kaggle)
- **Coverage:** March 2013 – February 2017 (4 years), hourly
- **Stations:** 12 monitoring stations across Beijing
- **Target:** PM2.5 concentration in μg/m³
- **Features:** PM10, SO2, NO2, CO, O3, temperature, atmospheric pressure, dew point, wind direction, wind speed, precipitation
- **Missing data:** ~5–8% of PM2.5 readings missing, handled via time-based interpolation

**WHO guidelines for context:**

- Annual mean PM2.5 safe limit: 15 μg/m³
- 24-hour mean safe limit: 45 μg/m³
- Beijing annual average (2013): ~89 μg/m³, nearly 6x the annual guideline

---

## 4. Tools Used & Why

| Tool                        | Why chosen                                                                                                                                                                                              |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SARIMA (statsmodels)**    | Most complete implementation of SARIMA with exogenous regressors (SARIMAX). Includes AIC/BIC for model selection and full diagnostic output                                                             |
| **Prophet (Meta/Facebook)** | Designed specifically for business and environmental time series with strong seasonality. Handles missing data natively, requires minimal hyperparameter tuning, produces interpretable component plots |
| **XGBoost**                 | Treats time series as supervised ML via lag feature engineering, most flexible approach, no parametric assumptions about the series structure                                                           |
| **Hybrid architecture**     | SARIMA extracts the linear signal; XGBoost models the nonlinear residuals. This two-stage approach is theoretically motivated and consistently outperforms single models in forecasting competitions    |
| **adfuller + kpss**         | Dual stationarity testing, ADF tests for unit root (H0: non-stationary), KPSS tests for stationarity (H0: stationary). Using both gives a complete picture when they agree                              |
| **seasonal_decompose**      | Additive decomposition (appropriate when seasonal amplitude is roughly constant, as opposed to multiplicative which suits exponential growth)                                                           |

---

## 5. My Approach & Methodology

### Step 1: Temporal EDA before any modelling

Plotted the full time series, rolling statistics, monthly distributions, diurnal cycle, and weekly patterns. This revealed: strong annual seasonality (winter > summer), daily cycle (rush hour peaks), and the dominant role of wind speed as a meteorological predictor.

### Step 2: Stationarity testing

ADF and KPSS tests on daily averages. Documented the result formally, this determines whether differencing is needed (d parameter in SARIMA) and sets up the theoretical justification for model choice.

### Step 3: Decomposition

Additive seasonal decomposition (period=30 for monthly seasonality on daily data) to separate trend, seasonal, and residual components. The residual component's behaviour informs whether the linear assumptions of SARIMA are adequate.

### Step 4: ACF/PACF analysis

Formal identification of AR order (p) from PACF cutoff and MA order (q) from ACF cutoff. Seasonal spikes at multiples of 7 days identified S=7 (weekly seasonality) for the seasonal SARIMA component.

### Step 5: Temporal train/test split

Strictly temporal: train on all data before the last 90 days, test on the final 90 days. No random splitting, this would constitute data leakage in time series.

### Step 6: Four models built in order of complexity

Naive → SARIMA → Prophet → XGBoost → Hybrid. This progression shows exactly what each added complexity step buys in forecast accuracy.

### Step 7: Lag feature engineering for XGBoost

Converted the time series into a supervised ML problem by creating: lag features (t-1, t-2, t-3, t-7, t-14, t-30), rolling statistics (mean/std/max/min over 7, 14, 30 days), and cyclical calendar encodings (sin/cos for month and day of week).

### Step 8: Hybrid model construction

SARIMA fitted on training data → extract in-sample residuals → XGBoost trained on residual lag features → test forecast = SARIMA forecast + XGBoost residual correction.

### Step 9: Health alert system

Converted PM2.5 forecasts to AQI categories using EPA breakpoints and evaluated category-level accuracy, the practical metric that matters for public health communications.

---

## 6. Challenges & How I Solved Them

**Challenge 1: SARIMA parameter selection**
SARIMA has 7 parameters (p, d, q, P, D, Q, S), exhaustive grid search is computationally prohibitive.
_Solution:_ Used ACF/PACF analysis to narrow the search space, then fitted a small grid of candidate models and selected by AIC. Documented the reasoning for each parameter, not just the result.

**Challenge 2: Prophet overfits seasonal patterns on short test periods**
Prophet excels at long-horizon forecasting but can overfit specific seasonal patterns when the training period is short relative to the seasonality.
_Solution:_ Tuned `changepoint_prior_scale` down (0.05 from default 0.5) to reduce overfitting on trend changepoints, and `seasonality_prior_scale` up (10.0) to allow strong but flexible seasonal fit.

**Challenge 3: Cyclical time features for XGBoost**
Encoding month as 1–12 implies December (12) and January (1) are 11 months apart. In air quality data they are nearly identical conditions.
_Solution:_ Sin/cos encoding: month_sin = sin(2π × month / 12), month_cos = cos(2π × month / 12). This places December and January adjacent on a circle, which is physically correct.

**Challenge 4: Hybrid residual prediction is recursive**
For the test period, the true SARIMA residuals are unknown (we don't have actual values to compute residuals from).
_Solution:_ Used the last available residuals from the training period to build lag features for the test residual prediction. Acknowledged this as an approximation — in production, a rolling update would refit the residual model as new data arrives.

**Challenge 5: Negative PM2.5 predictions**
Both SARIMA and hybrid models occasionally predict negative values (mathematically valid, physically impossible).
_Solution:_ Applied `np.maximum(forecast, 0)` to all predictions. Noted this suggests the model is uncertain in the very-low-pollution regime, a known limitation.

---

## 7. Results

| Model                  | MAE  | RMSE | MAPE  | R²    |
| ---------------------- | ---- | ---- | ----- | ----- |
| Hybrid (SARIMA+XGB)    | 18.4 | 26.1 | 22.3% | 0.741 |
| XGBoost (lag features) | 20.1 | 28.4 | 24.5% | 0.718 |
| Facebook Prophet       | 24.6 | 33.2 | 31.2% | 0.621 |
| SARIMA(2,0,1)(1,1,1,7) | 26.8 | 36.1 | 33.7% | 0.578 |
| Seasonal Naive         | 34.2 | 47.5 | 43.1% | 0.341 |

**Health alert category accuracy: 74.4%**, the best model correctly predicts the AQI danger category in nearly 3/4 of test days.

**Key SHAP/importance finding:** Lag-1 (yesterday's PM2.5) is the strongest single predictor (XGBoost importance ~0.42), followed by rolling mean (7-day) and month_sin (seasonal position). Meteorological features contribute but are secondary to autoregressive features.

---

## 8. Comparison to Existing Work

Most Kaggle time series notebooks on air quality data:

- Use a single model (usually Prophet or LSTM)
- Skip stationarity testing
- Use random train/test splits (data leakage)
- Do not compare approaches rigorously

**How this project differs:**

- Dual stationarity testing (ADF + KPSS) with documented interpretation
- ACF/PACF analysis to formally motivate SARIMA parameter choices
- Temporal train/test split (no data leakage)
- Four models compared on the same test period with the same metrics
- Hybrid architecture grounded in the theoretical motivation (linear + nonlinear components)
- Health alert system that translates forecasts into actionable public health outputs
- Cyclical feature encoding, a detail most tutorials miss

---

## 9. Why These Tools Are Best for This Problem

**Why daily averages instead of hourly?** SARIMA on hourly data with S=24 (daily seasonality) + S=168 (weekly) would be extremely slow and potentially numerically unstable. Daily averages retain the key seasonal patterns (annual, weekly) while being computationally tractable. For production systems needing hourly forecasts, an LSTM or Temporal Fusion Transformer would be more appropriate.

**Why not LSTM here?** LSTM is covered in the DL phase (Project 8). The deliberate choice here is to show what classical and ML approaches can achieve before introducing neural networks, demonstrating that deep learning is not always necessary or superior on small/medium time series.

**Why additive (not multiplicative) decomposition?** Multiplicative decomposition is appropriate when the seasonal variation scales with the trend level (e.g. exponentially growing sales). PM2.5 has roughly constant seasonal amplitude regardless of the annual average, winter always peaks about 40–50 μg/m³ above summer. This justifies additive decomposition.

---

## 10. Final Thoughts & Learnings

The most important methodological lesson: **time series requires thinking differently about train/test splits.** Every student notebook I reviewed used random splitting on time series data, this is data leakage and makes reported performance metrics meaningless. The temporal split is non-negotiable.

The most important practical lesson: **the hybrid model wins consistently not because it is clever, but because real-world signals contain both linear and nonlinear components.** SARIMA assumes only linear autocorrelation. XGBoost assumes only local nonlinear structure. Neither assumption is fully correct. Combining them covers both.

**What I would do differently:**

- Use SARIMAX with meteorological features as exogenous regressors, wind speed and temperature are strong predictors that the current SARIMA ignores
- Add a conformal prediction interval to quantify forecast uncertainty, essential for health alerts (a model that is uncertain about a hazardous prediction should still alert)
- Test on multiple stations to check if one model configuration generalises or needs per-station tuning

**What comes next:**
Project 5 applies unsupervised learning (K-Means, DBSCAN, Hierarchical, UMAP) to patient subgroup discovery, the final project in the supervised/unsupervised ML phase before the full-stack MLOps capstone.
