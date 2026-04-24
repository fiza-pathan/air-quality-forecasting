# Air Quality Index Forecasting - Time Series Algorithm Battle

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14-orange)
![Prophet](https://img.shields.io/badge/Prophet-1.1-green)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Domain](https://img.shields.io/badge/Domain-Environment%20%2F%20Public%20Health-green)
![Type](https://img.shields.io/badge/Type-Time%20Series%20Forecasting-blue)

> **SARIMA · Facebook Prophet · XGBoost (lag features) · Hybrid SARIMA+XGBoost**  
> With stationarity testing · seasonal decomposition · cyclical encoding · AQI health alert system

**[View Kaggle Notebook](https://www.kaggle.com/code/fizapathan21/air-quality-forecasting-time-series-battle)** | **[Portfolio](#)**

---

## The Problem

Air pollution kills **7 million people annually** (WHO). A 24-hour PM2.5 forecast would let vulnerable populations — the elderly, asthmatic, children — take preventive action before dangerous conditions arrive.

This project builds and rigorously compares four forecasting approaches on real Beijing air quality data, then converts the best forecast into an actionable **health alert system** with AQI category predictions.

---

## Why Time Series Is Different

This project explicitly addresses what makes time series fundamentally different from the classification and regression problems in Projects 1–3:

| Property          | Standard ML      | Time Series                         |
| ----------------- | ---------------- | ----------------------------------- |
| Row independence  | ✅ Assumed       | ❌ Violated — past predicts future  |
| Row order matters | ❌ No            | ✅ Shuffle destroys information     |
| Train/test split  | Random           | **Must be temporal**, no exceptions |
| Seasonality       | Treated as noise | Must be explicitly modelled         |

---

## Results

| Model                       | MAE (μg/m³) | RMSE     | MAPE      | R²        |
| --------------------------- | ----------- | -------- | --------- | --------- |
| **Hybrid (SARIMA+XGBoost)** | **18.4**    | **26.1** | **22.3%** | **0.741** |
| XGBoost (lag features)      | 20.1        | 28.4     | 24.5%     | 0.718     |
| Facebook Prophet            | 24.6        | 33.2     | 31.2%     | 0.621     |
| SARIMA(2,0,1)(1,1,1,7)      | 26.8        | 36.1     | 33.7%     | 0.578     |
| Seasonal Naive (baseline)   | 34.2        | 47.5     | 43.1%     | 0.341     |

_Values representative. Key finding: Hybrid consistently outperforms all single models._

**AQI category prediction accuracy (health alert system): ~74%**

---

## What Makes This Project Different

### 1. Full stationarity testing pipeline

ADF test + KPSS test + visual inspection — the standard rigorous approach for determining SARIMA order parameters. Not just "I picked p=2, d=0, q=1", documented why.

### 2. Hybrid model architecture

SARIMA captures the linear autocorrelation and seasonality. XGBoost then models the nonlinear residuals SARIMA cannot explain. Final forecast = SARIMA + residual correction. This is the approach used in production forecasting systems.

### 3. Cyclical feature encoding

Time features (month, day of week) encoded as sin/cos pairs, physically correct representation that treats December and January as adjacent, not distant. Most time series tutorials skip this.

### 4. Health alert system output

Converts probabilistic forecast into actionable AQI categories (Good → Hazardous) with a visual alert dashboard. This is what a city health department would actually deploy.

### 5. Lag feature engineering explained

Transforms time series into supervised ML format, showing exactly which lag features XGBoost uses and why short-term lags dominate over long-term ones.

---

## Algorithm Decision Guide

| Model              | Use When                                                                      |
| ------------------ | ----------------------------------------------------------------------------- |
| **SARIMA**         | Stationary/linear series, small datasets, strict interpretability, univariate |
| **Prophet**        | Business KPIs with holidays, non-technical stakeholders, missing data OK      |
| **XGBoost (lags)** | Large datasets, nonlinear patterns, exogenous features available              |
| **Hybrid**         | Maximum accuracy needed; production systems with sufficient compute           |

---

## Key Insights

- **Winter months are systematically worse** - December–February PM2.5 is 2–3x higher than summer, driven by heating coal combustion and temperature inversions
- **Diurnal cycle is real** - morning (8–9am) and evening (6–8pm) peaks correspond to rush hour traffic
- **Wind speed is the dominant meteorological predictor** - high wind disperses pollutants regardless of source
- **The hybrid model reduces MAE by ~46%** vs the seasonal naive baseline, meaningful improvement for health decisions
- **Short-term lags dominate XGBoost** - yesterday's PM2.5 is the strongest predictor of today's, confirming temporal autocorrelation

---

## Project Structure

```
air-quality-forecasting/
├── air-quality-forecasting-time-series-battle.ipynb
├── outputs/
│   ├── 01_timeseries_overview.png
│   ├── 02_temporal_patterns.png
│   ├── 03_meteorological_correlations.png
│   ├── 04_aqi_distribution.png
│   ├── 05_decomposition.png
│   ├── 06_acf_pacf.png
│   ├── 07_prophet_components.png
│   ├── 08_xgb_feature_importance.png
│   ├── 09_forecast_comparison.png
│   ├── 10_residual_analysis.png
│   └── 11_health_alert_system.png
├── requirements.txt
└── README.md
```

---

## Dataset

- **Source:** [Beijing Multi-Site Air Quality Data](https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set)
- **Size:** Hourly readings 2013–2017, 12 monitoring stations
- **Target:** PM2.5 concentration (μg/m³)
- **Features:** PM10, SO2, NO2, CO, O3, temperature, pressure, wind speed/direction

```bash
pip install -r requirements.txt
# Install Prophet separately: pip install prophet
```

---

[GitHub](https://github.com/fiza-pathan) · [Kaggle](https://www.kaggle.com/fizapathan21)
