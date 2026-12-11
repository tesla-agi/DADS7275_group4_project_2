# Multi-Horizon Electricity Demand Forecasting
### Forecasting hourly PJM East grid load 1 hour, 1 day and 1 week ahead: statistical, gradient-boosting, deep-learning and zero-shot foundation models

**DADS 7275 · Group 4 · Project 2**
Muhammad Hamid · Mark Karu Wagh · Aditya Shashikant Randive

We forecast hourly electricity demand for the [PJM East](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) region and compare **15 models** from five families on the same rolling-origin backtest. The study has two focuses: (1) how accuracy degrades from **1-hour → 24-hour → 168-hour** horizons, and (2) whether pretrained **time-series foundation models used zero-shot** (Google TimesFM 2.5, Amazon Chronos-Bolt) can match models trained on this grid.

## Repository contents

| File | Description |
|---|---|
| `PJME_Multi_Horizon_Forecasting.ipynb` | The full pipeline in one executed notebook: preprocessing, EDA, all 15 models, evaluation, horizon study, stability, significance tests, trade-offs |
| `Final_Report.pdf` / `Final_Report.docx` | The project report |
| `Project_Proposal.pdf` | The original project proposal |
| `data/PJME_hourly.csv` | PJM East hourly load, 2002–2018 (Kaggle, CC0) |
| `figures/` | Every figure produced by the notebook |
| `results/` | Metric tables (CSV), per-lead and per-origin errors, and every model's raw forecasts (`forecasts/*.npy`, 550 origins × 168 leads) |
| `requirements.txt` | Pinned package versions |

## Pipeline

```mermaid
flowchart TD
    subgraph DATA["1 · Data & preprocessing"]
        RAW["PJME_hourly.csv<br/>145,366 rows, 2002–2018"] --> CLEAN["Sort · average 4 duplicate DST hours<br/>reindex hourly · interpolate 30 missing hours"]
        CLEAN --> CAL["Calendar + US federal holiday features"]
        CLEAN --> SPLIT["Chronological split<br/>train 2002–14 · val 2015–16 · test 2017–Aug 2018"]
    end

    SPLIT --> EDA["2 · EDA<br/>profiles · MSTL · ACF/PACF · ADF/KPSS"]

    subgraph MODELS["3 · Models: each emits a 168-hour forecast per origin"]
        B["Baselines<br/>naive · seasonal naive 24/168 · MA · seasonal MA"]
        S["Statistical<br/>SARIMA · SARIMAX (off-day regressors) · Prophet"]
        G["LightGBM<br/>direct, 5 lead buckets, anchor residual"]
        D["Deep learning (MIMO)<br/>LSTM · GRU · TCN · PatchTST"]
        F["Foundation, zero-shot<br/>TimesFM 2.5 · Chronos-Bolt"]
    end

    SPLIT --> B & S & G & D
    CAL --> S & G & D
    CLEAN --> F

    subgraph EVAL["4 · Rolling-origin backtest"]
        O["550 origins, every 25 h<br/>Jan 2017 → Jul 2018"]
        M["MAE · RMSE · MAPE<br/>at 1 h, 24 h, 168 h + per-lead curve"]
        ST["Stability: 6 test windows<br/>Diebold–Mariano tests"]
        O --> M --> ST
    end

    MODELS --> O
    ST --> RES["5 · Results, trade-offs, report"]
```

### Shared design for LightGBM and the deep nets

```mermaid
flowchart LR
    H["Past 336 h of load<br/>+ calendar channels"] --> ENC["Encoder<br/>LSTM / GRU / TCN"]
    ENC --> HEAD["Known-future head<br/>per-lead code ⊕ future calendar → MLP"]
    FC["Future calendar<br/>(hour, weekday, holiday)"] --> HEAD
    A["Seasonal-naive anchor<br/>last value + yesterday's change"] --> SUM(("+"))
    HEAD --> SUM --> OUT["168-hour forecast"]
```

## Data

- Source: PJM Interconnection via Kaggle *Hourly Energy Consumption* (`PJME_hourly.csv`)
- 145,392 hourly points after cleaning (2002-01-01 → 2018-08-03), annual mean 30.7–33.6 GW, peak 62.0 GW
- Strong daily, weekly (weekends ≈10% lower) and yearly (summer and winter peaks) seasonality; weekday holidays ≈6% lower

## Results (550 rolling origins, MAPE %)

| Model | Family | 1 h | 24 h | 168 h |
|---|---|---|---|---|
| TimesFM 2.5 | Foundation (zero-shot) | 0.75 | 3.37 | 4.68 |
| Chronos-Bolt | Foundation (zero-shot) | 1.05 | 4.40 | 8.59 |
| LightGBM | Gradient boosting | 0.78 | 4.43 | 8.46 |
| PatchTST | Deep learning | 1.83 | 4.54 | 8.21 |
| TCN | Deep learning | 1.27 | 4.78 | 8.53 |
| SARIMAX | Statistical | 0.68 | 4.81 | 8.32 |
| GRU | Deep learning | 1.30 | 4.95 | 9.47 |
| LSTM | Deep learning | 1.32 | 5.16 | 10.23 |
| SARIMA | Statistical | 0.69 | 5.39 | 9.00 |
| Seasonal naive 24h | Baseline | 7.46 | 7.31 | 11.02 |
| Seasonal MA 4wk | Baseline | 10.10 | 9.95 | 9.97 |
| Prophet | Statistical | 10.01 | 10.15 | 10.18 |
| Seasonal naive 168h | Baseline | 11.27 | 11.00 | 11.04 |
| Moving average 24h | Baseline | 11.63 | 12.46 | 14.80 |
| Naive | Baseline | 3.31 | 14.74 | 18.01 |

- **Next hour:** SARIMAX is best (0.68%); every model that conditions on recent observations stays below about 2%.
- **Day ahead:** the best trained model is **LightGBM** (4.43%). Most trained models fall within about a point of each other, against 7.31% for the seasonal naive baseline.
- **Week ahead:** trained models finish at 8–10%, mostly because none of them observe the weather. Prophet's purely calendar-based forecast is close behind at this horizon.
- **Zero-shot:** Chronos-Bolt matches LightGBM with no training. TimesFM 2.5 is best overall at 24 h and 168 h (3.37% / 4.68%). Its week-ahead result is far ahead of every other model, and this public dataset may be in its pretraining data; see Section 6 of the report.
- **Trade-off:** SARIMAX (12 parameters, seconds to fit, directly interpretable coefficients) is the best mix of accuracy, cost and interpretability.

![Error vs lead time](figures/12_error_vs_lead.png)

## How to run

```bash
conda create -n pjme python=3.11 -y && conda activate pjme
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace PJME_Multi_Horizon_Forecasting.ipynb
```

The notebook reads `data/PJME_hourly.csv` (downloaded with `kagglehub` if missing). The full run takes about 1 hour on an Apple-silicon laptop, mostly LightGBM training and the deep models. It uses CUDA or Apple MPS when available. Settings such as `H`, `CONTEXT`, `ORIGIN_STEP` and the split dates are in the configuration cell at the top.

## Tech stack

Python · pandas · NumPy · statsmodels · Prophet · LightGBM · PyTorch · TimesFM · Chronos · scikit-learn · Matplotlib · seaborn
