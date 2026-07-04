# Daily Ride Demand Forecasting

Daily bike-share ride demand forecasting with Prophet, using weather and calendar signals, validated against a seasonal-naive baseline.

## What it does

The pipeline downloads about four and a half years of Capital Bikeshare trip records (22.9M rides), aggregates them to a daily demand series, joins daily weather regressors, and fits a Prophet model with yearly, weekly, holiday, and weather effects. It is evaluated on a strictly temporal 90-day holdout against a weekly seasonal-naive baseline, cross-validated with rolling origins, and finishes with an honest 14-day forward forecast driven by a real weather forecast.

## Results

On the 90-day holdout (2026-03-03 to 2026-05-31), Prophet reduces MAE from 6,543 to 4,221 rides per day, about 35% better than the seasonal-naive baseline (RMSE 4,809 vs 7,440, MAPE 21.8% vs 34.9%).

![Holdout forecast](reports/figures/03_test_forecast.png)

![Model vs baseline](reports/figures/04_model_vs_baseline.png)

## Data sources

- Trips: [Capital Bikeshare System Data](https://capitalbikeshare.com/system-data), used under the [Capital Bikeshare Data License Agreement](https://capitalbikeshare.com/data-license-agreement).
- Weather: [Open-Meteo](https://open-meteo.com/) historical archive and forecast APIs, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No API keys needed for either source.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name bikeshare-forecast --display-name "bikeshare-forecast"

python -m src.download   # downloads trips + weather (idempotent, ~4 GB extracted)
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 \
  --ExecutePreprocessor.kernel_name=bikeshare-forecast \
  notebooks/01_bikeshare_demand_forecast.ipynb
```

Or open `notebooks/01_bikeshare_demand_forecast.ipynb` and run all cells. Prophet installs from a prebuilt wheel, no compiler needed.

## Attribution

Trip data belongs to Capital Bikeshare and is used under their data license. Weather data by Open-Meteo (CC BY 4.0). This project is for educational and portfolio use.
