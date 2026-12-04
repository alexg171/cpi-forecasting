# U.S. Inflation After the Shocks

**Dashboard:** https://alexg171.github.io/cpi-forecasting/
**Paper:** [paper/paper.pdf](paper/paper.pdf)

ECON 5371 Forecasting, The University of Texas at El Paso. Author: Alexandra Gamez.

## Project description

This project asks how U.S. inflation changed after three shocks: COVID-19 (March 2020), the 2025
tariffs (April 2025) and the Iran conflict (February 2026). It also asks whether the categories
households feel most (food at home, gasoline and electricity) react differently from headline
inflation (CPI, core CPI and PCE).

For each of the six series, the code:

1. turns the price index into annualized monthly inflation and checks stationarity;
2. picks an ARIMA model from the ACF/PACF, information criteria and residual tests;
3. tests for breaks in the mean, persistence and volatility at the three shock dates, and
   searches for breaks at unknown dates (QLR, Bai-Perron);
4. forecasts January 2024 – August 2026 and compares the forecasts with a random walk and the
   historical mean (Diebold-Mariano tests).

## Data

All series are monthly, seasonally adjusted, from FRED (Federal Reserve Bank of St. Louis),
downloaded with `pandas-datareader` on October 2, 2026. The raw download is saved in `data/raw/`
and fixed at data through August 2026, so later FRED revisions do not change the results. No API
key is needed.

| Series | FRED ID | Link |
|---|---|---|
| CPI-U: All items (headline) | CPIAUCSL | https://fred.stlouisfed.org/series/CPIAUCSL |
| CPI-U: All items less food and energy (core) | CPILFESL | https://fred.stlouisfed.org/series/CPILFESL |
| PCE chain-type price index | PCEPI | https://fred.stlouisfed.org/series/PCEPI |
| CPI-U: Food at home | CUSR0000SAF11 | https://fred.stlouisfed.org/series/CUSR0000SAF11 |
| CPI-U: Gasoline (all types) | CUSR0000SETB01 | https://fred.stlouisfed.org/series/CUSR0000SETB01 |
| CPI-U: Electricity | CUSR0000SEHF01 | https://fred.stlouisfed.org/series/CUSR0000SEHF01 |

The raw file also has CPI-U: Food (CPIUFDSL), Energy (CPIENGSL) and Energy services
(CUSR0000SEHF). They were downloaded for the data memo and are not used in the paper.
October 2025 CPI was not published (government shutdown); the code fills it by log-linear
interpolation. See `data/raw/fred_prices_raw_README.txt`.

## Software

Python 3.13.7, with these libraries (also listed in `requirements.txt`):

| Library | Version | Used for |
|---|---|---|
| pandas | 2.3.2 | data handling and tables |
| numpy | 2.3.2 | log differences and arrays |
| scipy | 1.16.1 | distributions for the test p-values |
| statsmodels | 0.14.5 | ARIMA, ADF/KPSS, Ljung-Box, Jarque-Bera, HAC regressions |
| matplotlib | 3.10.6 | figures |
| pandas-datareader | 0.10.0 | FRED download |
| jupyter | 1.1.1 | optional, only to open `code/data_memo.ipynb` |

Install them with:

```bash
pip install -r requirements.txt
```

## Replication

From the repository root, run these commands in order (same on Windows, Mac and Linux):

```bash
python code/prepare_data.py
python code/summary_stats.py
python code/fit_cpi.py
python code/fit_core_cpi.py
python code/fit_pce.py
python code/fit_food_at_home.py
python code/fit_gasoline.py
python code/fit_electricity.py
```

Each script prints its tables to the terminal and saves them as CSV files, with its figures as PNG
files, in `output/` (or `output/<series>/` for the fit scripts). What each script does:

1. **`prepare_data.py` (data and Figure 1):** reuses `data/raw/fred_prices_raw.csv` (it only
   downloads again if that file is missing), writes `data/clean/inflation_annualized.csv`,
   saves Figure 1 (`output/fig_headline_price_levels.png`) and the data memo tables.
   `code/data_memo.ipynb` shows the same tables and Figure 1 in a notebook; it calls
   `prepare_data.py` and is optional.
2. **`summary_stats.py`:** saves Tables 2, 3, A1 and A2 and Figures 2 and 3
   (`output/fig_subcategory_price_levels.png`, `output/fig_subcategory_inflation.png`).
3. **`fit_<series>.py` (one script per series):** each runs the same steps and saves its tables and
   figures in `output/<series>/`. The model choices (differencing, candidates, selected model, pulse
   dummies) are the constants at the top of each script. `code/helpers.py` holds the shared
   functions; it is not run on its own.

To rebuild the dashboard after running the scripts (needs [Quarto](https://quarto.org)):

```bash
cd dashboard
quarto render index.qmd
```

It reads the CSV and PNG files in `output/` and writes the site to `docs/`.

Where each result in the paper comes from:

| Paper | File in `output/<series>/` |
|---|---|
| Table 4 | `step5_diagnostics.csv` |
| Tables 5a–5c | `step6_breaks_known.csv`, `step6_lr_test.csv` |
| Table 6, Table A3 | `step9_accuracy.csv`, `step9_diebold_mariano.csv`, `step9_interval_coverage.csv` |
| Section 5.4 | `robust_pulses.csv`, `robust_shutdown.csv` |
| Figures A1–A6 | `step3_acf_pacf.png` |
| Figure 4, Figures A7–A12 | `step7_bai_perron.png` |
| Figure 5, Figures A13–A18 | `step6_covid_regimes.png` |
| Figure 6, Figures A19–A24 | `step8_forecasts.png` |

## Folder structure

```
data/raw/      FRED download, exactly as retrieved (+ README on the series)
data/clean/    annualized monthly inflation (written by prepare_data.py)
code/          prepare_data.py, summary_stats.py, one fit script per series, helpers.py,
               data_memo.ipynb (optional view of the data memo tables and Figure 1)
output/        tables (CSV) and figures (PNG); output/<series>/ holds each series' results
paper/         the final paper (PDF)
dashboard/     Quarto dashboard source
docs/          rendered dashboard, served by GitHub Pages
```
