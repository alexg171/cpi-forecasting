"""Download the FRED price indexes, save the raw and clean data, and make Figure 1.

Input: FRED via pandas-datareader (only if data/raw/fred_prices_raw.csv is missing)
Output: data/raw/fred_prices_raw.csv, data/clean/inflation_annualized.csv,
        output/fig_headline_price_levels.png (Figure 1);
        data memo Tables 1 and 2 printed to the terminal
Run from the repository root: python code/prepare_data.py
"""

import warnings
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas_datareader.data as web
from statsmodels.tsa.stattools import adfuller, kpss

import helpers

RAW_DIR = helpers.ROOT / "data" / "raw"
CLEAN_DIR = helpers.ROOT / "data" / "clean"
OUTPUT_DIR = helpers.ROOT / "output"
RAW_PATH = RAW_DIR / "fred_prices_raw.csv"
RAW_README = RAW_DIR / "fred_prices_raw_README.txt"

# FRED ID -> label (food, energy and energy services were only used in the data memo)
SERIES = {
    "CPIAUCSL": "CPI: All items",
    "CPILFESL": "CPI: All items less food & energy (core)",
    "PCEPI": "PCE chain-type price index",
    "CPIUFDSL": "CPI: Food",
    "CUSR0000SAF11": "CPI: Food at home",
    "CPIENGSL": "CPI: Energy",
    "CUSR0000SEHF": "CPI: Energy services",
    "CUSR0000SETB01": "CPI: Gasoline (all types)",
    "CUSR0000SEHF01": "CPI: Electricity",
}
HEADLINE = {"CPIAUCSL": "CPI", "CPILFESL": "Core CPI", "PCEPI": "PCE"}

# Data memo Table 1: data series
TABLE_1 = pd.DataFrame([
    ("Headline", "CPI-U: All Items", "CPIAUCSL", "BLS", "1982–84=100"),
    ("Headline", "PCE: Chain-type Price Index", "PCEPI", "BEA", "2017=100"),
    ("Core", "CPI-U: All Items Less Food and Energy", "CPILFESL", "BLS", "1982–84=100"),
    ("Food", "CPI-U: Food", "CPIUFDSL", "BLS", "1982–84=100"),
    ("Energy", "CPI-U: Energy", "CPIENGSL", "BLS", "1982–84=100"),
    ("Gasoline", "CPI-U: Gasoline (All Types)", "CUSR0000SETB01", "BLS", "1982–84=100"),
    ("Electricity", "CPI-U: Electricity", "CUSR0000SEHF01", "BLS", "1982–84=100"),
], columns=["Category", "Series", "FRED ID", "Source", "Index base"])


def load_or_download():
    """Reuse the saved FRED download; download only if it is missing."""
    if RAW_PATH.exists():
        retrieved = RAW_README.read_text().split("Retrieved: ")[1].split()[0]
        return pd.read_csv(RAW_PATH, parse_dates=["date"], index_col="date"), retrieved

    prices_raw = web.DataReader(list(SERIES), "fred", start="1947-01-01")
    prices_raw.index.name = "date"
    retrieved = date.today().isoformat()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prices_raw.to_csv(RAW_PATH)
    RAW_README.write_text(
        "Source: FRED, Federal Reserve Bank of St. Louis, via pandas_datareader\n"
        f"Retrieved: {retrieved}\n"
        f"Series (monthly, seasonally adjusted index levels): {', '.join(SERIES)}\n")
    return prices_raw, retrieved


def coverage_table(prices_raw):
    """First month, last month and number of observations for each series."""
    return pd.DataFrame({
        "Series": [SERIES[k] for k in prices_raw],
        "Start": [prices_raw[k].first_valid_index().strftime("%Y-%m") for k in prices_raw],
        "End": [prices_raw[k].last_valid_index().strftime("%Y-%m") for k in prices_raw],
        "Obs": prices_raw.notna().sum().values,
    }, index=pd.Index(prices_raw.columns, name="FRED ID"))


def clean_inflation(prices_raw):
    """Annualized monthly inflation (1200 * change in log price) over the main sample.

    October-November 2025 CPI stay blank here; the fit scripts interpolate the gap.
    """
    inflation = 1200 * np.log(prices_raw).diff()
    return inflation.loc[helpers.SAMPLE_START:helpers.SAMPLE_END]


def memo_summary_table(inflation):
    """Data memo Table 2: summary statistics for headline inflation, split at COVID-19."""
    covid = helpers.BREAK_DATES["COVID-19"]
    subsamples = {"Full": (helpers.SAMPLE_START, helpers.SAMPLE_END),
                  "Pre-COVID": (helpers.SAMPLE_START, "2020-02-01"),
                  "Post-COVID": (covid, helpers.SAMPLE_END)}
    rows = {}
    for sid, name in HEADLINE.items():
        for sample, (start, end) in subsamples.items():
            s = inflation[sid].loc[start:end].dropna()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # KPSS p-values are bounded at 0.01 / 0.10
                adf_p = adfuller(s, regression="c", autolag="AIC")[1]   # default lag cap, as in the memo
                kpss_p = kpss(s, regression="c", nlags="auto")[1]
            rows[(name, sample)] = {
                "N": len(s), "Mean": s.mean(), "SD": s.std(),
                "Min (date)": f"{s.min():.2f} ({s.idxmin():%Y-%m})",
                "Max (date)": f"{s.max():.2f} ({s.idxmax():%Y-%m})",
                "ADF p": adf_p, "KPSS p": kpss_p,
            }
    return pd.DataFrame(rows).T.rename_axis(["Series", "Sample"])


def fig_headline_levels(prices_raw, retrieved):
    """Figure 1: raw headline price indexes with the shock dates."""
    fig, ax = plt.subplots(figsize=(10, 5))
    recent = prices_raw.loc[helpers.FIGURE_START:helpers.SAMPLE_END]
    for sid in HEADLINE:
        ax.plot(recent.index, recent[sid], lw=1.2, label=SERIES[sid])
    ax.set_xlim(recent.index.min(), recent.index.max())
    label_heights = [0.6, 0.55, 0.85]   # keeps the three labels off each other and the lines
    for (name, d), height in zip(helpers.BREAK_DATES.items(), label_heights):
        ax.axvline(pd.Timestamp(d), color="gray", ls="--", lw=0.8)
        ax.text(pd.Timestamp(d), height, f"{name} ", transform=ax.get_xaxis_transform(),
                rotation=90, va="top", ha="right", fontsize=8, color="gray")
    ax.set(title="U.S. headline price indexes, monthly, seasonally adjusted",
           xlabel="Month", ylabel="Index level (CPI: 1982–84 = 100; PCE: 2017 = 100)")
    ax.legend(loc="upper left", frameon=False)
    fig.text(0.01, -0.02, "Source: U.S. Bureau of Labor Statistics (CPI) and Bureau of Economic Analysis (PCE) "
             f"via FRED, Federal Reserve Bank of St. Louis; retrieved {retrieved}.", fontsize=8, ha="left")
    fig.tight_layout()
    return fig


def main():
    """Save the data, print the memo tables and save Figure 1."""
    prices_raw, retrieved = load_or_download()
    helpers.save(coverage_table(prices_raw), OUTPUT_DIR, "data_coverage")
    helpers.save(TABLE_1, OUTPUT_DIR, "memo_table1_series", index=False)

    inflation = clean_inflation(prices_raw)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    inflation.to_csv(CLEAN_DIR / "inflation_annualized.csv", float_format="%.6f")
    helpers.save(memo_summary_table(inflation), OUTPUT_DIR, "memo_table2_summary")

    fig = fig_headline_levels(prices_raw, retrieved)
    fig.savefig(OUTPUT_DIR / "fig_headline_price_levels.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved data/clean/inflation_annualized.csv ({len(inflation)} months) and Figure 1")


if __name__ == "__main__":
    main()
