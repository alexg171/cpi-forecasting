"""Summary statistics, appendix tables and sub-category figures.

Input: data/raw/fred_prices_raw.csv
Output: Tables 2, 3, A1 and A2 printed to the terminal;
Figures 2 and 3 in output/
Run from the repository root: python code/summary_stats.py
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

import helpers

OUTPUT_DIR = helpers.ROOT / "output"

# Series in Tables 2 and 3
HEADLINE = {"CPIAUCSL": "CPI", "CPILFESL": "Core CPI", "PCEPI": "PCE"}
SUBCATEGORIES = {"CUSR0000SAF11": "Food at home", "CUSR0000SETB01": "Gasoline", "CUSR0000SEHF01": "Electricity"}

# Subsamples; unit-root tests only with at least 60 months
SUBSAMPLES = {
    "Full": (helpers.SAMPLE_START, helpers.SAMPLE_END),
    "Pre-COVID": (helpers.SAMPLE_START, "2020-02-01"),
    "Post-COVID": (helpers.BREAK_DATES["COVID-19"], helpers.SAMPLE_END),
    "Post-tariffs": (helpers.BREAK_DATES["2025 tariffs"], helpers.SAMPLE_END),
    "Post-Iran": (helpers.BREAK_DATES["2026 Iran conflict"], helpers.SAMPLE_END),
}
MIN_N_UNIT_ROOT = 60

# Series modeled in differences, and ACF/PACF lags checked (Table A2)
DIFFERENCED = {"CPILFESL": 1}
ACF_LAGS = 24


def describe(pi):
    """Summary statistics and unit-root p-values for each subsample."""
    rows = {}
    for name, (a, b) in SUBSAMPLES.items():
        s = pi.loc[a:b]
        row = {"N": len(s), "Mean": s.mean(), "SD": s.std(),
               "Min (date)": f"{s.min():.2f} ({s.idxmin():%Y-%m})",
               "Max (date)": f"{s.max():.2f} ({s.idxmax():%Y-%m})",
               "ADF p": None, "KPSS p": None}
        if len(s) >= MIN_N_UNIT_ROOT:
            tests = helpers.unit_root_tests(s, "c")
            row["ADF p"], row["KPSS p"] = tests["ADF p"], tests["KPSS p"]
        rows[name] = row
    return pd.DataFrame(rows).T


def summary_table(prices_raw, series):
    """Summary statistics table for a group of series."""
    tables, inflation = [], {}
    for sid, label in series.items():
        level, filled = helpers.prepare_series(prices_raw, sid)
        pi = helpers.to_inflation(level)
        inflation[label] = pi
        t = describe(pi)
        t.index = pd.MultiIndex.from_product([[label], t.index], names=["Series", "Sample"])
        tables.append(t)
        print(f"{label}: interpolated {', '.join(filled) if filled else 'none'}")
    return pd.concat(tables), inflation


def mark_events(ax, label=True):
    """Draw dashed lines at the shock dates."""
    for i, (name, d) in enumerate(helpers.BREAK_DATES.items()):
        ax.axvline(pd.Timestamp(d), color="gray", ls="--", lw=0.8)
        if label:
            y = 0.98 if i % 2 == 0 else 0.60
            ax.text(pd.Timestamp(d), y, f"{name} ", transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", ha="right", fontsize=8, color="gray")


def fig_subcategory_levels(prices_raw):
    """Plot the sub-category price indexes."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (sid, label) in zip(axes, SUBCATEGORIES.items()):
        s = prices_raw[sid].loc[helpers.FIGURE_START:helpers.SAMPLE_END].dropna()
        ax.plot(s.index, s, lw=1)
        mark_events(ax, label=False)
        ax.set_title(label)
        ax.set_ylabel("Index (1982–84 = 100)")
        ax.set_xlim(s.index.min(), s.index.max())
        ax.grid(alpha=0.3)
    fig.suptitle("CPI sub-category price indexes, monthly, seasonally adjusted")
    fig.tight_layout()
    return fig


def fig_subcategory_inflation(inflation):
    """Plot the sub-category inflation rates."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, (label, pi) in zip(axes, inflation.items()):
        pi = pi.loc[helpers.FIGURE_START:]
        ax.plot(pi.index, pi, lw=0.8)
        ax.set_xlim(pi.index.min(), pi.index.max())
        ax.axhline(0, color="black", lw=0.6)
        mark_events(ax, label=ax is axes[0])
        ax.set_title(label, fontsize=11)
        ax.set_ylabel("% per year")
        ax.grid(alpha=0.3)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(1))
    fig.suptitle(f"CPI sub-category inflation, annualized monthly log change, "
                 f"{helpers.FIGURE_START[:4]}–{helpers.SAMPLE_END[:4]}")
    fig.tight_layout()
    return fig


def unit_root_appendix(prices_raw):
    """ADF/KPSS p-values for every series (Table A1)."""
    rows = {}
    for sid, label in {**HEADLINE, **SUBCATEGORIES}.items():
        level, _ = helpers.prepare_series(prices_raw, sid)
        pi_train, _ = helpers.split(helpers.to_inflation(level))
        level_train = level.loc[helpers.SAMPLE_START:helpers.TRAIN_END]
        level_tests = helpers.unit_root_tests(np.log(level_train), "ct")
        inflation_tests = helpers.unit_root_tests(pi_train, "c")
        row = {"Log level ADF p": level_tests["ADF p"], "Log level KPSS p": level_tests["KPSS p"],
               "Inflation ADF p": inflation_tests["ADF p"], "Inflation KPSS p": inflation_tests["KPSS p"]}
        if DIFFERENCED.get(sid):
            change_tests = helpers.unit_root_tests(pi_train.diff().dropna(), "c")
            row.update({"Change ADF p": change_tests["ADF p"], "Change KPSS p": change_tests["KPSS p"]})
        rows[label] = row
    return pd.DataFrame(rows).T


def acf_pacf_counts(prices_raw):
    """Count significant ACF/PACF lags for every series (Table A2)."""
    rows = {}
    for sid, label in {**HEADLINE, **SUBCATEGORIES}.items():
        level, _ = helpers.prepare_series(prices_raw, sid)
        pi_train, _ = helpers.split(helpers.to_inflation(level))
        y = pi_train.diff().dropna() if DIFFERENCED.get(sid) else pi_train
        band = 1.96 / np.sqrt(len(y))
        acf_values = acf(y, nlags=ACF_LAGS)[1:]
        pacf_values = pacf(y, nlags=ACF_LAGS, method="ywm")[1:]
        acf_lags = [k + 1 for k, v in enumerate(acf_values) if abs(v) > band]
        pacf_lags = [k + 1 for k, v in enumerate(pacf_values) if abs(v) > band]
        rows[label] = {"Modeled series": "change in inflation" if DIFFERENCED.get(sid) else "inflation",
                       "Significant ACF lags": len(acf_lags), "ACF lags": ", ".join(map(str, acf_lags)),
                       "Significant PACF lags": len(pacf_lags), "PACF lags": ", ".join(map(str, pacf_lags))}
    return pd.DataFrame(rows).T


def main():
    """Print the tables and save the figures."""
    prices_raw = helpers.load_prices()
    helpers.save(unit_root_appendix(prices_raw), OUTPUT_DIR, "table_appendix_unit_roots")
    helpers.save(acf_pacf_counts(prices_raw), OUTPUT_DIR, "table_acf_pacf_counts")
    headline, _ = summary_table(prices_raw, HEADLINE)
    helpers.save(headline, OUTPUT_DIR, "table_summary_headline")
    subcats, subcat_inflation = summary_table(prices_raw, SUBCATEGORIES)
    helpers.save(subcats, OUTPUT_DIR, "table_summary_subcategories")
    helpers.save(fig_subcategory_levels(prices_raw), OUTPUT_DIR, "fig_subcategory_price_levels")
    helpers.save(fig_subcategory_inflation(subcat_inflation), OUTPUT_DIR, "fig_subcategory_inflation")
    print(f"Figures saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
