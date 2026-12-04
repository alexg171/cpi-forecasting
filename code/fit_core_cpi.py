"""Fit, test and forecast core CPI inflation.

Input: data/raw/fred_prices_raw.csv
Output: tables printed to the terminal; figures in output/core_cpi/
Run from the repository root: python code/fit_core_cpi.py
"""

import pandas as pd

import helpers

# Series to model
SERIES_ID = "CPILFESL"
LABEL = "Core CPI"
OUTPUT_DIR = helpers.ROOT / "output" / "core_cpi"

# Seasonal parts: none, seasonal MA, seasonal AR
NO_SEASONAL = (0, 0, 0, 0)
SEASONAL_MA = (0, 0, 1, 12)
SEASONAL_AR = (1, 0, 0, 12)

# Differencing: 0 = model inflation, 1 = model the change in inflation
DIFF_ORDER = 1

# Candidate models (from the ACF/PACF)
CANDIDATES = {
    "IMA(1,1)": ((0, DIFF_ORDER, 1), NO_SEASONAL),
    "ARIMA(1,1,1)": ((1, DIFF_ORDER, 1), NO_SEASONAL),
    "ARIMA(0,1,2)": ((0, DIFF_ORDER, 2), NO_SEASONAL),
    "ARIMA(1,1,1)xSMA(1)": ((1, DIFF_ORDER, 1), SEASONAL_MA),
    "ARIMA(4,1,1)": ((4, DIFF_ORDER, 1), NO_SEASONAL),
    "ARIMA(3,1,2)": ((3, DIFF_ORDER, 2), NO_SEASONAL),
    "ARIMA(2,1,3)": ((2, DIFF_ORDER, 3), NO_SEASONAL),
}

# Chosen model
SELECTED = "ARIMA(2,1,3)"

# One-month dummies for outliers at named events
PULSES = ["2020-03", "2020-04"]


def main():
    """Run every step for this series and print/save the results."""
    # Load data and build inflation
    prices_raw = helpers.load_prices()
    level, _ = helpers.prepare_series(prices_raw, SERIES_ID)
    pi = helpers.to_inflation(level)
    pi_train, _ = helpers.split(pi)
    level_train = level.loc[helpers.SAMPLE_START:helpers.TRAIN_END]

    # Step 1: price level and unit-root tests
    helpers.save(helpers.fig_raw_level(prices_raw, SERIES_ID, LABEL), OUTPUT_DIR, "step1_level")
    helpers.save(helpers.fig_acf_pacf(level_train, f"{LABEL}: price level, training set"), OUTPUT_DIR, "step1_level_acf")
    helpers.save(helpers.unit_root_table(level_train, ("ct", "c")), OUTPUT_DIR, "step1_unitroot_level")

    # Step 2: inflation and unit-root tests
    helpers.save(helpers.fig_inflation(pi_train, LABEL), OUTPUT_DIR, "step2_inflation")
    helpers.save(helpers.unit_root_table(pi_train, ("c", "ct")), OUTPUT_DIR, "step2_unitroot_inflation")
    y = pi_train if DIFF_ORDER == 0 else pi_train.diff().dropna()
    if DIFF_ORDER == 1:
        helpers.save(helpers.unit_root_table(y, ("c", "ct")), OUTPUT_DIR, "step2_unitroot_change")

    # Step 3: ACF and PACF
    modeled_name = "inflation" if DIFF_ORDER == 0 else "change in inflation"
    helpers.save(helpers.fig_acf_pacf(y, f"{LABEL}: {modeled_name}, training set", zero=False), OUTPUT_DIR, "step3_acf_pacf")

    # Step 4: estimate and compare candidates
    fits = helpers.fit_candidates(pi_train, CANDIDATES, PULSES)
    helpers.save(helpers.selection_table(fits, CANDIDATES), OUTPUT_DIR, "step4_selection")
    helpers.save(helpers.estimates_table(fits, CANDIDATES), OUTPUT_DIR, "step4_estimates")

    # Step 5: residual diagnostics of the chosen model
    order, seasonal = CANDIDATES[SELECTED]
    diag_table, roots = helpers.residual_diagnostics(fits[SELECTED], helpers.n_arma(order, seasonal))
    helpers.save(diag_table, OUTPUT_DIR, "step5_diagnostics")
    helpers.save(roots, OUTPUT_DIR, "step5_roots")

    # Step 6: breaks at the known shock dates
    helpers.save(helpers.known_breaks(pi, PULSES), OUTPUT_DIR, "step6_breaks_known")
    regimes, lr = helpers.covid_regimes(pi, order, seasonal, PULSES)
    helpers.save(regimes, OUTPUT_DIR, "step6_covid_regimes")
    helpers.save(pd.DataFrame([lr]), OUTPUT_DIR, "step6_lr_test", index=False)
    helpers.save(helpers.fig_regimes(pi, regimes, lr, LABEL, SELECTED), OUTPUT_DIR, "step6_covid_regimes")

    # Step 7: breaks at dates chosen by the data
    qlr, qlr_fig = helpers.qlr_test(pi, LABEL, pulse_dates=PULSES)
    helpers.save(qlr, OUTPUT_DIR, "step7_qlr")
    helpers.save(qlr_fig, OUTPUT_DIR, "step7_qlr")
    bp_by_m, bp_sequential, bp_choice, bp_regimes, bp_fig = helpers.bai_perron(pi, LABEL, pulse_dates=PULSES)
    helpers.save(bp_choice, OUTPUT_DIR, "step7_bai_perron_choice")
    helpers.save(bp_regimes, OUTPUT_DIR, "step7_bai_perron_regimes")
    helpers.save(bp_by_m, OUTPUT_DIR, "step7_bai_perron_by_m")
    helpers.save(bp_sequential, OUTPUT_DIR, "step7_bai_perron_sequential")
    helpers.save(bp_fig, OUTPUT_DIR, "step7_bai_perron")

    # Step 8: forecasts for the test period
    multi, one_step, covid_row, forecast_fig = helpers.forecast(pi, pi_train, order, seasonal, LABEL, PULSES)
    helpers.save(forecast_fig, OUTPUT_DIR, "step8_forecasts")
    helpers.save(pd.DataFrame([covid_row]), OUTPUT_DIR, "step8_covid_dummy", index=False)

    # Step 9: forecast accuracy and Diebold-Mariano tests
    accuracy, dm, coverage = helpers.evaluate_forecasts(pi, pi_train, multi, one_step, LABEL)
    helpers.save(accuracy, OUTPUT_DIR, "step9_accuracy")
    helpers.save(dm, OUTPUT_DIR, "step9_diebold_mariano")
    helpers.save(coverage, OUTPUT_DIR, "step9_interval_coverage")

    # Robustness: pulse dummies on/off, shutdown months dropped
    check, _ = helpers.pulse_check(pi, pi_train, order, seasonal)
    helpers.save(check, OUTPUT_DIR, "robust_pulses")
    helpers.save(helpers.shutdown_check(pi, PULSES), OUTPUT_DIR, "robust_shutdown")
    print(f"{LABEL}: figures saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
