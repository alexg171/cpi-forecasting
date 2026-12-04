"""Helper functions used by the fit scripts and summary_stats.py.

Sections:
  1. Settings
  2. Data
  3. Unit-root tests
  4. Fitting ARIMA models
  5. Model selection and residual diagnostics
  6. Break tests at the known shock dates
  7. Break tests at unknown dates (QLR, Bai-Perron)
  8. COVID regimes (LR test)
  9. Forecasts and forecast evaluation
  10. Robustness checks
  11. Figures
  12. Output
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss


# =============================================================================
# 1. Settings
# =============================================================================

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")   # tables use Δ; keeps Windows from failing when output is saved to a file

# Sample, training/test split and shock dates
SAMPLE_START, SAMPLE_END = "1985-01-01", "2026-08-01"
FIGURE_START = "2018-01-01"   # Figures 1-3 start here so the shock dates are visible
TRAIN_END, TEST_START = "2023-12-01", "2024-01-01"
BREAK_DATES = {
    "COVID-19": "2020-03-01",
    "2025 tariffs": "2025-04-01",
    "2026 Iran conflict": "2026-02-01",
}

ALPHA = 0.05   # 95% intervals
BURN = 13      # skip the first 13 residuals in diagnostics
HAC = {"cov_type": "HAC", "cov_kwds": {"maxlags": 12}}   # Newey-West errors, 12 lags
SPEC_LABELS = {"ct": "Constant + trend", "c": "Constant only"}

# Andrews (1993) critical values for QLR, 15% trimming (key = number of tested coefficients)
ANDREWS_CV = {
    1: {"10%": 7.12, "5%": 8.68, "1%": 12.16},
    2: {"10%": 10.00, "5%": 11.72, "1%": 15.56},
}

# Bai-Perron (2003) 5% critical values for the sequential test, sup-F(l+1 | l), l = 0..4
BP_SEQ_CV = {
    1: [8.58, 10.13, 11.14, 11.83, 12.25],
    2: [11.47, 12.95, 14.03, 14.85, 15.29],
}

# Named events allowed to get a one-month pulse dummy
EVENTS = {
    "2005-09": "Hurricane Katrina",
    "2008-10": "2008 financial crisis",
    "2008-11": "2008 financial crisis",
    "2008-12": "2008 financial crisis",
    "2020-03": "COVID lockdown",
    "2020-04": "COVID lockdown",
    "2020-05": "COVID lockdown",
    "2020-06": "COVID lockdown",
}


# =============================================================================
# 2. Data
# =============================================================================

def load_prices():
    """Load the raw FRED price indexes."""
    path = ROOT / "data" / "raw" / "fred_prices_raw.csv"
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def prepare_series(prices_raw, sid):
    """Cut one series to the sample and fill the missing October 2025 by log-linear interpolation."""
    start = pd.Timestamp(SAMPLE_START) - pd.DateOffset(months=1)   # one extra month for the first difference
    price = prices_raw[sid].loc[start:SAMPLE_END]
    missing = price.isna()
    price = np.exp(np.log(price).interpolate(method="linear", limit_area="inside"))
    filled = [f"{d:%Y-%m}" for d in price.index[missing & price.notna()]]
    return price.asfreq("MS"), filled


def to_inflation(level):
    """Annualized monthly inflation: 1200 * change in log price."""
    return (1200 * np.log(level).diff()).loc[SAMPLE_START:].asfreq("MS")


def split(y):
    """Split a series into training and test periods."""
    return y.loc[:TRAIN_END], y.loc[TEST_START:]


def pulses(index, dates):
    """One-month dummy columns for the given YYYY-MM dates (None if there are none)."""
    if not dates:
        return None
    columns = {f"pulse {d}": (index == pd.Timestamp(d + "-01")).astype(float) for d in dates}
    return pd.DataFrame(columns, index=index)


def pulse_months(res):
    """Months with residuals beyond 3 SD that fall in a named event."""
    resid = res.resid.iloc[BURN:]
    z = (resid - resid.mean()) / resid.std()
    return [f"{d:%Y-%m}" for d, v in z.items() if abs(v) > 3 and f"{d:%Y-%m}" in EVENTS]


# =============================================================================
# 3. Unit-root tests
# =============================================================================

def unit_root_tests(y, regression):
    """ADF and KPSS tests for one series ("c" = constant, "ct" = constant + trend)."""
    max_lag = int(12 * (len(y) / 100) ** 0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)   # KPSS p-values are bounded at 0.01 / 0.10
        warnings.simplefilter("ignore", FutureWarning)
        adf_stat, adf_p, adf_lags, *_ = adfuller(y, regression=regression, maxlag=max_lag, autolag="AIC")
        kpss_stat, kpss_p, kpss_lags, _ = kpss(y, regression=regression, nlags="auto")
    return {"ADF stat": adf_stat, "ADF p": adf_p, "ADF lags": adf_lags,
            "KPSS stat": kpss_stat, "KPSS p": kpss_p, "KPSS bandwidth": kpss_lags}


def unit_root_table(y, specs):
    """ADF/KPSS table, one row per deterministic spec."""
    table = pd.DataFrame({SPEC_LABELS[s]: unit_root_tests(y, s) for s in specs}).T
    table[["ADF lags", "KPSS bandwidth"]] = table[["ADF lags", "KPSS bandwidth"]].astype(int)
    return table.rename_axis("Deterministic spec")


# =============================================================================
# 4. Fitting ARIMA models
# =============================================================================

def ar_lags(order):
    """AR lags as a list: AR(2) -> [1, 2]; subset AR [2, 5] stays [2, 5]."""
    p = order[0]
    return list(p) if isinstance(p, (list, tuple)) else list(range(1, p + 1))


def n_arma(order, seasonal):
    """Number of AR and MA terms (degrees of freedom for Ljung-Box)."""
    return len(ar_lags(order)) + order[2] + seasonal[0] + seasonal[2]


def trend_for(order):
    """Constant if the series is not differenced, none if it is."""
    return "c" if order[1] == 0 else "n"


def ols_ar_start(y, order, seasonal, exog=None):
    """OLS starting values for pure AR models, used when the default fit fails."""
    is_pure_ar = not (order[2] or seasonal[0] or seasonal[2])
    lags = ar_lags(order)
    if not is_pure_ar or not lags:
        return None

    x = np.asarray(y, dtype=float)
    ex = None if exog is None else np.asarray(exog, dtype=float).reshape(len(x), -1)
    for _ in range(order[1]):   # difference d times
        x = np.diff(x)
        ex = None if ex is None else np.diff(ex, axis=0)

    # Regress x_t on a constant, the exog columns and the AR lags
    first, n = max(lags), len(x)
    columns = []
    if trend_for(order) == "c":
        columns.append(np.ones(n - first))
    if ex is not None:
        columns += [ex[first:, j] for j in range(ex.shape[1])]
    columns += [x[first - lag:n - lag] for lag in lags]
    X, target = np.column_stack(columns), x[first:]
    beta = np.linalg.lstsq(X, target, rcond=None)[0]
    return np.r_[beta, np.var(target - X @ beta)]   # coefficients, then sigma2


def fit(y, order, seasonal, exog=None):
    """Fit an ARIMA model; retry with other settings if it does not converge."""
    model = ARIMA(y, exog=exog, order=order, seasonal_order=seasonal, trend=trend_for(order))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            first = model.fit()
        except np.linalg.LinAlgError:
            first = None
        if first is None or first.llf == 0:   # failed fit: start from OLS values
            start = ols_ar_start(y, order, seasonal, exog)
            if start is None:
                raise RuntimeError(f"fit failed for order={order}, seasonal={seasonal}")
            first = model.fit(start_params=start)

        attempts = [first]
        if not first.mle_retvals.get("converged", True):
            attempts.append(model.fit(method_kwargs={"maxiter": 2000}))
            attempts.append(model.fit(method_kwargs={"method": "powell", "maxiter": 5000}))

    # Keep the converged fit with the highest log-likelihood
    converged = [r for r in attempts if r.mle_retvals.get("converged", True)]
    best = max(converged or attempts, key=lambda r: r.llf)
    best.converged = bool(converged)
    return best


def fit_candidates(pi_train, candidates, pulse_dates=()):
    """Fit every candidate model on the training data."""
    exog = pulses(pi_train.index, pulse_dates)
    return {name: fit(pi_train, order, seasonal, exog=exog)
            for name, (order, seasonal) in candidates.items()}


# =============================================================================
# 5. Model selection and residual diagnostics
# =============================================================================

def ljung_box(res, k, lags=(6, 12, 24)):
    """Ljung-Box statistics and p-values at the given lags (k = number of ARMA terms)."""
    return acorr_ljungbox(res.resid.iloc[BURN:], lags=list(lags), model_df=k)


def diagnostics(res, k):
    """Ljung-Box and Jarque-Bera p-values for one model."""
    lb = ljung_box(res, k)
    return {
        "Ljung-Box(6) p": lb.loc[6, "lb_pvalue"],
        "Ljung-Box(12) p": lb.loc[12, "lb_pvalue"],
        "Ljung-Box(24) p": lb.loc[24, "lb_pvalue"],
        "Jarque-Bera p": jarque_bera(res.resid.iloc[BURN:])[1],
    }


def selection_table(fits, candidates):
    """Information criteria and Ljung-Box p-values for all candidates."""
    rows = {}
    for name, res in fits.items():
        lb = ljung_box(res, n_arma(*candidates[name]), lags=(6, 24))
        rows[name] = {"Params": len(res.params), "AIC": res.aic, "BIC": res.bic, "HQIC": res.hqic,
                      "Ljung-Box(6) p": lb.loc[6, "lb_pvalue"], "Ljung-Box(24) p": lb.loc[24, "lb_pvalue"]}
    table = pd.DataFrame(rows).T
    for ic in ("AIC", "BIC", "HQIC"):
        table[f"Δ{ic}"] = table[ic] - table[ic].min()   # distance from the best model
    return table[["Params", "AIC", "BIC", "HQIC", "ΔAIC", "ΔBIC", "ΔHQIC", "Ljung-Box(6) p", "Ljung-Box(24) p"]]


def estimates_table(fits, candidates):
    """Coefficients (p-values), fit statistics and diagnostics for all candidates."""
    coefs = pd.DataFrame({name: {k: f"{b:.3f} ({res.pvalues[k]:.3f})" for k, b in res.params.items()}
                          for name, res in fits.items()})
    first = [k for k in ("const", "sigma2") if k in coefs.index]
    coefs = coefs.loc[first + [k for k in coefs.index if k not in first]]

    fit_stats = pd.DataFrame({name: {"Log-lik": res.llf, "AIC": res.aic, "BIC": res.bic, "HQIC": res.hqic}
                              for name, res in fits.items()}).map("{:.1f}".format)
    diags = pd.DataFrame({name: diagnostics(res, n_arma(*candidates[name]))
                          for name, res in fits.items()}).map("{:.3f}".format)

    blocks = {"Coefficients": coefs, "Fit": fit_stats, "Residual diagnostics (p)": diags}
    return pd.concat(blocks, names=["Block", "Statistic"]).fillna("")


def residual_diagnostics(res, k):
    """Residual tests and AR/MA roots for the chosen model."""
    lb = ljung_box(res, k)
    jb_stat, jb_p, skew, kurt = jarque_bera(res.resid.iloc[BURN:])
    rows = [(f"Ljung-Box({lag})", "Serial correlation", lb.loc[lag, "lb_stat"], lb.loc[lag, "lb_pvalue"])
            for lag in (6, 12, 24)]
    rows.append(("Jarque-Bera", f"Normality (skew {skew:.2f}, kurtosis {kurt:.1f})", jb_stat, jb_p))
    tests = pd.DataFrame(rows, columns=["Test", "Checks", "Statistic", "p-value"]).set_index("Test")

    names = [f"AR root {i + 1}" for i in range(len(res.arroots))]
    names += [f"MA root {i + 1}" for i in range(len(res.maroots))]
    roots = pd.DataFrame({"Modulus": [*abs(res.arroots), *abs(res.maroots)]}, index=names)
    roots["Outside unit circle"] = roots["Modulus"] > 1   # stationary and invertible if all True
    return tests, roots


# =============================================================================
# 6. Break tests at the known shock dates
# =============================================================================
# All break tests use an AR(1): inflation on a constant and last month's inflation.

def ar1_data(pi):
    """Inflation and its first lag."""
    return pd.DataFrame({"pi": pi, "pi_lag": pi.shift(1)}).dropna()


def break_design(reg, date, pulse_dates=()):
    """AR(1) regressors plus a break dummy (after = 1 from the date on) and its interaction."""
    after = (reg.index >= date).astype(float)
    X = pd.DataFrame({"const": 1.0, "pi_lag": reg["pi_lag"],
                      "D": after, "D_x_lag": after * reg["pi_lag"]}, index=reg.index)
    P = pulses(reg.index, pulse_dates)
    if P is not None:
        X = pd.concat([X, P], axis=1)
    pulse_cols = [] if P is None else list(P.columns)
    return after, X, pulse_cols


def variance_f_test(pre, post):
    """Two-sided F test of equal variances (ratio = post / pre)."""
    ratio = post.var() / pre.var()
    df_post, df_pre = len(post) - 1, len(pre) - 1
    p = 2 * min(stats.f.cdf(ratio, df_post, df_pre), stats.f.sf(ratio, df_post, df_pre))
    return ratio, p


def known_breaks(pi_full, pulse_dates=()):
    """Mean, persistence, Chow and variance tests at each known shock date."""
    reg = ar1_data(pi_full)
    out = {}
    for name, date in BREAK_DATES.items():
        after, X, pulse_cols = break_design(reg, date, pulse_dates)

        # Mean shift: inflation on a constant and the break dummy
        mean_fit = sm.OLS(reg["pi"], X[["const", "D"] + pulse_cols]).fit(**HAC)

        # Persistence and Chow: full AR(1) with dummy and interaction
        chow_fit = sm.OLS(reg["pi"], X).fit(**HAC)
        chow = chow_fit.wald_test("D = 0, D_x_lag = 0", scalar=True)

        # Variance: AR(1) residuals before vs. after (pulse months left out)
        resid = sm.OLS(reg["pi"], X[["const", "pi_lag"] + pulse_cols]).fit().resid
        keep = (X[pulse_cols].sum(axis=1) == 0) if pulse_cols else pd.Series(True, index=reg.index)
        pre, post = resid[(after == 0) & keep], resid[(after == 1) & keep]
        ratio, f_p = variance_f_test(pre, post)

        out[name] = {
            "Months after": int(after.sum()),
            "Mean before": reg["pi"][after == 0].mean(),
            "Mean after": reg["pi"][after == 1].mean(),
            "Mean shift p": mean_fit.pvalues["D"],
            "AR(1) before": chow_fit.params["pi_lag"],
            "AR(1) after": chow_fit.params["pi_lag"] + chow_fit.params["D_x_lag"],
            "Persistence change p": chow_fit.pvalues["D_x_lag"],
            "Chow p": chow.pvalue,
            "Variance ratio": ratio,
            "Variance ratio p": f_p,
            "Brown-Forsythe p": stats.levene(pre, post, center="median").pvalue,
        }
    return pd.DataFrame(out).T.astype({"Months after": int})


# =============================================================================
# 7. Break tests at unknown dates (QLR, Bai-Perron)
# =============================================================================

QLR_TESTS = {"Mean shift": 1, "Chow (mean + persistence)": 2}   # test name -> coefficients tested


def qlr_test(pi_full, label, trim=0.15, pulse_dates=()):
    """QLR test: run the break test at every date and keep the largest statistic."""
    reg = ar1_data(pi_full)
    n = len(reg)
    dates = reg.index[int(trim * n):int((1 - trim) * n)]

    rows = []
    for d in dates:
        _, X, pulse_cols = break_design(reg, d, pulse_dates)
        mean_wald = sm.OLS(reg["pi"], X[["const", "D"] + pulse_cols]).fit(**HAC).tvalues["D"] ** 2
        chow_wald = sm.OLS(reg["pi"], X).fit(**HAC).wald_test("D = 0, D_x_lag = 0", scalar=True).statistic
        rows.append((mean_wald, chow_wald))
    path = pd.DataFrame(rows, index=dates, columns=list(QLR_TESTS))

    table = {}
    for name, q in QLR_TESTS.items():
        cv = ANDREWS_CV[q]
        table[name] = {"sup-Wald": path[name].max(), "Break date": f"{path[name].idxmax():%Y-%m}",
                       **{f"CV {level}": v for level, v in cv.items()},
                       "Significant at 5%": path[name].max() > cv["5%"]}
    return pd.DataFrame(table).T, fig_qlr(path, label)


def segment_ssr(y, x, min_len):
    """SSR of an AR(1) fitted on every segment [i, j) of at least min_len months."""
    n = len(y)
    ssr = np.full((n + 1, n + 1), np.inf)
    for i in range(n - min_len + 1):
        yy, xx = y[i:], x[i:]
        m = np.arange(1, n - i + 1)                          # segment lengths
        sx, sy = np.cumsum(xx), np.cumsum(yy)
        sxx, sxy, syy = np.cumsum(xx * xx), np.cumsum(xx * yy), np.cumsum(yy * yy)
        with np.errstate(divide="ignore", invalid="ignore"):
            explained = (sxx * sy ** 2 - 2 * sx * sy * sxy + m * sxy ** 2) / (m * sxx - sx ** 2)
        ok = m >= min_len
        ssr[i, i + m[ok]] = (syy - explained)[ok]
    return ssr


def best_breaks(ssr, n, min_len, m):
    """Break dates that minimize total SSR for m breaks (dynamic programming)."""
    cost, choice = [ssr[0].copy()], []
    for k in range(1, m + 1):
        c, a = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=int)
        for j in range((k + 1) * min_len, n + 1):
            candidates = cost[k - 1][k * min_len:j - min_len + 1] + ssr[k * min_len:j - min_len + 1, j]
            a[j] = k * min_len + int(np.argmin(candidates))
            c[j] = candidates.min()
        cost.append(c)
        choice.append(a)

    # Walk back from the end to recover the break dates
    breaks, j = [], n
    for k in range(m, 0, -1):
        j = choice[k - 1][j]
        breaks.insert(0, j)
    return cost[m][n], breaks


def bai_perron(pi_full, label, max_breaks=5, trim=0.15, pulse_dates=()):
    """Bai-Perron test for up to five breaks at unknown dates."""
    # Remove the pulse months' effect first, so outliers do not create breaks
    if pulse_dates:
        reg0 = ar1_data(pi_full)
        P = pulses(reg0.index, pulse_dates)
        coefs = sm.OLS(reg0["pi"], pd.concat([sm.add_constant(reg0["pi_lag"]), P], axis=1)).fit().params
        pi_full = pi_full - (P @ coefs[P.columns]).reindex(pi_full.index, fill_value=0.0)

    reg = ar1_data(pi_full)
    y, x, idx = reg["pi"].to_numpy(), reg["pi_lag"].to_numpy(), reg.index
    n, q = len(y), 2                                  # q = coefficients per regime (constant, AR)
    min_len = int(np.ceil(trim * n))
    max_breaks = min(max_breaks, n // min_len - 1)
    ssr = segment_ssr(y, x, min_len)
    best = {m: best_breaks(ssr, n, min_len, m) for m in range(max_breaks + 1)}

    # Information criteria for each number of breaks
    rows = {}
    for m, (total_ssr, breaks) in best.items():
        n_params = (m + 1) * q + m
        rows[m] = {"SSR": total_ssr,
                   "BIC": n * np.log(total_ssr / n) + n_params * np.log(n),
                   "LWZ": n * np.log(total_ssr / (n - n_params)) + n_params * 0.299 * np.log(n) ** 2.1,
                   "Break dates": ", ".join(f"{idx[k]:%Y-%m}" for k in breaks) or "none"}
    by_m = pd.DataFrame(rows).T.rename_axis("Breaks (m)")
    m_bic = int(by_m["BIC"].astype(float).idxmin())
    m_lwz = int(by_m["LWZ"].astype(float).idxmin())

    # Sequential test: add one break at a time while sup-F(l+1 | l) is significant
    seq, m_seq = [], 0
    for l in range(max_breaks):
        ssr_l, breaks_l = best[l]
        edges = [0, *breaks_l, n]
        best_gain = min(ssr[a, k] + ssr[k, e] - ssr[a, e]
                        for a, e in zip(edges[:-1], edges[1:])
                        for k in range(a + min_len, e - min_len + 1))
        ssr_new = ssr_l + best_gain
        f = (ssr_l - ssr_new) / (ssr_new / (n - (l + 2) * q - (l + 1)))
        cv = BP_SEQ_CV[q][l]
        seq.append({"Test": f"sup-F({l + 1} | {l})", "F": f, "CV 5%": cv, "Reject": f > cv})
        if f <= cv:
            break
        m_seq = l + 1
    seq = pd.DataFrame(seq).set_index("Test")

    # Mean and AR(1) in each regime of the sequential choice
    edges = [0, *best[m_seq][1], n]
    regimes = {}
    for a, e in zip(edges[:-1], edges[1:]):
        r = sm.OLS(y[a:e], sm.add_constant(x[a:e])).fit()
        regimes[f"{idx[a]:%Y-%m} to {idx[e - 1]:%Y-%m}"] = {
            "Months": e - a, "Mean": y[a:e].mean(), "AR(1)": r.params[1], "Residual SD": np.sqrt(r.scale)}
    regimes = pd.DataFrame(regimes).T.astype({"Months": int}).rename_axis("Regime")

    choice = pd.DataFrame({"Breaks": [m_bic, m_lwz, m_seq],
                           "Break dates": [by_m.loc[m, "Break dates"] for m in (m_bic, m_lwz, m_seq)]},
                          index=pd.Index(["BIC", "LWZ", "Sequential sup-F (5%)"], name="Criterion"))

    fig = fig_bai_perron(reg.index, y, idx, edges, best[m_seq][1], m_seq, label)
    return by_m, seq, choice, regimes, fig


# =============================================================================
# 8. COVID regimes (LR test)
# =============================================================================

def covid_regimes(pi_full, order, seasonal, pulse_dates=()):
    """Fit the chosen model before and after COVID and run an LR test."""
    covid = BREAK_DATES["COVID-19"]
    pre_end = pd.Timestamp(covid) - pd.DateOffset(months=1)
    samples = {"Full sample": pi_full, "Pre-COVID": pi_full.loc[:pre_end], "Post-COVID": pi_full.loc[covid:]}

    fits = {}
    for name, y in samples.items():
        inside = [d for d in pulse_dates if y.index[0] <= pd.Timestamp(d + "-01") <= y.index[-1]]
        fits[name] = fit(y, order, seasonal, exog=pulses(y.index, inside))

    table = pd.DataFrame({
        name: {"Start": f"{samples[name].index[0]:%Y-%m}", "Months": int(res.nobs),
               "Converged": res.converged, "Log-lik": round(res.llf, 1),
               **{k: round(v, 3) for k, v in res.params.items()}}
        for name, res in fits.items()}).T

    # LR = 2 * (separate models - one model); df = model coefficients, pulses excluded
    df = len([p for p in fits["Full sample"].params.index if not p.startswith("pulse")])
    lr = 2 * (fits["Pre-COVID"].llf + fits["Post-COVID"].llf - fits["Full sample"].llf)
    return table, {"LR": lr, "df": df, "p": stats.chi2.sf(lr, df)}


# =============================================================================
# 9. Forecasts and forecast evaluation
# =============================================================================

def forecast(pi_full, pi_train, order, seasonal, label, pulse_dates=()):
    """Multi-step and one-step forecasts, with and without a COVID dummy."""
    covid_dummy = pd.Series((pi_full.index >= BREAK_DATES["COVID-19"]).astype(float),
                            index=pi_full.index, name="COVID")
    pulse_full = pulses(pi_full.index, pulse_dates)
    covid_full = covid_dummy.to_frame() if pulse_full is None else pd.concat([pulse_full, covid_dummy], axis=1)

    # name -> (model fitted on training data, exog for the whole sample)
    models = {
        "Selected": (fit(pi_train, order, seasonal,
                         exog=None if pulse_full is None else pulse_full.loc[:TRAIN_END]), pulse_full),
        "Selected + COVID": (fit(pi_train, order, seasonal, exog=covid_full.loc[:TRAIN_END]), covid_full),
    }

    steps = len(pi_full.loc[TEST_START:])
    multi, one_step = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (res, exog) in models.items():
            exog_test = None if exog is None else exog.loc[TEST_START:]
            # Multi-step: all test months forecast from December 2023
            multi[name] = res.get_forecast(steps=steps, exog=exog_test).summary_frame(alpha=ALPHA)
            # One-step: each month forecast with data through the month before, same coefficients
            one_step[name] = (res.apply(pi_full, exog=exog, refit=False)
                              .get_prediction(start=TEST_START).summary_frame(alpha=ALPHA))

    covid_fit = models["Selected + COVID"][0]
    covid_row = {"COVID dummy": covid_fit.params["COVID"], "p-value": covid_fit.pvalues["COVID"]}
    return multi, one_step, covid_row, fig_forecasts(pi_full, multi, one_step, label)


def diebold_mariano(e_other, e_base, h=1):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction."""
    d = e_other ** 2 - e_base ** 2            # loss differential (squared errors)
    T = len(d)
    dm = d.mean() / np.sqrt(d.var(ddof=0) / T)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return {"Mean loss diff": d.mean(), "DM (HLN)": hln, "p-value": 2 * stats.t.sf(abs(hln), T - 1)}


def evaluate_forecasts(pi_full, pi_train, multi, one_step, label):
    """Forecast accuracy, Diebold-Mariano tests and interval coverage."""
    actual = pi_full.loc[TEST_START:]
    forecasts = pd.DataFrame({
        "Selected, one-step": one_step["Selected"]["mean"],
        "Selected + COVID, one-step": one_step["Selected + COVID"]["mean"],
        "Selected, multi-step": multi["Selected"]["mean"],
        "Selected + COVID, multi-step": multi["Selected + COVID"]["mean"],
        "Random walk": pi_full.shift(1).loc[TEST_START:],
        "Historical mean": pd.Series(pi_train.mean(), index=actual.index),
    })
    errors = forecasts.rsub(actual, axis=0)   # actual - forecast

    def rmse(e):
        return np.sqrt((e ** 2).mean())

    naive_mae = pi_train.diff().abs().mean()   # MASE scale: in-sample random-walk MAE
    rw_rmse = rmse(errors["Random walk"])
    accuracy = pd.DataFrame({
        name: {"ME": e.mean(), "MAE": e.abs().mean(), "RMSE": rmse(e),
               "RMSE / RW": rmse(e) / rw_rmse, "MASE": e.abs().mean() / naive_mae}
        for name, e in errors.items()}).T

    base = "Selected, one-step"
    dm = pd.DataFrame({name: diebold_mariano(errors[name], errors[base])
                       for name in errors if name != base}).T

    coverage = {}
    for kind, fcs in (("one-step", one_step), ("multi-step", multi)):
        for name, f in fcs.items():
            inside = (actual >= f["mean_ci_lower"]) & (actual <= f["mean_ci_upper"])
            coverage[f"{name}, {kind}"] = {"95% coverage": inside.mean(),
                                           "Average width": (f["mean_ci_upper"] - f["mean_ci_lower"]).mean()}
    return accuracy, dm, pd.DataFrame(coverage).T


# =============================================================================
# 10. Robustness checks
# =============================================================================

def pulse_check(pi_full, pi_train, order, seasonal):
    """Compare the model with and without pulse dummies."""
    months = pulse_months(fit(pi_train, order, seasonal))
    versions = [("Without pulses", [])]
    if months:
        versions.append((f"With pulses {', '.join(months)}", months))

    rows = {}
    for tag, dates in versions:
        res = fit(pi_train, order, seasonal, exog=pulses(pi_train.index, dates))
        diag = diagnostics(res, n_arma(order, seasonal))
        pred = (res.apply(pi_full, exog=pulses(pi_full.index, dates), refit=False)
                .get_prediction(start=TEST_START).predicted_mean)
        rows[tag] = {"BIC": res.bic,
                     "Ljung-Box(6) p": diag["Ljung-Box(6) p"],
                     "Ljung-Box(12) p": diag["Ljung-Box(12) p"],
                     "Ljung-Box(24) p": diag["Ljung-Box(24) p"],
                     "Kurtosis": jarque_bera(res.resid.iloc[BURN:])[3],
                     "Hold-out RMSE (one-step)": float(np.sqrt(((pi_full.loc[TEST_START:] - pred) ** 2).mean()))}
    return pd.DataFrame(rows).T, months


def shutdown_check(pi_full, pulse_dates=()):
    """Tariff persistence test with and without Oct-Dec 2025 (shutdown months)."""
    reg = ar1_data(pi_full)
    shutdown = pd.to_datetime(["2025-10-01", "2025-11-01", "2025-12-01"])
    rows = {}
    for tag, r in (("All months", reg), ("Dropping Oct-Dec 2025", reg[~reg.index.isin(shutdown)])):
        _, X, _ = break_design(r, BREAK_DATES["2025 tariffs"], pulse_dates)
        res = sm.OLS(r["pi"], X).fit(**HAC)
        rows[tag] = {"AR(1) before": res.params["pi_lag"],
                     "AR(1) after": res.params["pi_lag"] + res.params["D_x_lag"],
                     "Persistence change p": res.pvalues["D_x_lag"]}
    return pd.DataFrame(rows).T


# =============================================================================
# 11. Figures
# =============================================================================

def fig_raw_level(prices_raw, sid, label):
    """Plot the raw price index."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(prices_raw.index, prices_raw[sid], lw=1.2)
    s = prices_raw[sid].dropna()
    ax.set_xlim(s.index.min(), s.index.max())
    ax.set_title(f"{label} ({sid}), seasonally adjusted index level")
    ax.set_ylabel("Index")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_acf_pacf(y, title, zero=True):
    """Plot the ACF and PACF side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(y, lags=36, zero=zero, ax=axes[0], title="ACF")
    plot_pacf(y, lags=36, zero=zero, ax=axes[1], method="ywm", title="PACF")
    for ax in axes:
        for lag in (12, 24, 36):
            ax.axvline(lag, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Lag (months)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fig_inflation(pi_train, label):
    """Plot training-period inflation with its mean."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pi_train.index, pi_train, lw=0.9)
    ax.axhline(pi_train.mean(), color="gray", ls="--", lw=0.8, label=f"Mean = {pi_train.mean():.2f}%")
    ax.set_title(f"{label} inflation, annualized monthly log difference (training set)")
    ax.set_ylabel("% per year")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_qlr(path, label):
    """Plot the QLR Wald statistic at every candidate break date."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, (name, q) in zip(axes, QLR_TESTS.items()):
        ax.plot(path.index, path[name], lw=1)
        ax.axhline(ANDREWS_CV[q]["5%"], color="red", ls="--", lw=0.8, label="Andrews 5% critical value")
        ax.axvline(pd.Timestamp(BREAK_DATES["COVID-19"]), color="gray", ls=":", lw=0.8, label="COVID-19")
        ax.set_title(f"{label}: QLR, HAC Wald statistic by candidate break date ({name})")
        ax.set_ylabel("Wald statistic")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_bai_perron(dates, y, idx, edges, breaks, n_breaks, label):
    """Plot inflation with the Bai-Perron regime means."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, y, lw=0.7, color="C0", alpha=0.7, label="Inflation")
    for i, (a, e) in enumerate(zip(edges[:-1], edges[1:])):
        ax.hlines(y[a:e].mean(), idx[a], idx[e - 1], color="C3", lw=2, label="Regime mean" if i == 0 else None)
    for k in breaks:
        ax.axvline(idx[k], color="C3", ls="--", lw=0.8)
    ax.set_title(f"{label}: Bai-Perron regimes ({n_breaks} break{'s' * (n_breaks != 1)}, sequential test)")
    ax.set_ylabel("% per year")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_forecasts(pi_full, multi, one_step, label):
    """Plot multi-step and one-step forecasts with 95% intervals."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, sharey=True)
    recent = pi_full.loc["2022-01":]
    for ax, (title, fcs) in zip(axes, (("Multi-step from 2023-12", multi), ("One-step-ahead", one_step))):
        ax.plot(recent.index, recent, color="black", lw=1.2, label="Actual")
        for (name, f), color in zip(fcs.items(), ("C0", "C1")):
            ax.plot(f.index, f["mean"], color=color, lw=1.2, label=name)
            ax.fill_between(f.index, f["mean_ci_lower"], f["mean_ci_upper"], color=color, alpha=0.12)
        ax.axvline(pd.Timestamp(TEST_START), color="gray", ls="--", lw=0.8)
        for name in ("2025 tariffs", "2026 Iran conflict"):
            ax.axvline(pd.Timestamp(BREAK_DATES[name]), color="gray", ls=":", lw=0.8)
        ax.set_title(f"{label}: {title} forecasts, 95% intervals")
        ax.set_ylabel("% per year (annualized)")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_regimes(pi_full, regimes, lr, label, model_name):
    """Plot the pre/post-COVID models against the full-sample model."""
    covid = pd.Timestamp(BREAK_DATES["COVID-19"])
    r = regimes.drop(columns=["Start", "Converged"]).apply(pd.to_numeric)
    periods = {"Full sample": (pi_full.index[0], pi_full.index[-1]),
               "Pre-COVID": (pi_full.index[0], covid - pd.DateOffset(months=1)),
               "Post-COVID": (covid, pi_full.index[-1])}
    colors = {"Full sample": "gray", "Pre-COVID": "C0", "Post-COVID": "C3"}
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 2]})

    # Top: inflation with each sample's mean and +/- 1 SD band
    top.plot(pi_full.index, pi_full, color="black", lw=0.6, alpha=0.6, label="Inflation")
    for name, (a, b) in periods.items():
        mean = r.loc[name, "const"] if "const" in r else 0.0
        sd = r.loc[name, "sigma2"] ** 0.5
        top.hlines(mean, a, b, color=colors[name], lw=2, ls="--" if name == "Full sample" else "-",
                   label=f"{name}: mean {mean:.2f}, SD {sd:.1f}")
        if name != "Full sample":
            top.fill_between(pi_full.loc[a:b].index, mean - sd, mean + sd, color=colors[name], alpha=0.12)
    top.axvline(covid, color="gray", ls=":", lw=1)
    top.set_title(f"{label}: {model_name}, one model for the full sample vs. separate pre / post COVID\n"
                  f"LR = {lr['LR']:.2f}, df = {lr['df']}, p = {lr['p']:.3f}; band = mean +/- 1 SD of shocks")
    top.set_ylabel("% per year (annualized)")
    top.set_xlim(pi_full.index[0], pi_full.index[-1])
    top.legend(frameon=False, fontsize=8, loc="upper left")
    top.grid(alpha=0.3)

    # Bottom: AR and MA coefficients by sample
    coefs = [c for c in r.columns if c.startswith(("ar", "ma"))]
    for k, name in enumerate(periods):
        positions = [j + (k - 1) * 0.25 for j in range(len(coefs))]
        bottom.bar(positions, r.loc[name, coefs], 0.25, color=colors[name], label=name)
    bottom.axhline(0, color="black", lw=0.8)
    bottom.set_xticks(range(len(coefs)), coefs)
    bottom.set_ylabel("Coefficient")
    bottom.set_title("AR and MA coefficients by sample")
    bottom.legend(frameon=False, fontsize=8)
    bottom.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


# =============================================================================
# 12. Output
# =============================================================================

def save(obj, outdir, name, index=True):
    """Save a figure as PNG, or save a table as CSV and print it to the terminal."""
    outdir.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, plt.Figure):
        obj.savefig(outdir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(obj)
        return
    pd.DataFrame(obj).to_csv(outdir / f"{name}.csv", index=index, encoding="utf-8")
    print(f"\n=== {outdir.name} / {name} " + "=" * max(0, 60 - len(name)))
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.max_colwidth", 40, "display.float_format", "{:.3f}".format):
        print(pd.DataFrame(obj).to_string(index=index))
