import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, CFG
import numpy as np, pandas as pd, statsmodels.api as sm
T0 = pd.Period(CFG['its']['intervention'], 'M'); P0 = pd.Period(CFG['its']['pre_start'], 'M')
def load():
    return pd.read_parquet(os.path.join(ROOT, 'data/processed/abstracts_scored.parquet'))
def monthly(df, col, end=None, start=None):
    end = end or CFG['its']['primary_end']
    g = df.groupby('ym')[col].mean()
    idx = pd.period_range(start or CFG['its']['pre_start'], end, freq='M')
    g.index = pd.PeriodIndex(g.index, freq='M'); g = g.reindex(idx)
    return g
def its(y, break_at=T0, lags=None, cf_window=('2025-01', '2026-09'), excl=None, pre_end=None):
    lags = lags or CFG['its']['newey_west_lags']
    y = y.dropna()
    if excl is not None: y = y[~y.index.isin(excl)]
    if pre_end is not None: y = y[(y.index <= pre_end) | (y.index >= break_at)]
    t = np.array([(p - P0).n for p in y.index], float); t0 = (break_at - P0).n
    post = (t >= t0).astype(float); sl = (t - t0) * post
    moy = pd.get_dummies(pd.Series([p.month for p in y.index], index=y.index), drop_first=True).astype(float)
    X = pd.concat([pd.DataFrame({'const': 1.0, 't': t, 'post': post, 'post_slope': sl}, index=y.index), moy], axis=1)
    m = sm.OLS(y.values, X.values).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    names = list(X.columns); b = pd.Series(m.params, names); se = pd.Series(m.bse, names)
    # counterfactual contrast over window
    w = [p for p in y.index if pd.Period(cf_window[0], 'M') <= p <= pd.Period(cf_window[1], 'M')]
    L = np.zeros(len(names)); 
    for p in w:
        tt = (p - P0).n; L[names.index('post')] += 1; L[names.index('post_slope')] += (tt - t0)
    L /= len(w)
    est = float(L @ m.params); sev = float(np.sqrt(L @ m.cov_params() @ L))
    # counterfactual mean (no post terms)
    Xcf = X.loc[[pd.Period(p, 'M') for p in w]].copy(); Xcf['post'] = 0.0; Xcf['post_slope'] = 0.0
    cf = float((Xcf.values @ m.params).mean())
    # joint Wald of post terms
    R = np.zeros((2, len(names))); R[0, names.index('post')] = 1; R[1, names.index('post_slope')] = 1
    wt = m.wald_test(R, scalar=True)
    return dict(n_months=len(y), b_post=b['post'], b_post_lo=b['post'] - 1.96 * se['post'], b_post_hi=b['post'] + 1.96 * se['post'],
        b_slope=b['post_slope'], b_slope_lo=b['post_slope'] - 1.96 * se['post_slope'], b_slope_hi=b['post_slope'] + 1.96 * se['post_slope'],
        p_post=m.pvalues[names.index('post')], p_slope=m.pvalues[names.index('post_slope')], p_joint=float(wt.pvalue),
        pre_slope=b['t'], excess=est, excess_lo=est - 1.96 * sev, excess_hi=est + 1.96 * sev, p_excess=float(2 * (1 - __import__('scipy').stats.norm.cdf(abs(est / sev)))),
        cf_mean=cf, excess_pct=100 * est / cf if cf else np.nan, excess_pct_lo=100 * (est - 1.96 * sev) / cf if cf else np.nan, excess_pct_hi=100 * (est + 1.96 * sev) / cf if cf else np.nan,
        obs_mean=float(y.loc[w].mean()), fitted=m.fittedvalues, X=X, y=y, params=m.params, names=names, cf_path=None)
