import os, sys, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings('ignore')
df = load()
df = df[df.ym <= CFG['its']['primary_end']].copy()
df['tm'] = np.array([(pd.Period(x, 'M') - P0).n for x in df.ym]) / 12.0
t0 = (T0 - P0).n / 12.0
df['post_sl'] = (df.tm - t0) * df.post
df['logw'] = np.log(df.n_tok)
df['ev'] = df.evidence_level.map({1: 'SRMA', 2: 'RCT', 3: 'OtherClin', 4: 'CaseOther', 5: 'CaseOther'})
df['log_auth'] = np.log1p(df.n_authors)
topic = 'topic' if 'topic' in df.columns else None
def fit(df, y, extra='', fe_topic=True, ycol_alpha=None):
    f = f'{y} ~ tm + post + post_sl + C(journal_ta) + C(ev, Treatment("OtherClin")) + structured + log_auth' + (' + C(topic)' if (fe_topic and topic) else '') + extra
    p = smf.glm(f, df, family=sm.families.Poisson(), offset=df.logw).fit()
    mu = p.mu; a = max(((df[y] - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-4)  # NB2 moment alpha
    m = smf.glm(f, df, family=sm.families.NegativeBinomial(alpha=a), offset=df.logw).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(df.journal_ta)[0]})
    return m, a
def window_irr(m, groups, t_pts, level_terms):
    """log-IRR averaged over window; level_terms: (post_term_name, slope_term_name) for a stratum"""
    names = list(m.params.index); L = np.zeros(len(names))
    for pn, sn in level_terms:
        if pn: L[names.index(pn)] += 1
        if sn: L[names.index(sn)] += np.mean(t_pts)
    return L
res = []
t_win = np.array([((pd.Period(x, 'M') - T0).n) / 12.0 for x in pd.period_range('2025-01', '2026-09', freq='M').astype(str)])
# Model B primary
m, a = fit(df, 'hype_filt')
nm = list(m.params.index)
Lw = np.zeros(len(nm)); Lw[nm.index('post')] = 1; Lw[nm.index('post_sl')] = t_win.mean()
est = Lw @ m.params; se = np.sqrt(Lw @ m.cov_params().values @ Lw)
Rj = np.zeros((2, len(nm))); Rj[0, nm.index('post')] = 1; Rj[1, nm.index('post_sl')] = 1
pj = float(m.wald_test(Rj, scalar=True).pvalue)
res.append(dict(model='B primary', term='IRR averaged 2025-01 to 2026-09 vs pre-trend', irr=np.exp(est), lo=np.exp(est - 1.96 * se), hi=np.exp(est + 1.96 * se), p=pj, note=f'alpha={a:.3f}'))
for t in ['post', 'post_sl', 'tm']:
    res.append(dict(model='B primary', term=t, irr=np.exp(m.params[t]), lo=np.exp(m.conf_int().loc[t, 0]), hi=np.exp(m.conf_int().loc[t, 1]), p=m.pvalues[t], note='per year for tm and post_sl'))
# H4: post x evidence
f4 = ' + post:C(ev, Treatment("OtherClin")) + post_sl:C(ev, Treatment("OtherClin"))'
m4, a4 = fit(df, 'hype_filt', extra=f4); n4 = list(m4.params.index)
inter = [n for n in n4 if (n.startswith('post:C(ev') or n.startswith('post_sl:C(ev'))]
R = np.zeros((len(inter), len(n4)))
for i, n in enumerate(inter): R[i, n4.index(n)] = 1
p4 = float(m4.wald_test(R, scalar=True).pvalue)
strata = {}
for lev in ['OtherClin', 'RCT', 'SRMA', 'CaseOther']:
    L = np.zeros(len(n4)); L[n4.index('post')] = 1; L[n4.index('post_sl')] = t_win.mean()
    if lev != 'OtherClin':
        pn = [n for n in n4 if n.startswith('post:C(ev') and lev in n][0]; sn = [n for n in n4 if n.startswith('post_sl:C(ev') and lev in n][0]
        L[n4.index(pn)] = 1; L[n4.index(sn)] = t_win.mean()
    e = L @ m4.params; s = np.sqrt(L @ m4.cov_params().values @ L)
    res.append(dict(model='H4 evidence level', term=lev, irr=np.exp(e), lo=np.exp(e - 1.96 * s), hi=np.exp(e + 1.96 * s), p=p4, note='IRR 2025-01 to 2026-09 vs pre-trend; p = joint interaction Wald'))
# H5: post x country group
d5 = df[df.country_group != 'Unknown'].copy()
f5 = ' + post:C(country_group, Treatment("English-dominant")) + post_sl:C(country_group, Treatment("English-dominant"))'
m5, a5 = fit(d5, 'hype_filt', extra=f5); n5 = list(m5.params.index)
inter5 = [n for n in n5 if 'country_group' in n and (n.startswith('post:') or n.startswith('post_sl:'))]
R = np.zeros((len(inter5), len(n5)))
for i, n in enumerate(inter5): R[i, n5.index(n)] = 1
p5 = float(m5.wald_test(R, scalar=True).pvalue)
for g in ['English-dominant', 'Other']:
    L = np.zeros(len(n5)); L[n5.index('post')] = 1; L[n5.index('post_sl')] = t_win.mean()
    if g == 'Other':
        pn = [n for n in n5 if n.startswith('post:C(country') ][0]; sn = [n for n in n5 if n.startswith('post_sl:C(country')][0]
        L[n5.index(pn)] = 1; L[n5.index(sn)] = t_win.mean()
    e = L @ m5.params; s = np.sqrt(L @ m5.cov_params().values @ L)
    res.append(dict(model='H5 country group', term=g, irr=np.exp(e), lo=np.exp(e - 1.96 * s), hi=np.exp(e + 1.96 * s), p=p5, note=f'IRR 2025-01 to 2026-09 vs pre-trend; n={len(d5)}; p = joint interaction Wald'))
# Secondary count outcomes in Model B: boosters, hedges, any_llm (as count of markers)
for y in ['boost', 'hedge', 'llm_hi', 'hype_raw']:
    mm, aa = fit(df, y); nn = list(mm.params.index)
    L = np.zeros(len(nn)); L[nn.index('post')] = 1; L[nn.index('post_sl')] = t_win.mean()
    e = L @ mm.params; s = np.sqrt(L @ mm.cov_params().values @ L)
    R = np.zeros((2, len(nn))); R[0, nn.index('post')] = 1; R[1, nn.index('post_sl')] = 1
    res.append(dict(model='B secondary', term=y, irr=np.exp(e), lo=np.exp(e - 1.96 * s), hi=np.exp(e + 1.96 * s), p=float(mm.wald_test(R, scalar=True).pvalue), note=f'alpha={aa:.3f}'))
out = pd.DataFrame(res); out.to_csv(os.path.join(ROOT, 'outputs/tables/table3_model_b.csv'), index=False)
pd.set_option('display.width', 250); print(out.round(4))
json.dump(dict(p_h4=p4, p_h5=p5, p_h1_modelB=pj), open(os.path.join(ROOT, 'outputs/tables/model_b_pvals.json'), 'w'))
