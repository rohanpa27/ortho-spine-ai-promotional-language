import os, sys, json, re, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
df = load(); rows = []
def add(tag, desc, d, col='hype_filt_d', **kw):
    end = kw.pop('end', None)
    r = its(monthly(d, col, end=end), **kw)
    rows.append(dict(analysis=tag, description=desc, n_abstracts=len(d), excess=r['excess'], excess_lo=r['excess_lo'], excess_hi=r['excess_hi'], excess_pct=r['excess_pct'], excess_pct_lo=r['excess_pct_lo'], excess_pct_hi=r['excess_pct_hi'], b_post=r['b_post'], b_slope=r['b_slope'], p_joint=r['p_joint']))
prim = df[df.ym <= '2026-09']
add('Primary', 'Filtered hype density, break 2023-01', df)
add('S1', 'Unfiltered 139-word list', df, 'hype_raw_d')
for b in ['2022-12', '2023-04', '2023-07']: add('S2', f'Break at {b}', df, break_at=pd.Period(b, 'M'))
add('S2', 'Excluding 2022-12 to 2023-03', df, excl=list(pd.period_range('2022-12', '2023-03', freq='M')))
add('S3', 'Pre-period 2015-2019 only (COVID years excluded)', df, pre_end=pd.Period('2019-12', 'M'))
# S4 leave one journal out + per journal
journals = sorted(df.journal_ta.unique()); perj = []
for j in journals:
    add('S4', f'Leave out {j}', df[df.journal_ta != j])
    r = its(monthly(df[df.journal_ta == j], 'hype_filt_d'))
    perj.append(dict(journal=j, n=int((df.journal_ta == j).sum()), excess=r['excess'], lo=r['excess_lo'], hi=r['excess_hi'], pct=r['excess_pct'], pct_lo=r['excess_pct_lo'], pct_hi=r['excess_pct_hi']))
pd.DataFrame(perj).to_csv(os.path.join(ROOT, 'outputs/tables/per_journal_its.csv'), index=False)
# S5 issue date
d5 = df.dropna(subset=['issue_year', 'issue_month']).copy()
d5['ym'] = [f'{int(a)}-{int(b):02d}' for a, b in zip(d5.issue_year, d5.issue_month)]
add('S5', 'Issue date instead of electronic date', d5)
orig = df[~df.pub_types.str.contains('Review|Meta-Analysis|Case Reports')]
add('S6', 'Original research only (reviews, meta-analyses, case reports removed)', orig)
add('S6', 'Structured abstracts only', df[df.structured == 1])
if 'topic' in df.columns:
    ti = pd.read_csv(os.path.join(ROOT, 'outputs/tables/topic_labels_to_edit_main.csv'))
    ai = ti[ti.top_terms.str.contains(r'artificial intelligence|machine learning|deep learning|robot|neural|algorithm|chatgpt|large language', case=False)].topic.tolist()
    add('S7', f'Excluding AI, machine learning and robotics topics ({len(ai)} topics)', df[~df.topic.isin(ai)])
add('S8', 'Hype-only words (not on LLM list)', df, 'hype_only_d')
add('S10', 'Including October and November 2026', df, end='2026-11')
add('S12', 'Excluding clinical-sense words (first, major, senior, ready, qualified, experienced, skilled, talented)', df, 'hype_filt_s12_d')
for c in ['neutral_d', 'func_d']: add('S9', f'Negative control: {c}', df, c)
out = pd.DataFrame(rows)
# S11 topic robustness (Model B with alternative topic solutions)
df2 = df[df.ym <= CFG['its']['primary_end']].copy()
df2['tm'] = np.array([(pd.Period(x, 'M') - P0).n for x in df2.ym]) / 12.0; t0 = (T0 - P0).n / 12.0; df2['post_sl'] = (df2.tm - t0) * df2.post; df2['logw'] = np.log(df2.n_tok)
df2['ev'] = df2.evidence_level.map({1: 'SRMA', 2: 'RCT', 3: 'OtherClin', 4: 'CaseOther', 5: 'CaseOther'}); df2['log_auth'] = np.log1p(df2.n_authors)
t_win = np.array([((pd.Period(x, 'M') - T0).n) / 12.0 for x in pd.period_range('2025-01', '2026-09', freq='M').astype(str)])
s11 = []
for tcol in [c for c in ['topic', 'topic_mcs300', 'topic_pubmedbert'] if c in df2.columns]:
    f = f'hype_filt ~ tm + post + post_sl + C(journal_ta) + C(ev, Treatment("OtherClin")) + structured + log_auth + C({tcol})'
    p = smf.glm(f, df2, family=sm.families.Poisson(), offset=df2.logw).fit(); mu = p.mu; a = max(((df2.hype_filt - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-4)
    m = smf.glm(f, df2, family=sm.families.NegativeBinomial(alpha=a), offset=df2.logw).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(df2.journal_ta)[0]})
    nm = list(m.params.index); L = np.zeros(len(nm)); L[nm.index('post')] = 1; L[nm.index('post_sl')] = t_win.mean()
    e = L @ m.params; s = np.sqrt(L @ m.cov_params().values @ L)
    s11.append(dict(analysis='S11', description=f'Model B with {tcol} fixed effects ({df2[tcol].nunique()} topics): IRR 2025-01 to 2026-09', irr=np.exp(e), lo=np.exp(e - 1.96 * s), hi=np.exp(e + 1.96 * s)))
out.to_csv(os.path.join(ROOT, 'outputs/tables/sensitivity_its.csv'), index=False); pd.DataFrame(s11).to_csv(os.path.join(ROOT, 'outputs/tables/sensitivity_topics_model_b.csv'), index=False)
pd.set_option('display.width', 250); print(out[['analysis', 'description', 'excess', 'excess_pct', 'excess_pct_lo', 'excess_pct_hi']].round(3).to_string()); print(pd.DataFrame(s11).round(3))
