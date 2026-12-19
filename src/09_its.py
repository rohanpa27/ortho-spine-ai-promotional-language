import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
df = load()
df['any_llm_pct'] = 100 * df.any_llm_hi
OUT = {'hype_filt_d': 'Hype density, filtered (primary)', 'hype_raw_d': 'Hype density, unfiltered 139 list', 'boost_d': 'Boosters per 100 words', 'hedge_d': 'Hedges per 100 words',
       'certainty_d': 'Certainty index (boosters minus hedges)', 'any_llm_pct': 'Abstracts with any elevated LLM style marker (%)', 'hype_only_d': 'Hype-only words per 100 words',
       'hype_overlap_d': 'Hype words overlapping LLM list per 100 words', 'neutral_d': 'Negative control: neutral words', 'func_d': 'Negative control: function words'}
rows = []; series = {}
for c, lab in OUT.items():
    y = monthly(df, c); r = its(y); series[c] = y
    rows.append(dict(outcome=c, label=lab, **{k: v for k, v in r.items() if k not in ('fitted', 'X', 'y', 'params', 'names', 'cf_path')}))
# H2 difference series (overlap minus hype-only)
d = series['hype_overlap_d'] - series['hype_only_d']; r = its(d)
rows.append(dict(outcome='h2_diff', label='Overlap minus hype-only density (H2)', **{k: v for k, v in r.items() if k not in ('fitted', 'X', 'y', 'params', 'names', 'cf_path')}))
res = pd.DataFrame(rows); res.to_csv(os.path.join(ROOT, 'outputs/tables/table2_its_model_a.csv'), index=False)
pd.DataFrame(series).to_csv(os.path.join(ROOT, 'outputs/tables/monthly_series.csv'))
pd.set_option('display.width', 250)
print(res[['outcome', 'obs_mean', 'cf_mean', 'excess', 'excess_lo', 'excess_hi', 'excess_pct', 'b_post', 'b_slope', 'pre_slope', 'p_joint']].round(4))
