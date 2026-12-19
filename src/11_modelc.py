import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
from scoring import HYPE_SET, OVERLAP, STYLE
df = load(); df = df[df.ym <= '2026-09']
yr = df.groupby('year').n_tok.sum()
cnt = {}
for y, s in zip(df.year, df.hype_words_filt):
    for w, c in json.loads(s).items(): cnt.setdefault(w, {}).setdefault(y, 0); cnt[w][y] += c
words = sorted(cnt)
F = pd.DataFrame({w: {y: 1e6 * cnt[w].get(y, 0) / yr[y] for y in yr.index} for w in words})  # per million tokens
def excess(fit_years, obs_years=(2024, 2025, 2026)):
    rows = []
    for w in F.columns:
        x = np.array(fit_years, float); yv = F.loc[fit_years, w].values
        b, a = np.polyfit(x, yv, 1)
        exp = np.mean([a + b * o for o in obs_years]); obs = F.loc[list(obs_years), w].mean()
        rows.append(dict(word=w, expected_pm=max(exp, 0), observed_pm=obs, excess_pm=obs - max(exp, 0), overlap=w in OVERLAP))
    return pd.DataFrame(rows).sort_values('excess_pm', ascending=False)
e1 = excess(list(range(2018, 2023))); e2 = excess(list(range(2016, 2020)))
e1.to_csv(os.path.join(ROOT, 'outputs/tables/modelc_excess_hype_words.csv'), index=False); e2.to_csv(os.path.join(ROOT, 'outputs/tables/modelc_excess_hype_words_sens_2016_2019.csv'), index=False)
tot = e1[e1.excess_pm > 0]; share_overlap = tot[tot.overlap].excess_pm.sum() / tot.excess_pm.sum()
print('share of positive excess hype from overlap words:', share_overlap)
# Kobak-style lower bound by year: share of abstracts with any style marker minus linear expectation from 2018-2022
sh = df.groupby('year').any_llm_hi.mean()
b, a = np.polyfit(np.arange(2018, 2023), sh.loc[2018:2022].values, 1)
lb = pd.DataFrame({'observed_share': sh, 'expected_share': [a + b * y if y >= 2023 else np.nan for y in sh.index]}); lb['excess_share'] = lb.observed_share - lb.expected_share
lb.to_csv(os.path.join(ROOT, 'outputs/tables/modelc_llm_marker_lower_bound.csv')); print(lb.round(4)); print(e1.head(25).round(1))
json.dump(dict(share_overlap=float(share_overlap)), open(os.path.join(ROOT, 'outputs/tables/modelc_summary.json'), 'w'))
