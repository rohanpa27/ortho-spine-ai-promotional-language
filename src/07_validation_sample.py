import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, CFG
from scoring import tokens, HYPE_SET, promotional
import pandas as pd, numpy as np
df = pd.read_parquet(os.path.join(ROOT, 'data/processed/abstracts_scored.parquet'))
wc = {}
for s in df.hype_words: 
    for w, c in json.loads(s).items(): wc[w] = wc.get(w, 0) + c
top = [w for w, _ in sorted(wc.items(), key=lambda x: -x[1])[:CFG['validation']['top_words']]]
rng = np.random.default_rng(CFG['seed'])
per = CFG['validation']['n_occurrences'] // (2 * len(top))
occ = []
sub = df[((df.year <= 2022) | (df.year >= 2024))][['pmid', 'abstract', 'year']]
sub = sub.sample(frac=1, random_state=CFG['seed'])  # shuffle; take occurrences until quota filled
quota = {(w, p): 0 for w in top for p in ('pre', 'post')}
for pmid, ab, yr in zip(sub.pmid, sub.abstract, sub.year):
    if all(v >= per for v in quota.values()): break
    p = 'pre' if yr <= 2022 else 'post'
    toks = tokens(ab)
    for i, t in enumerate(toks):
        if t in top and quota[(t, p)] < per:
            quota[(t, p)] += 1
            ctx = ' '.join(toks[max(0, i - 20): i]) + ' [[' + t.upper() + ']] ' + ' '.join(toks[i + 1: i + 21])
            occ.append(dict(pmid=pmid, word=t, period=p, context=ctx, filter_promotional=int(promotional(t, toks, i))))
            break  # at most one occurrence per abstract
s = pd.DataFrame(occ).sample(frac=1, random_state=CFG['seed']).reset_index(drop=True)
s.insert(0, 'item', range(1, len(s) + 1))
s[['item', 'context']].assign(label='').to_csv(os.path.join(ROOT, 'annotation/rater1.csv'), index=False)
s[['item', 'context']].assign(label='').to_csv(os.path.join(ROOT, 'annotation/rater2.csv'), index=False)
s.to_csv(os.path.join(ROOT, 'annotation/sample_hype_contexts.csv'), index=False)
open(os.path.join(ROOT, 'annotation/codebook.md'), 'w').write('''# Codebook: promotional use of a hype word
Label each highlighted word in its context as:
P = promotional: the word praises or inflates the study, method, finding, or importance (for example "a novel approach", "robust results", "critical role").
N = non-promotional: the word is used in a plain descriptive, technical, or statistical sense (for example "statistically significant", "first metatarsal", "systematic review", "quality of life", "key" on a keyboard).
U = unclear: you cannot decide from the context.
Judge only the highlighted word. Do not look up the paper. Year is hidden.
''')
print(len(s), s.period.value_counts().to_dict(), s.word.nunique())
print('filter_promotional share:', s.filter_promotional.mean())
