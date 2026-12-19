import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
from scoring import score_text
import pandas as pd
from multiprocessing import Pool
df = pd.read_parquet(os.path.join(ROOT, 'data/interim/records.parquet'))
def f(s):
    o, w, wf = score_text(s); o['hype_words'] = json.dumps(w); o['hype_words_filt'] = json.dumps(wf); return o
if __name__ == '__main__':
    with Pool(max(1, os.cpu_count() - 1)) as p: res = p.map(f, df.abstract.tolist(), chunksize=500)
    sc = pd.DataFrame(res)
    for c in sc.columns: df[c] = sc[c].values
    df['n_words_tok'] = df.n_tok
    for k in ['hype_raw', 'hype_filt', 'hype_filt_s12', 'hype_only', 'hype_overlap', 'hedge', 'boost', 'neutral', 'func']:
        df[k + '_d'] = 100 * df[k] / df.n_tok
    df['certainty_d'] = df.boost_d - df.hedge_d
    df.to_parquet(os.path.join(ROOT, 'data/processed/abstracts_scored.parquet'), index=False)
    df[['pmid']].to_csv(os.path.join(ROOT, 'data/processed/pmids.csv'), index=False)
    print(len(df), df[['hype_raw_d', 'hype_filt_d', 'hedge_d', 'boost_d', 'any_llm']].describe().T)
