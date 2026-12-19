import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, CFG
import pandas as pd, numpy as np
df = pd.read_parquet(os.path.join(ROOT, 'data/interim/records_raw.parquet'))
flow = [('Records retrieved (journal-year files)', len(df))]
df = df.drop_duplicates('pmid'); flow.append(('After removing duplicate PMIDs', len(df)))
df['abstract'] = df['abstract'].fillna('')
# strip leading section labels that survive inside text (e.g. "BACKGROUND:")
df['n_words'] = df['abstract'].str.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*").str.len()
df = df[df['n_words'] >= CFG['min_abstract_words']]; flow.append(('Abstract of at least 100 words', len(df)))
NONRES = {'Practice Guideline','Guideline','Interview','Congress','Consensus Development Conference','Biography','Historical Article','Portrait','Video-Audio Media','Webcast','Lecture','Address','Autobiography','Personal Narrative','Newspaper Article','Introductory Journal Article'}
pts = df['pub_types'].str.split('|')
mask = pts.apply(lambda l: not (set(l) & NONRES))
df = df[mask]; flow.append(('After excluding guidelines, interviews, conference and other non-research types', len(df)))
df = df[(df.year >= 2015) & ((df.year < 2026) | (df.month <= 11)) & df.month.notna()]
flow.append(('Valid publication month within 2015-01 to 2026-11', len(df)))
df['ym'] = pd.PeriodIndex.from_fields(year=df.year.astype(int), month=df.month.astype(int), freq='M').astype(str)
df['retracted'] = df.pub_types.str.contains('Retracted Publication')
def evid(p):
    s = set(p.split('|'))
    if s & {'Meta-Analysis', 'Systematic Review'}: return 1
    if 'Randomized Controlled Trial' in s: return 2
    if s & {'Clinical Trial','Controlled Clinical Trial','Comparative Study','Observational Study','Multicenter Study','Evaluation Study','Validation Study','Twin Study'} or any(x.startswith('Clinical Trial') for x in s): return 3
    if 'Case Reports' in s: return 4
    return 5
df['evidence_level'] = df.pub_types.apply(evid)
lab = {1: 'Systematic review or meta-analysis', 2: 'Randomized trial', 3: 'Other clinical study', 4: 'Case report', 5: 'Other or unspecified'}
df['evidence_label'] = df.evidence_level.map(lab)
t = (df.title.fillna('') + ' ' + df.abstract).str.lower()
def tflag(s):
    if re.search(r'systematic review|meta-analys', s): return 1
    if re.search(r'randomi[sz]ed', s): return 2
    if re.search(r'retrospective|prospective|cohort|case-control|case series|cross-sectional', s): return 3
    if re.search(r'case report', s): return 4
    return 5
df['text_design'] = t.apply(tflag)
df['structured'] = (df.n_labels >= 2).astype(int)
df['post'] = (df.ym >= CFG['its']['intervention']).astype(int)
df.reset_index(drop=True).to_parquet(os.path.join(ROOT, 'data/interim/records.parquet'), index=False)
pd.DataFrame(flow, columns=['step', 'n']).to_csv(os.path.join(ROOT, 'outputs/tables/flow.csv'), index=False)
print(pd.DataFrame(flow)); print('agreement PubMed vs text design:', (df.evidence_level == df.text_design).mean()); print(df.evidence_label.value_counts())
