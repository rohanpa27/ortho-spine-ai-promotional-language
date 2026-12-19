import csv, json, sys
sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
out = []
for row in csv.DictReader(open(os.path.join(ROOT, 'config/journals.csv'))):
    ta = row['ta']
    r = eutils('esearch.fcgi', db='nlmcatalog', term=f'"{ta}"[Title Abbreviation] AND currentlyindexed', retmode='json').json()
    ids = r['esearchresult']['idlist']
    title = ''
    if ids:
        s = eutils('esummary.fcgi', db='nlmcatalog', id=','.join(ids[:3]), retmode='json').json()['result']
        title = ' | '.join(f"{s[i].get('titlemainlist',[''])[0] if isinstance(s[i].get('titlemainlist'),list) else s[i].get('title','')}" for i in ids[:3] if i in s)
    c = int(eutils('esearch.fcgi', db='pubmed', term=f'"{ta}"[ta] AND 2023[dp]', retmode='json', retmax=0).json()['esearchresult']['count'])
    out.append(dict(ta=ta, nlm_ids=';'.join(ids), nlm_titles=title, pubmed_2023_count=c, ok=bool(ids) and c > 50))
    print(out[-1])
import pandas as pd
pd.DataFrame(out).to_csv(os.path.join(ROOT, 'outputs/logs/journal_validation.csv'), index=False)
