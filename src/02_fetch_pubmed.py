import csv, gzip, json, sys, datetime, re
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
EXCL = 'NOT (comment[pt] OR editorial[pt] OR letter[pt] OR published erratum[pt] OR retraction of publication[pt] OR news[pt])'
def fname(ta): return re.sub(r'[^A-Za-z0-9]+', '_', ta).strip('_')
logp = os.path.join(ROOT, 'outputs/logs/fetch_log.csv')
done = set()
if os.path.exists(logp): done = {(r['ta'], r['period']) for r in csv.DictReader(open(logp))}
else: open(logp, 'w').write('ta,period,query,count,retrieved,timestamp\n')
y0, y1 = int(CFG['window']['start'][:4]), int(CFG['window']['end'][:4])
end = CFG['window']['end'].replace('-', '/')
for row in csv.DictReader(open(os.path.join(ROOT, 'config/journals.csv'))):
    ta = row['ta']
    for y in range(y0, y1 + 1):
        period = str(y)
        if (ta, period) in done: continue
        hi = end if y == y1 else f'{y}/12/31'
        q = f'"{ta}"[ta] AND ("{y}/01/01"[dp] : "{hi}"[dp]) AND hasabstract AND english[la] {EXCL}'
        s = eutils('esearch.fcgi', db='pubmed', term=q, usehistory='y', retmax=0, retmode='json').json()['esearchresult']
        n = int(s['count'])
        assert n <= CFG['fetch']['max_per_query'], (ta, y, n)
        outp = os.path.join(ROOT, 'data/raw/pubmed_xml', fname(ta)); os.makedirs(outp, exist_ok=True)
        got = 0
        with gzip.open(os.path.join(outp, f'{y}.xml.gz'), 'wt', encoding='utf-8') as f:
            for st in range(0, n, CFG['fetch']['efetch_batch']):
                r = eutils('efetch.fcgi', db='pubmed', query_key=s['querykey'], WebEnv=s['webenv'], retstart=st, retmax=CFG['fetch']['efetch_batch'], retmode='xml')
                f.write(r.text); 
        txt = gzip.open(os.path.join(outp, f'{y}.xml.gz'), 'rt', encoding='utf-8').read()
        got = txt.count('<PubmedArticle>')
        with open(logp, 'a', newline='') as lf:
            csv.writer(lf).writerow([ta, period, q, n, got, datetime.datetime.utcnow().isoformat()])
        print(ta, y, n, got, flush=True)
