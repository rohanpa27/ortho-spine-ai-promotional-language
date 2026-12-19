import os, sys, gzip, re, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import pandas as pd
from lxml import etree
MON = {m: i for i, m in enumerate(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'], 1)}
def txt(e): return ''.join(e.itertext()).strip() if e is not None else ''
def mon(s):
    if not s: return None
    s = s.strip().lower()
    if s.isdigit(): return int(s)
    return MON.get(s[:3])
def parse_art(x):
    mc = x.find('MedlineCitation'); art = mc.find('Article')
    pmid = mc.findtext('PMID')
    doi = None
    for e in art.findall('ELocationID'):
        if e.get('EIdType') == 'doi': doi = e.text
    if not doi:
        for e in x.findall('.//ArticleId'):
            if e.get('IdType') == 'doi': doi = e.text
    # date: electronic ArticleDate preferred, then PubDate, then PubMed history date
    y = m = None; src = None
    ad = art.find('ArticleDate')
    if ad is not None and ad.findtext('Year'):
        y, m, src = int(ad.findtext('Year')), mon(ad.findtext('Month')), 'ArticleDate'
    pdte = art.find('Journal/JournalIssue/PubDate')
    iy = im = None
    if pdte is not None:
        iy = int(pdte.findtext('Year')) if pdte.findtext('Year') else None
        im = mon(pdte.findtext('Month'))
        if iy is None and pdte.findtext('MedlineDate'):
            mm = re.search(r'(\d{4})\s*([A-Za-z]{3})?', pdte.findtext('MedlineDate'))
            if mm: iy, im = int(mm.group(1)), mon(mm.group(2))
    if y is None: y, m, src = iy, im, 'PubDate'
    if m is None:
        for h in x.findall('.//PubMedPubDate'):
            if h.get('PubStatus') == 'pubmed' and h.findtext('Year') and int(h.findtext('Year')) == y:
                m = mon(h.findtext('Month')); src += '+pubmed'
    abst = art.find('Abstract'); parts = []; labels = []
    if abst is not None:
        for t in abst.findall('AbstractText'):
            parts.append(txt(t)); 
            if t.get('Label'): labels.append(t.get('Label'))
    authors = art.findall('AuthorList/Author')
    aff = ''
    for a in authors:
        e = a.find('AffiliationInfo/Affiliation')
        if e is not None: aff = txt(e); break
    pts = [txt(e) for e in mc.findall('Article/PublicationTypeList/PublicationType')]
    return dict(pmid=pmid, doi=doi, journal_ta=mc.findtext('MedlineJournalInfo/MedlineTA'), issn=art.findtext('Journal/ISSN'),
        year=y, month=m, date_source=src, issue_year=iy, issue_month=im, title=txt(art.find('ArticleTitle')),
        abstract=' '.join(parts), n_labels=len(labels), abstract_labels='|'.join(labels), pub_types='|'.join(pts),
        mesh='|'.join(txt(e) for e in mc.findall('MeshHeadingList/MeshHeading/DescriptorName')),
        first_aff=aff, n_authors=len(authors), language=mc.findtext('Article/Language'))
rows = []
pat = re.compile(r'<PubmedArticle>.*?</PubmedArticle>', re.S)
for f in sorted(glob.glob(os.path.join(ROOT, 'data/raw/pubmed_xml/*/*.xml.gz'))):
    s = gzip.open(f, 'rt', encoding='utf-8').read()
    j = os.path.basename(os.path.dirname(f))
    for m_ in pat.finditer(s):
        r = parse_art(etree.fromstring(m_.group(0).encode('utf-8')))
        r['file_journal'] = j; r['query_year'] = int(os.path.basename(f)[:4]); rows.append(r)
df = pd.DataFrame(rows)
df.to_parquet(os.path.join(ROOT, 'data/interim/records_raw.parquet'), index=False)
print(len(df)); print(df.date_source.value_counts()); print(df.month.isna().mean())
