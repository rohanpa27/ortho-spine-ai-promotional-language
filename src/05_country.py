import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import pandas as pd, pycountry
df = pd.read_parquet(os.path.join(ROOT, 'data/interim/records.parquet'))
names = {}
for c in pycountry.countries:
    names[c.name.lower()] = c.name
    if hasattr(c, 'common_name'): names[c.common_name.lower()] = c.name
    if hasattr(c, 'official_name'): names[c.official_name.lower()] = c.name
VAR = {'usa': 'United States', 'u.s.a.': 'United States', 'us': 'United States', 'u.s.': 'United States', 'united states of america': 'United States', 'america': 'United States',
 'uk': 'United Kingdom', 'u.k.': 'United Kingdom', 'england': 'United Kingdom', 'scotland': 'United Kingdom', 'wales': 'United Kingdom', 'northern ireland': 'United Kingdom', 'great britain': 'United Kingdom',
 'pr china': 'China', "people's republic of china": 'China', 'p.r. china': 'China', 'p. r. china': 'China', 'prc': 'China', 'hong kong': 'China', 'hong kong sar': 'China', 'macau': 'China', 'taiwan': 'Taiwan',
 'korea': 'South Korea', 'republic of korea': 'South Korea', 'south korea': 'South Korea', 'russia': 'Russia', 'russian federation': 'Russia', 'turkey': 'Turkey', 'türkiye': 'Turkey', 'turkiye': 'Turkey', 'the netherlands': 'Netherlands', 'holland': 'Netherlands',
 'iran': 'Iran', 'vietnam': 'Vietnam', 'viet nam': 'Vietnam', 'czech republic': 'Czechia', 'czechia': 'Czechia', 'uae': 'United Arab Emirates', 'brasil': 'Brazil', 'deutschland': 'Germany', 'italia': 'Italy', 'españa': 'Spain', 'schweiz': 'Switzerland', 'suisse': 'Switzerland', 'österreich': 'Austria', 'saudi arabia': 'Saudi Arabia', 'kingdom of saudi arabia': 'Saudi Arabia', 'ksa': 'Saudi Arabia', 'palestine': 'Palestine', 'syria': 'Syria', 'venezuela': 'Venezuela', 'bolivia': 'Bolivia', 'tanzania': 'Tanzania', 'laos': 'Laos', 'moldova': 'Moldova', 'north macedonia': 'North Macedonia', 'macedonia': 'North Macedonia'}
names.update(VAR)
STATES = set('AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC'.split())
STATE_NAMES = ['alabama','alaska','arizona','arkansas','california','colorado','connecticut','delaware','florida','georgia','hawaii','idaho','illinois','indiana','iowa','kansas','kentucky','louisiana','maine','maryland','massachusetts','michigan','minnesota','mississippi','missouri','montana','nebraska','nevada','new hampshire','new jersey','new mexico','new york','north carolina','north dakota','ohio','oklahoma','oregon','pennsylvania','rhode island','south carolina','south dakota','tennessee','texas','utah','vermont','virginia','washington','west virginia','wisconsin','wyoming']
CITY_US = ['rochester, mn','boston','baltimore','houston','chicago','philadelphia','los angeles','san francisco','new york','seattle','cleveland','pittsburgh','nashville','st. louis','durham','ann arbor']
ENG = {'United States', 'United Kingdom', 'Canada', 'Australia', 'New Zealand', 'Ireland'}
def country(a):
    if not isinstance(a, str) or not a.strip(): return None
    a = re.sub(r'\S+@\S+', '', a); a = re.sub(r'Electronic address:?', '', a, flags=re.I)
    first = a.split(';')[0].strip().rstrip('.').strip()
    segs = [s.strip().rstrip('.').strip() for s in first.split(',') if s.strip()]
    if not segs: return None
    for s in reversed(segs[-3:]):
        k = re.sub(r'[\d\(\)]+', '', s).strip().lower().rstrip('.')
        if k in names: return names[k]
        k2 = re.sub(r'^[A-Z]{1,3}\s*[\d\-]+\s*', '', s).strip().lower()  # postal code prefix
        if k2 in names: return names[k2]
    if re.search(r',\s*([A-Z]{2})\s*(\(|$)', first) and re.search(r',\s*([A-Z]{2})\s*(\(|$)', first).group(1) in STATES: return 'United States'
    tail = ', '.join(segs[-2:]) 
    m = re.search(r'\b([A-Z]{2})\s*\d{5}', tail)
    if m and m.group(1) in STATES: return 'United States'
    if re.search(r'\b(' + '|'.join(STATES) + r')\b\s*$', segs[-1]) and len(segs) > 1: return 'United States'
    low = first.lower()
    for s in STATE_NAMES:
        if segs[-1].lower() == s: return 'United States'
    # country name anywhere in last 80 chars
    t80 = low[-80:]
    for k in sorted(names, key=len, reverse=True):
        if len(k) > 4 and re.search(r'\b' + re.escape(k) + r'\b', t80): return names[k]
    return None
df['country'] = df.first_aff.apply(country)
df['country_group'] = df.country.apply(lambda c: 'Unknown' if pd.isna(c) else ('English-dominant' if c in ENG else 'Other'))
df.to_parquet(os.path.join(ROOT, 'data/interim/records.parquet'), index=False)
print(df.country_group.value_counts(normalize=True)); print(df.country.value_counts().head(15))
smp = df[df.first_aff.fillna('') != ''].sample(300, random_state=42)[['pmid', 'first_aff', 'country', 'country_group']]
smp['correct'] = ''
smp.to_csv(os.path.join(ROOT, 'annotation/country_check_300.csv'), index=False)
