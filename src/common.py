import os, time, random, yaml, requests
import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = yaml.safe_load(open(os.path.join(ROOT, 'config/config.yaml')))
random.seed(CFG['seed']); np.random.seed(CFG['seed'])
EU = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
KEY = os.environ.get('NCBI_API_KEY'); EMAIL = os.environ.get('NCBI_EMAIL')
SLEEP = CFG['fetch']['rate_sleep'] if KEY else 0.34
class Retry(Exception): pass
@retry(stop=stop_after_attempt(6), wait=wait_exponential(multiplier=1, min=1, max=60), retry=retry_if_exception_type((Retry, requests.ConnectionError, requests.Timeout)))
def eutils(endpoint, **params):
    p = dict(tool=CFG['fetch']['tool'], **params)
    if EMAIL: p['email'] = EMAIL
    if KEY: p['api_key'] = KEY
    time.sleep(SLEEP)
    r = requests.post(EU + endpoint, data=p, timeout=120)
    if r.status_code == 429 or r.status_code >= 500: raise Retry(str(r.status_code))
    r.raise_for_status()
    return r
