import os, re, yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = os.path.join(ROOT, 'lexicons')
def rd(f): return [x.strip().lower() for x in open(os.path.join(L, f)) if x.strip()]
HYPE = [x for x in rd('hype_139.csv')[1:]]
HYPE = [h.replace('user-friendly', 'user friendly') for h in HYPE]
HYPE_SET = set(HYPE)
STYLE = set(rd('llm_style_markers.txt'))
OVERLAP = HYPE_SET & STYLE
import csv
STYLE_HI = {r['word'] for r in csv.DictReader(open(os.path.join(L, 'style_excess_ratio_kobak_counts.csv'))) if float(r['ratio']) >= 2}
HEDGES = rd('hedges.txt'); BOOSTS = rd('boosters.txt')
NEUTRAL = set(rd('neutral_controls.txt')); FUNC = set(rd('function_words.txt'))
RULES = yaml.safe_load(open(os.path.join(L, 'ambiguity_rules.yaml')))['rules']
S12_EXCL = {'first', 'major', 'senior', 'ready', 'qualified', 'experienced', 'skilled', 'talented'}
TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
def tokens(s): return TOK.findall(s.lower().replace('-', ' '))
def _match(tok, pats):
    for p in pats:
        if p.endswith('*'):
            if tok.startswith(p[:-1]): return True
        elif tok == p: return True
    return False
def promotional(w, toks, i):
    r = RULES.get(w)
    if not r: return True
    nxt = toks[i + 1] if i + 1 < len(toks) else ''
    prv = toks[i - 1] if i > 0 else ''
    if w == 'significant':
        win = toks[max(0, i - 6): i] + toks[i + 1: i + 7]
        return not any(_match(t, r['non_promotional_if_within_6_tokens']) for t in win)
    if w == 'systematic': return nxt not in r['non_promotional_if_next'] 
    if w == 'quality':
        if nxt == 'of' and (toks[i + 2: i + 3] == ['life']): return False
        c = r['non_promotional_if_prev_in_and_next_in']
        if prv in c['prev'] and nxt in c['next']: return False
        return True
    if w == 'international': return nxt not in r['non_promotional_if_next']
    if w == 'novel': return nxt not in r['non_promotional_if_next']
    if w == 'top': return nxt in r['non_promotional_unless_next_hyphen']
    return True
def score_text(s):
    toks = tokens(s); n = len(toks)
    out = dict(n_tok=n, hype_raw=0, hype_filt=0, hype_filt_s12=0, hype_only=0, hype_overlap=0, hedge=0, boost=0, llm_marker=0, llm_hi=0, neutral=0, func=0)
    words = {}
    # phrases (hedge/booster) first, mark consumed tokens
    consumed = set()
    multi_h = [h for h in HEDGES if ' ' in h]; multi_b = [b for b in BOOSTS if ' ' in b]
    for kind, lst in (('hedge', multi_h), ('boost', multi_b)):
        for ph in lst:
            p = ph.split(); k = len(p)
            for i in range(n - k + 1):
                if toks[i:i + k] == p and not (set(range(i, i + k)) & consumed):
                    out[kind] += 1; consumed |= set(range(i, i + k))
    hs = set(h for h in HEDGES if ' ' not in h); bs = set(b for b in BOOSTS if ' ' not in b)
    hype_hits = []; wf = {}
    for i, t in enumerate(toks):
        if t in STYLE: out['llm_marker'] += 1
        if t in STYLE_HI: out['llm_hi'] += 1
        if t in NEUTRAL: out['neutral'] += 1
        if t in FUNC: out['func'] += 1
        if i not in consumed:
            if t in hs: out['hedge'] += 1
            if t in bs: out['boost'] += 1
        w = t
        if t == 'user' and i + 1 < n and toks[i + 1] == 'friendly': w = 'user friendly'
        if w in HYPE_SET and not (t == 'friendly'):
            out['hype_raw'] += 1
            if promotional(w, toks, i):
                out['hype_filt'] += 1
                if w not in S12_EXCL: out['hype_filt_s12'] += 1
                if w in OVERLAP: out['hype_overlap'] += 1
                else: out['hype_only'] += 1
                hype_hits.append(w); wf[w] = wf.get(w, 0) + 1
            words[w] = words.get(w, 0) + 1
    out['any_llm'] = int(out['llm_marker'] > 0); out['any_llm_hi'] = int(out['llm_hi'] > 0)
    return out, words, wf
