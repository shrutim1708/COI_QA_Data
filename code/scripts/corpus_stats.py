import pandas as pd, numpy as np, unicodedata, json, re
from collections import Counter
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
O = 'out/'
u = pd.read_pickle(O + 'units.pkl')
langs = ['English'] + [c[len('title_'):] for c in u.columns if c.startswith('title_')]
tok = Tokenizer.from_file(hf_hub_download('intfloat/multilingual-e5-small', 'tokenizer.json'))


def text(row, L):
    if L == 'English':
        return f"{row['title']} {row['description']}"
    return f"{row['title_' + L]} {row['description_' + L]}"


def script_of(s):
    c = Counter()
    for ch in str(s):
        if ch.isalpha():
            n = unicodedata.name(ch, '')
            c[n.split(' ')[0]] += 1
    return c.most_common(1)[0][0] if c else 'NONE', c


rows = []
per_unit = {}
eng_len = u.apply(lambda r: len(str(r['title']) + ' ' + str(r['description'])), axis=1)
for L in langs:
    texts = u.apply(lambda r: text(r, L), axis=1)
    ntok = texts.map(lambda s: len(tok.encode(s, add_special_tokens=False).ids))
    nws = texts.map(lambda s: len(str(s).split()))
    nchar = texts.str.len()
    empty = (u['description' if L == 'English' else 'description_' + L].isna() |
             (u['description' if L == 'English' else 'description_' + L].astype(str).str.strip() == '')).sum()
    sc = Counter()
    latin_units = 0
    for s in texts:
        top, c = script_of(s)
        sc[top] += 1
        tot = sum(c.values())
        if L != 'English' and tot and c.get('LATIN', 0) / tot > 0.5:
            latin_units += 1
    ratio = nchar / eng_len
    med = ratio.median()
    low = (ratio < 0.5 * med).sum()
    rows.append(dict(language=L, script=sc.most_common(1)[0][0], tokens_xlmr=int(ntok.sum()),
                     tokens_whitespace=int(nws.sum()), chars=int(nchar.sum()),
                     median_tokens_per_unit=float(ntok.median()), mean_tokens_per_unit=round(float(ntok.mean()), 1),
                     empty_descriptions=int(empty), mostly_latin_units=int(latin_units),
                     length_ratio_median=round(float(med), 2), short_outliers=int(low)))
    per_unit[L] = dict(ratio=ratio.round(3).tolist())
t = pd.DataFrame(rows)
t.to_csv(O + 'corpus_stats.csv', index=False)
print(t.to_string())
print('TOTAL xlmr', t.tokens_xlmr.sum(), 'whitespace', t.tokens_whitespace.sum())
# list problem units
probs = []
for L in langs[1:]:
    ratio = pd.Series(per_unit[L]['ratio'])
    med = ratio.median()
    for i in np.where(ratio < 0.5 * med)[0]:
        probs.append(dict(language=L, unit_id=u.unit_id[i], article=u.article[i], ratio=float(ratio[i]), median=float(med)))
    for i, r in u.iterrows():
        s = text(r, L)
        top, c = script_of(s)
        tot = sum(c.values())
        if tot and c.get('LATIN', 0) / tot > 0.5:
            probs.append(dict(language=L, unit_id=r.unit_id, article=r.article, issue='mostly Latin script'))
pd.DataFrame(probs).to_csv(O + 'corpus_problem_units.csv', index=False)
print(pd.DataFrame(probs).to_string())
