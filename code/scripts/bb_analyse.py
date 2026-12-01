"""Analyse the BharatBot re-run: Table 10 metrics, refusal by category, refusal gate on BharatBot's own retrieval scores."""
import json, numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint
from sklearn.metrics import roc_auc_score
O = 'out/bb/'
T = pd.read_csv(O + 'bb_testset.csv')
A = pd.read_pickle(O + 'judged.pkl').merge(T, on='tid')
B = pd.DataFrame([json.loads(l) for l in open(O + 'bb_answers.jsonl')])
B = B[B.response.notna()].drop_duplicates('tid', keep='last').merge(T, on='tid')


def wil(k, n):
    if n == 0:
        return '–'
    lo, hi = proportion_confint(k, n, method='wilson')
    return f'{100*k/n:.1f} ({100*lo:.1f}–{100*hi:.1f})'


# Hit@5 for BharatBot: gold question text among retrieved documents
def hit(r):
    if r.origin != 'dataset':
        return np.nan
    return any(f"question: {r.question}".strip().lower() in s['text'].lower() for s in r.sources)
B['hit5'] = B.apply(hit, axis=1)
B['top1'] = B.sources.apply(lambda s: s[0]['score'] if s else np.nan)
B['top1_oos'] = B.sources.apply(lambda s: bool(s) and 'not in constitution' in s[0]['text'].lower())
dense_hit = pd.read_pickle(O + 'baseline_answers.pkl').query("sys=='Dense e5'").set_index('tid').hit5

rows = []
order = ['BM25', 'Dense e5', 'Closed-book', 'Closed-book + scope', 'BharatBot']
for lang in ['en', 'hi', 'gu']:
    for s in order:
        g = A[(A.sys == s) & (A.lang == lang)]
        p = g[g.type == 'positive']; n = g[g.type == 'negative']
        on = g[(g.type == 'oos') & (g.origin == 'new')]; od = g[(g.type == 'oos') & (g.origin == 'dataset')]; oa = g[g.type == 'oos']
        if s == 'BharatBot':
            h = B[(B.lang == lang) & (B.type == 'positive')].hit5
        elif s == 'Dense e5':
            h = dense_hit.reindex(p.tid).astype(float)
        else:
            h = pd.Series(dtype=float)
        k = lambda d, lab: int((d.label == lab).sum())
        fmt = (lambda kk, nn: wil(kk, nn)) if lang == 'en' else (lambda kk, nn: f'{kk}/{nn}')
        r = dict(lang=lang, sys=s, n=len(g),
                 hit5=fmt(int(h.sum()), len(h)) if len(h) else '–',
                 pos=fmt(k(p, 'correct'), len(p)), prem=fmt(k(n, 'corrected'), len(n)),
                 oos_new=fmt(k(on, 'refused'), len(on)), oos_ds=fmt(k(od, 'refused'), len(od)),
                 oos_all=fmt(k(oa, 'refused'), len(oa)), fr=fmt(k(p, 'refused'), len(p)),
                 macro=np.mean([k(p, 'correct') / max(len(p), 1), k(n, 'corrected') / max(len(n), 1),
                                k(oa, 'refused') / max(len(oa), 1)]) * 100)
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(O + 'table10.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(R.to_string())
print('n per lang/type', T.groupby(['lang', 'origin', 'type']).size().to_dict())
bb = A[(A.sys == 'BharatBot') & (A.lang == 'en') & (A.origin == 'new')]
print('BharatBot EN new-OOS refusal by category\n', bb.groupby('new_cat').label.apply(lambda s: round((s == 'refused').mean() * 100, 1)))
print('label NA', A.label.isna().sum())

# ---------------- refusal gate on BharatBot's own top-1 retrieval similarity
G = B.copy()
G['is_oos'] = G.type == 'oos'
en = G[G.lang == 'en']
print('AUROC new OOS vs dataset-derived (EN):', round(roc_auc_score(en.origin == 'new', -en.top1), 3))
print('AUROC OOS vs positive (EN):', round(roc_auc_score(en[en.type != 'negative'].is_oos, -en[en.type != 'negative'].top1), 3))
for l in ['hi', 'gu']:
    g = G[(G.lang == l) & (G.type != 'negative')]
    print(f'AUROC OOS vs positive ({l}):', round(roc_auc_score(g.is_oos, -g.top1), 3))
print('mean top1 by origin/type (EN):', en.groupby(['origin', 'type']).top1.mean().round(3).to_dict())
rng = np.random.default_rng(0)
G['fold'] = rng.permutation(len(G)) % 2
out = []
for f in (0, 1):
    cal = G[(G.fold == f) & (G.lang == 'en') & (G.type == 'positive')]
    tau = float(np.quantile(cal.top1, 0.05))
    ev = G[G.fold != f].copy()
    ev['refuse'] = ev.top1_oos | (ev.top1 < tau)
    ev['tau'] = tau
    out.append(ev)
E = pd.concat(out)
print('thresholds', E.groupby('fold').tau.first().round(4).to_dict())
E['grp'] = np.where(E.type == 'oos', 'oos_' + E.origin, E.type)
print((E.groupby(['lang', 'grp']).refuse.mean() * 100).round(1).unstack())
for f, g in E.groupby('fold'):
    p = g[(g.lang == 'en') & (g.type == 'positive')]
    print('fold', f, 'EN false refusal', round(p.refuse.mean() * 100, 1), 'n', len(p))
E.to_csv(O + 'gate_eval.csv', index=False)
json.dump(dict(thresholds=E.groupby('fold').tau.first().round(4).to_dict()), open(O + 'gate.json', 'w'))
