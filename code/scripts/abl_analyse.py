"""Summarise judged ablation answers: per-config metrics, mean ± SD over seeds, Wilson CIs on pooled counts."""
import pandas as pd, numpy as np, json
from statsmodels.stats.proportion import proportion_confint

O = 'out/'
A = pd.read_pickle(O + 'abl_judged.pkl')
A['label'] = A['label'].fillna('unlabelled').str.lower()


def metrics(g):
    p = g[g.type == 'positive']; n = g[g.type == 'negative']; o = g[g.type == 'oos']
    r = {'pos_acc': (p.label == 'correct').mean() * 100,
         'false_ref': (p.label == 'refused').mean() * 100,
         'premise': (n.label == 'corrected').mean() * 100,
         'oos_ref': (o.label == 'refused').mean() * 100}
    r['macro3'] = np.mean([r['pos_acc'], r['premise'], r['oos_ref']])
    r['macro4'] = np.mean([r['pos_acc'], 100 - r['false_ref'], r['premise'], r['oos_ref']])
    return pd.Series(r)


def wil(k, n):
    lo, hi = proportion_confint(k, n, method='wilson')
    return f'{lo*100:.1f}–{hi*100:.1f}'


keys = ['exp', 'cond', 'mix', 'negvar']
per_seed = A.groupby(keys + ['seed']).apply(metrics).reset_index()
agg = per_seed.groupby(keys).agg(['mean', 'std']).drop(columns='seed', level=0)
agg.columns = [f'{a}_{b}' for a, b in agg.columns]
agg = agg.reset_index()
# pooled Wilson CIs
rows = []
for k, g in A.groupby(keys):
    p = g[g.type == 'positive']; n = g[g.type == 'negative']; o = g[g.type == 'oos']
    rows.append(dict(zip(keys, k), n=len(g),
                     pos_ci=wil((p.label == 'correct').sum(), len(p)),
                     prem_ci=wil((n.label == 'corrected').sum(), len(n)),
                     oos_ci=wil((o.label == 'refused').sum(), len(o)),
                     fr_ci=wil((p.label == 'refused').sum(), len(p))))
agg = agg.merge(pd.DataFrame(rows), on=keys)
agg.to_csv(O + 'ablation_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(agg.round(1).to_string())
print('label counts', A.label.value_counts().to_dict())
# retrieval: OOS top1 type for retrieval condition (how often nearest example is OOS)
r = A[(A.cond == 'retrieval')]
print(r.groupby(['mix', 'negvar', 'type']).top1_sim.mean().unstack().round(3))
