"""EXP-G: retrieval-based refusal gate. Refuse when the top retrieved QA pair is out-of-scope or the top-1 cosine
similarity is below a threshold chosen (2-fold) so that false refusals on positive questions stay <= 5%.
Robustness reported by question category and by query language (English, Hindi, Gujarati)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'code/scripts')
import gem, retr
O = 'out/'
df = pd.read_pickle(O + 'abl_frame.pkl')
E = retr.qa_embeddings()
test = df[df.is_test].copy()
idx = df.index[df.split == 'train']
TR = df.loc[idx]

# translations of the test questions
LANGS = {'Hindi': 'Hindi', 'Gujarati': 'Gujarati'}
jobs = [(l, r.qa_id, r.question) for l in LANGS for r in test.itertuples()]
tr = gem.pmap(lambda j: gem.call(f"Translate this question into {j[0]}. Output only the translation.\n\n{j[2]}",
                                 'gemini-3.5-flash', temperature=0, json_mode=False, tag='gate_translate'), jobs, workers=24, desc='translate')
for (l, q, _), t in zip(jobs, tr):
    test.loc[test.qa_id == q, 'q_' + l] = t.strip() if isinstance(t, str) else None


def feats(qemb):
    S = qemb @ E[idx].T
    top = S.argmax(1)
    return S.max(1), TR.type.values[top]


res = []
rng = np.random.default_rng(0)
fold = rng.permutation(len(test)) % 2
langs = {'English': test.question.tolist(), **{l: test['q_' + l].tolist() for l in LANGS}}
feat = {l: feats(retr.embed(qs, 'query: ')) for l, qs in langs.items()}
types = test.type.values
cats = test.question_category.values
rows = []
for k in (0, 1):
    cal = (fold == k) & (types == 'positive')
    sim_en, _ = feat['English']
    # threshold: 5th percentile of positive top-1 similarity on calibration fold (English)
    tau = float(np.quantile(sim_en[cal], 0.05))
    ev = fold != k
    for l, (sim, ttype) in feat.items():
        refuse = (ttype == 'oos') | (sim < tau)
        for i in np.where(ev)[0]:
            rows.append(dict(fold=k, tau=tau, lang=l, type=types[i], cat=cats[i], refuse=bool(refuse[i]),
                             top1_oos=ttype[i] == 'oos', sim=float(sim[i])))
R = pd.DataFrame(rows)
R.to_csv(O + 'gate_rows.csv', index=False)
summ = R.groupby(['lang', 'type']).refuse.mean().unstack().mul(100).round(1)
print('thresholds', R.groupby('fold').tau.first().round(3).to_dict())
print(summ)
print(R[R.lang == 'English'].groupby(['cat', 'type']).refuse.mean().unstack().mul(100).round(1))
summ.to_csv(O + 'gate_summary.csv')
R[R.lang == 'English'].groupby(['cat', 'type']).refuse.mean().unstack().mul(100).round(1).to_csv(O + 'gate_by_category.csv')
