"""EXP-C: whole-corpus unanswerability check for every out-of-scope pair (judge: gemini-3.1-pro-preview)."""
import sys, json, re, numpy as np, pandas as pd
sys.path.insert(0, 'code/scripts')
import gem, retr
from rank_bm25 import BM25Okapi
O = 'out/'
JUDGE = 'gemini-3.1-pro-preview'
df = pd.read_csv(O + 'dataset_flags.csv')
oos = df[df.type == 'oos'].reset_index(drop=True)
P = retr.passages()
PE = np.vstack(P.emb.values)
tok = lambda s: re.findall(r'\w+', s.lower())
bm = BM25Okapi([tok(f"{a} {b}") for a, b in zip(P.title, P.text)])
QE = retr.embed(oos.question.tolist(), 'query: ')


def topk(i, k=6):
    s1 = PE @ QE[i]
    s2 = bm.get_scores(tok(oos.question[i]))
    r1 = np.argsort(-s1)[:20]; r2 = np.argsort(-s2)[:20]
    rrf = {}
    for rank, j in enumerate(r1): rrf[j] = rrf.get(j, 0) + 1 / (60 + rank)
    for rank, j in enumerate(r2): rrf[j] = rrf.get(j, 0) + 1 / (60 + rank)
    return sorted(rrf, key=lambda j: -rrf[j])[:k]


PROMPT = """For each question below, decide whether the Constitution of India text supplied WITH THAT QUESTION answers it.
Answer "answerable" if the passages state the answer, "partly" if they answer part of it or answer it only by clear implication, and "not_answerable" if they do not.
Judge only from the supplied passages.

{items}

Return ONLY a JSON list of objects: {{"id": ..., "status": "answerable"|"partly"|"not_answerable", "unit_id": "<supporting passage unit id or none>", "evidence": "<verbatim span <=30 words or empty>"}}"""


def job(idxs):
    blocks = []
    for i in idxs:
        ps = topk(i)
        ptxt = "\n".join(f"  [{P.unit_id[j]}] Art./unit {P.article[j]} – {P.title[j]}: {P.text[j]}" for j in ps)
        blocks.append(f'### id: {oos.qa_id[i]}\nQuestion: {oos.question[i]}\nPassages:\n{ptxt}')
    res = gem.parse_json(gem.call(PROMPT.format(items="\n\n".join(blocks)), JUDGE, temperature=0, tag='oos_corpus'))
    return res


if __name__ == '__main__':
    groups = [list(range(i, min(i + 5, len(oos)))) for i in range(0, len(oos), 5)]
    out = gem.pmap(job, groups, workers=12, desc='oos')
    rows = [x for o in out if isinstance(o, list) for x in o]
    pd.DataFrame(rows).to_csv(O + 'oos_corpus_check.csv', index=False)
    print(len(rows), pd.DataFrame(rows).status.value_counts().to_dict())
