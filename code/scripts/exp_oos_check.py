"""Whole-corpus answerability check for arbitrary questions (same retrieval and prompt as exp_oos.py)."""
import sys, re, numpy as np
sys.path.insert(0, 'code/scripts')
import gem, retr
from rank_bm25 import BM25Okapi
from exp_oos import PROMPT, JUDGE
P = retr.passages(); PE = np.vstack(P.emb.values)
tok = lambda s: re.findall(r'\w+', s.lower())
bm = BM25Okapi([tok(f"{a} {b}") for a, b in zip(P.title, P.text)])


def check(questions, k=6):
    QE = retr.embed(questions, 'query: ')
    def top(i):
        r1 = np.argsort(-(PE @ QE[i]))[:20]; r2 = np.argsort(-bm.get_scores(tok(questions[i])))[:20]
        rrf = {}
        for rank, j in enumerate(r1): rrf[j] = rrf.get(j, 0) + 1 / (60 + rank)
        for rank, j in enumerate(r2): rrf[j] = rrf.get(j, 0) + 1 / (60 + rank)
        return sorted(rrf, key=lambda j: -rrf[j])[:k]
    def job(idxs):
        blocks = []
        for i in idxs:
            ptxt = "\n".join(f"  [{P.unit_id[j]}] Art./unit {P.article[j]} – {P.title[j]}: {P.text[j]}" for j in top(i))
            blocks.append(f'### id: N{i}\nQuestion: {questions[i]}\nPassages:\n{ptxt}')
        return gem.parse_json(gem.call(PROMPT.format(items="\n\n".join(blocks)), JUDGE, temperature=0, tag='oos_corpus_new'))
    groups = [list(range(i, min(i + 5, len(questions)))) for i in range(0, len(questions), 5)]
    st = {}
    for o in gem.pmap(job, groups, workers=12, desc='oos-new'):
        if isinstance(o, list):
            for x in o:
                st[str(x.get('id'))] = x.get('status')
    return [st.get(f'N{i}') for i in range(len(questions))]
