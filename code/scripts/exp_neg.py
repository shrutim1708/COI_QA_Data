"""EXP-D: regenerate negatives as separate subtypes for 60 provisions (generator gemini-3-flash-preview, as in the
released run) and audit them with gemini-3.1-pro-preview.  usage: python exp_neg.py gen|judge"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'code/scripts')
import gem
from exp_audit import AUDIT, SUBTYPE, unit_block
O = 'out/'
GEN, JUDGE = 'gemini-3-flash-preview', 'gemini-3.1-pro-preview'
df = pd.read_csv(O + 'dataset_flags.csv')
units = pd.read_pickle(O + 'units.pkl').set_index('unit_id')

neg = df[df.type == 'negative'].groupby('source').size().rename('n_neg')
src = df.groupby('source').candidate_units.first().to_frame().join(neg).dropna()
src['n_neg'] = src.n_neg.astype(int)
src['band'] = pd.cut(src.n_neg, [0, 3, 9, 1000], labels=['small', 'medium', 'large'])
rng = np.random.default_rng(7)
pick = []
for band, k in [('small', 20), ('medium', 25), ('large', 15)]:
    pool = src[src.band == band].index.tolist()
    pick += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
S = src.loc[pick]
S.to_csv(O + 'neg_exp_sources.csv')

HEAD = "You are a Constitutional Scholar building a RAG evaluation dataset.\n\n"
PC = """For each ARTICLE below, write exactly the stated number of PREMISE-CORRECTION question-answer pairs.
Each question must contain a specific false premise that the CONTENT contradicts (for example a wrong authority, procedure, condition, time limit or number).
Each answer must (1) state explicitly that the premise is false and (2) give the correct position stated in the CONTENT, in one or two short sentences.
Begin questions with What, How, Why, When, Where or Who, spread across these words.
"""
DI = """For each ARTICLE below, write exactly the stated number of DISTRACTOR items.
Each item has a question answerable from the CONTENT, a plausible but WRONG answer ("distractor") and the correct answer from the CONTENT ("correct_answer").
Begin questions with What, How, Why, When, Where or Who, spread across these words.
"""


def block(title, uids, n):
    text = "\n\n".join(str(units.loc[u].description).strip() for u in uids)
    return f"\n--- ARTICLE: {title} ---\nCONTENT: {text}\n\nNumber of items: {n}\n"


def gen(kind):
    items = list(S.itertuples())
    jobs = [items[i:i + 5] for i in range(0, len(items), 5)]
    def run(batch):
        p = HEAD + (PC if kind == 'pc' else DI)
        for r in batch:
            p += block(r.Index, r.candidate_units.split('|'), r.n_neg)
        if kind == 'pc':
            p += '\nReturn ONLY a JSON list: [{"question": "...", "answer": "...", "question_category": "What|How|Why|When|Where|Who", "source": "ARTICLE_TITLE"}]'
        else:
            p += '\nReturn ONLY a JSON list: [{"question": "...", "distractor": "...", "correct_answer": "...", "question_category": "What|How|Why|When|Where|Who", "source": "ARTICLE_TITLE"}]'
        return gem.parse_json(gem.call(p, GEN, temperature=1.0, json_mode=True, tag='neg_gen_' + kind))
    out = gem.pmap(run, jobs, workers=6, desc='gen_' + kind)
    rows = [x for o in out if isinstance(o, list) for x in o]
    d = pd.DataFrame(rows)
    d.insert(0, 'qa_id', [f'{kind.upper()}-{i:04d}' for i in range(len(d))])
    d.to_csv(O + f'neg_exp_{kind}.csv', index=False)
    print(kind, len(d), 'target', S.n_neg.sum())


DJ = """For each item, decide using ONLY the constitutional text supplied:
- "distractor_wrong": true if the distractor answer is wrong or misleading according to the text;
- "correct_answer_ok": true if the correct_answer is correct and supported by the text.
CONSTITUTIONAL TEXT:
{units}

ITEMS:
{items}

Return ONLY a JSON list of objects {{"id": ..., "distractor_wrong": true|false, "correct_answer_ok": true|false}}."""


def judge():
    res = {}
    for kind in ['pc', 'di']:
        d = pd.read_csv(O + f'neg_exp_{kind}.csv')
        d = d[d.source.isin(S.index)]
        jobs = []
        for s, g in d.groupby('source'):
            uids = S.loc[s, 'candidate_units'].split('|')
            for i in range(0, len(g), 20):
                jobs.append((uids, g.iloc[i:i + 20]))
        def run(job):
            uids, sub = job
            if kind == 'pc':
                items = "\n\n".join(f'{{"id": "{r.qa_id}" | claimed type: negative}}\nQ: {r.question}\nA: {r.answer}' for r in sub.itertuples())
                a = gem.parse_json(gem.call(AUDIT.format(units=unit_block(uids), items=items), JUDGE, temperature=0, tag='neg_audit'))
                items2 = "\n\n".join(f'{{"id": "{r.qa_id}"}}\nQ: {r.question}\nA: {r.answer}' for r in sub.itertuples())
                b = gem.parse_json(gem.call(SUBTYPE.format(units=unit_block(uids), items=items2), JUDGE, temperature=0, tag='neg_subtype'))
                bd = {str(x['id']): x for x in b}
                return [dict(qa_id=x.get('id'), verdict=x.get('verdict'), label_consistent=x.get('label_consistent'),
                             subtype=bd.get(str(x.get('id')), {}).get('subtype')) for x in a]
            items = "\n\n".join(f'{{"id": "{r.qa_id}"}}\nQ: {r.question}\nDistractor: {r.distractor}\nCorrect answer: {r.correct_answer}' for r in sub.itertuples())
            return gem.parse_json(gem.call(DJ.format(units=unit_block(uids), items=items), JUDGE, temperature=0, tag='neg_dj'))
        out = gem.pmap(run, jobs, workers=12, desc='judge_' + kind)
        rows = [x for o in out if isinstance(o, list) for x in o]
        pd.DataFrame(rows).to_csv(O + f'neg_exp_{kind}_judged.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'gen':
        gen('pc'); gen('di')
    else:
        judge()
