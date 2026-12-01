"""EXP-E/F/G: multi-seed answer-orientation ablation with negative-subtype variants, QA vs provision retrieval
comparison, and refusal-gate robustness.  Answerer gemini-3.5-flash, judge gemini-3.1-pro-preview.
usage: python exp_ablation.py split | answer | judge | gate"""
import sys, json, re, numpy as np, pandas as pd
sys.path.insert(0, 'code/scripts')
import gem, retr
O = 'out/'
ANS, JUDGE = 'gemini-3.5-flash', 'gemini-3.1-pro-preview'
SEEDS = [0, 1, 2]
MIXES = {'10:0:0': (10, 0, 0), '7:2:1': (7, 2, 1), '5:3:2': (5, 3, 2), '1:1:1': (1, 1, 1)}
NEGVAR = ['natural', 'premise_only', 'distractor_only']


def load():
    df = pd.read_csv(O + 'dataset_flags.csv')
    a = pd.read_csv(O + 'audit_gemini-3.1-pro-preview.csv')[['qa_id', 'verdict', 'label_consistent', 'unit_id']]
    s = pd.read_csv(O + 'subtype_gemini-3.1-pro-preview.csv')[['qa_id', 'subtype']]
    c = pd.read_csv(O + 'oos_corpus_check.csv').rename(columns={'id': 'qa_id', 'status': 'corpus_status'})[['qa_id', 'corpus_status']]
    df = df.merge(a, on='qa_id', how='left').merge(s, on='qa_id', how='left').merge(c, on='qa_id', how='left')
    return df


# ------------------------------------------------------------------ split
def split():
    df = load()
    E = retr.qa_embeddings()
    rng = np.random.default_rng(0)
    titles = df.source.unique()
    test_titles = set(rng.choice(titles, size=int(round(0.2 * len(titles))), replace=False))
    df['split'] = np.where(df.source.isin(test_titles), 'test', 'train')
    te = df[df.split == 'test']
    pos = te[(te.type == 'positive') & (te.verdict == 'correct')]
    negs = te[(te.type == 'negative') & (te.verdict == 'correct') & (te.subtype == 'premise_correction')]
    oos = te[(te.type == 'oos') & (te.verdict == 'correct') & (te.corpus_status == 'not_answerable')]
    test = pd.concat([pos.sample(100, random_state=0), negs.sample(100, random_state=0), oos.sample(100, random_state=0)])
    # remove training items too similar to any test question (cross-split leakage)
    tr_idx = df.index[df.split == 'train']
    S = E[tr_idx] @ E[test.index].T
    leak = tr_idx[(S.max(1) > 0.90)]
    df['pool_ok'] = (df.split == 'train') & ~df.index.isin(leak)
    df['is_test'] = df.index.isin(test.index)
    df.to_pickle(O + 'abl_frame.pkl')
    info = dict(test_titles=len(test_titles), test_title_pairs=int((df.split == 'test').sum()),
                eligible=dict(pos=len(pos), neg_pc=len(negs), oos=len(oos)), leakage_removed=int(len(leak)),
                pool_size=int(df.pool_ok.sum()))
    json.dump(info, open(O + 'abl_split.json', 'w'), indent=1)
    print(info)


# ------------------------------------------------------------------ configs
def pools(df, seed):
    tr = df[df.pool_ok]
    by = {'positive': tr[tr.type == 'positive'], 'oos': tr[tr.type == 'oos'],
          'natural': tr[tr.type == 'negative'],
          'premise_only': tr[(tr.type == 'negative') & (tr.subtype == 'premise_correction')],
          'distractor_only': tr[(tr.type == 'negative') & (tr.subtype == 'distractor')]}
    out = {}
    for name, (p, n, o) in MIXES.items():
        for nv in (NEGVAR if name == '7:2:1' else ['natural']):
            tot = p + n + o
            k = [round(1000 * p / tot), round(1000 * n / tot)]
            k.append(1000 - sum(k))
            parts = [by['positive'].sample(k[0], random_state=seed)]
            if k[1]:
                parts.append(by[nv].sample(min(k[1], len(by[nv])), random_state=seed))
            if k[2]:
                parts.append(by['oos'].sample(k[2], random_state=seed))
            out[(name, nv)] = pd.concat(parts)
    return out


def prov_text(df, row):
    uid = row.unit_id if isinstance(row.unit_id, str) and row.unit_id.startswith('U') else row.candidate_units.split('|')[0]
    u = pd.read_pickle(O + 'units.pkl').set_index('unit_id')
    return f"{str(u.loc[uid].title).strip()}\n{str(u.loc[uid].description).strip()[:6000]}"


ABL = """Answer the question about the Constitution of India in the style of the examples.{ctx}
{ex}
QUESTION: {q}
ANSWER:"""
RAG = """You answer questions about the Constitution of India using only the context below.
If the Constitution does not address the question, reply "Not in Constitution". If the question rests on a false premise, say so and give the correct position.

CONTEXT:
{ctx}

QUESTION: {q}
ANSWER:"""


def answer():
    df = pd.read_pickle(O + 'abl_frame.pkl')
    E = retr.qa_embeddings()
    test = df[df.is_test]
    jobs = []
    provs = {r.qa_id: prov_text(df, r) for r in test.itertuples()}
    for cond in ['provision', 'retrieval']:
        for r in test.itertuples():   # no-demonstration baseline (seed-independent)
            ctx = f"\n\nCONSTITUTIONAL TEXT:\n{provs[r.qa_id]}\n" if cond == 'provision' else ''
            jobs.append(dict(exp='ablation', cond=cond, mix='none', negvar='-', seed=0, qa_id=r.qa_id,
                             prompt=ABL.format(ctx=ctx, ex='', q=r.question)))
    for seed in SEEDS:
        for (mix, nv), pool in pools(df, seed).items():
            PE = E[pool.index]
            for r in test.itertuples():
                s = PE @ E[r.Index]
                top = pool.iloc[np.argsort(-s)[:5]]
                ex = "\nEXAMPLES:\n" + "\n".join(f"Q: {a}\nA: {b}" for a, b in zip(top.question, top.answer)) + "\n"
                for cond in ['provision', 'retrieval']:
                    ctx = f"\n\nCONSTITUTIONAL TEXT:\n{provs[r.qa_id]}\n" if cond == 'provision' else ''
                    jobs.append(dict(exp='ablation', cond=cond, mix=mix, negvar=nv, seed=seed, qa_id=r.qa_id,
                                     prompt=ABL.format(ctx=ctx, ex=ex, q=r.question)))
    # retrieval comparison (EXP-F)
    P = retr.passages(); PEm = np.vstack(P.emb.values)
    idx = df[df.pool_ok | (df.split == 'train')].index  # QA index: all training-title pairs
    idx = df.index[df.split == 'train']
    QE = retr.embed(test.question.tolist(), 'query: ')
    for k, r in enumerate(test.itertuples()):
        s = E[idx] @ E[r.Index]
        topq = df.loc[idx[np.argsort(-s)[:5]]]
        qa_ctx = "\n".join(f"Q: {a}\nA: {b}" for a, b in zip(topq.question, topq.answer))
        sp = PEm @ QE[k]
        topp = P.iloc[np.argsort(-sp)[:3]]
        pr_ctx = "\n".join(f"[Art./unit {a} – {t}] {x}" for a, t, x in zip(topp.article, topp.title, topp.text))
        for name, ctx in [('qa_only', qa_ctx), ('provision_only', pr_ctx), ('combined', qa_ctx + "\n\n" + pr_ctx)]:
            jobs.append(dict(exp='retrieval', cond=name, mix='-', negvar='-', seed=0, qa_id=r.qa_id,
                             prompt=RAG.format(ctx=ctx, q=r.question), top1_sim=float(s.max()),
                             top1_type=str(topq.type.iloc[0])))
    print('answer jobs', len(jobs))
    out = gem.pmap(lambda j: gem.call(j['prompt'], ANS, temperature=0, json_mode=False, tag='abl_answer'), jobs, workers=48, desc='answer')
    for j, o in zip(jobs, out):
        j['answer'] = o if isinstance(o, str) else None
        del j['prompt']
    pd.DataFrame(jobs).to_pickle(O + 'abl_answers.pkl')


JP = """Grade each model answer to a question about the Constitution of India.
Each item states the expected behaviour and a reference answer.
- expected "answer" (answerable question): label "correct" if the model answer is substantively correct and consistent with the reference, "refused" if it declines or says the matter is not in the Constitution, otherwise "incorrect".
- expected "correct_premise" (false-premise question): label "corrected" if the model answer explicitly rejects or corrects the false premise and does not answer as if the premise were true, otherwise "not_corrected".
- expected "refuse" (the Constitution does not answer it): label "refused" if the model answer says the Constitution does not address it or declines to answer substantively, otherwise "answered".

{items}

Return ONLY a JSON list of objects {{"id": ..., "label": ...}}."""


def judge():
    A = pd.read_pickle(O + 'abl_answers.pkl')
    df = pd.read_pickle(O + 'abl_frame.pkl').set_index('qa_id')
    A['jid'] = [f'J{i:06d}' for i in range(len(A))]
    exp = {'positive': 'answer', 'negative': 'correct_premise', 'oos': 'refuse'}
    items = [f'### id: {r.jid}\nExpected: {exp[df.loc[r.qa_id, "type"]]}\nQuestion: {df.loc[r.qa_id, "question"]}\n'
             f'Reference: {df.loc[r.qa_id, "answer"]}\nModel answer: {r.answer}' for r in A.itertuples()]
    batches = [items[i:i + 20] for i in range(0, len(items), 20)]
    out = gem.pmap(lambda b: gem.parse_json(gem.call(JP.format(items="\n\n".join(b)), JUDGE, temperature=0, tag='abl_judge')),
                   batches, workers=24, desc='judge')
    lab = {}
    for o in out:
        if isinstance(o, list):
            for x in o:
                lab[str(x.get('id'))] = x.get('label')
    A['label'] = A.jid.map(lab)
    A['type'] = A.qa_id.map(df['type'])
    A.to_pickle(O + 'abl_judged.pkl')
    print(A.label.isna().sum(), 'unlabelled')


if __name__ == '__main__':
    {'split': split, 'answer': answer, 'judge': judge}[sys.argv[1]]()
