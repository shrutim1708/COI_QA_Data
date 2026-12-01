"""EXP-A/B: full-dataset audit (correctness, label consistency, fluency, supporting unit and evidence span)
and a separate negative-subtyping pass. Judge model is configurable.
usage: python exp_audit.py JUDGE_MODEL [limit_sources]"""
import sys, json, pandas as pd
sys.path.insert(0, 'code/scripts')
import gem

JUDGE = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
O = 'out/'
df = pd.read_csv(O + 'dataset_flags.csv')
units = pd.read_pickle(O + 'units.pkl').set_index('unit_id')

AUDIT = """You are auditing a synthetic question-answer dataset built from the Constitution of India.
Judge each item ONLY against the constitutional text supplied below (one or more units, each with an ID).

Answer types:
- "positive": the answer must be correct and supported by the supplied text.
- "negative": the question contains a false premise; a CORRECT negative answer explicitly rejects the false premise and states the correct position supported by the text. An answer that accepts the false premise, or gives a wrong/misleading answer, is incorrect.
- "oos": the supplied text does not answer the question; the correct answer is "Not in Constitution". It is incorrect if the supplied text does answer the question.

For every item return:
- "id": the item id
- "verdict": "correct", "partial" (correct but incomplete or with a minor inaccuracy) or "incorrect", judged for the item's CLAIMED type
- "label_consistent": true if the claimed type matches what the question and answer actually are, else false
- "fluent": true if question and answer are grammatical and clear
- "unit_id": the ID of the unit that supports (or should support) the answer, or "none"
- "evidence": a verbatim span of at most 40 words copied from that unit that supports your verdict, or "" if none
- "reason": at most 20 words

CONSTITUTIONAL TEXT:
{units}

ITEMS:
{items}

Return ONLY a JSON list with one object per item."""

SUBTYPE = """The following items are "negative" items from a question-answer dataset about the Constitution of India.
Each was meant to contain a false premise. Classify each item, using ONLY the constitutional text supplied, as:
- "premise_correction": the answer explicitly rejects or corrects the false premise and states the correct position;
- "distractor": the answer accepts the false premise or gives a plausible but wrong/misleading answer;
- "mislabelled_positive": the question has no false premise and the answer is a correct positive answer.

CONSTITUTIONAL TEXT:
{units}

ITEMS:
{items}

Return ONLY a JSON list of objects {{"id": ..., "subtype": ..., "reason": "<=15 words"}}."""


def unit_block(uids):
    out = []
    for u in uids:
        r = units.loc[u]
        out.append(f"[{u}] Article/unit {r.article} — {str(r.title).strip()}\n{str(r.description).strip()}")
    return "\n\n".join(out)


def item_block(sub, with_type=True):
    lines = []
    for r in sub.itertuples():
        t = f' | claimed type: {r.type}' if with_type else ''
        lines.append(f'{{"id": "{r.qa_id}"{t}}}\nQ: {r.question}\nA: {r.answer}')
    return "\n\n".join(lines)


def batches(frame, size=20):
    jobs = []
    for src, g in frame.groupby('source', sort=False):
        uids = g.candidate_units.iloc[0].split('|')
        for i in range(0, len(g), size):
            jobs.append((uids, g.iloc[i:i + size]))
    return jobs


def run_job(job, template, tag, with_type=True):
    uids, sub = job
    p = template.format(units=unit_block(uids), items=item_block(sub, with_type))
    res = gem.parse_json(gem.call(p, JUDGE, temperature=0, tag=tag))
    got = {str(x.get('id')): x for x in res}
    return [dict(qa_id=q, **{k: v for k, v in got.get(q, {'missing': True}).items() if k != 'id'}) for q in sub.qa_id]


if __name__ == '__main__':
    frame = df
    if LIMIT:
        keep = frame.source.drop_duplicates().head(LIMIT)
        frame = frame[frame.source.isin(keep)]
    jobs = batches(frame)
    print('audit jobs', len(jobs), 'judge', JUDGE)
    out = gem.pmap(lambda j: run_job(j, AUDIT, 'audit'), jobs, workers=16, desc="audit")
    rows = [x for o in out if isinstance(o, list) for x in o]
    errs = [o for o in out if isinstance(o, dict)]
    pd.DataFrame(rows).to_csv(O + f'audit_{JUDGE}.csv', index=False)
    print('audited', len(rows), 'errors', len(errs), errs[:2])
    neg = frame[frame.type == 'negative']
    jobs = batches(neg, 25)
    out = gem.pmap(lambda j: run_job(j, SUBTYPE, 'subtype', with_type=False), jobs, workers=16, desc="subtype")
    rows = [x for o in out if isinstance(o, list) for x in o]
    pd.DataFrame(rows).to_csv(O + f'subtype_{JUDGE}.csv', index=False)
    print('subtyped', len(rows))
