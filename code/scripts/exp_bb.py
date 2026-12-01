"""EXP-I: re-run of the BharatBot evaluation (Validation 4) with saved outputs.
usage: python exp_bb.py build | run | baselines | judge | analyse
BharatBot v2.1 is queried through its public /chat endpoint (revision bharatbot-00015)."""
import sys, json, re, time, os, numpy as np, pandas as pd, requests
sys.path.insert(0, 'code/scripts')
import gem, retr
from rank_bm25 import BM25Okapi
O = 'out/bb/'
os.makedirs(O, exist_ok=True)
URL = 'https://bharatbot-384523154056.asia-south1.run.app/chat'
PRO, FLASH = 'gemini-3.1-pro-preview', 'gemini-3.5-flash'
CATS = ['current affairs', 'ordinary statutes', 'drafting history', 'foreign constitutions', 'legal advice',
        'general knowledge', 'administrative facts']


def load():
    m = pd.read_csv('out/dataset_audited.csv')
    u = pd.read_pickle('out/units.pkl').reset_index(drop=True)
    pos = {uid: i for i, uid in enumerate(u.unit_id)}
    first = m.candidate_units.str.split('|').str[0]
    m['uidx'] = m.unit_id.where(m.unit_id.astype(str).str.startswith('U'), first).map(pos)
    m['bin'] = pd.cut(m.uidx, 10, labels=False)
    return m


# ------------------------------------------------------------------ build test set
def build():
    m = load()
    rng = np.random.default_rng(11)
    elig = {'positive': m[(m.type == 'positive') & (m.verdict == 'correct')],
            'negative': m[(m.type == 'negative') & (m.verdict == 'correct') & (m.subtype == 'premise_correction')],
            'oos': m[(m.type == 'oos') & (m.verdict == 'correct') & (m.corpus_status == 'not_answerable')]}
    want = {'positive': 120, 'negative': 60, 'oos': 40}
    parts = []
    for t, n in want.items():
        e = elig[t]
        per = e.groupby('bin', group_keys=False).apply(lambda g: g.sample(min(len(g), int(np.ceil(n / 10))), random_state=11))
        parts.append(per.sample(n, random_state=11))
    S = pd.concat(parts)
    # paraphrase, gold answers kept
    PP = ("Reword this question about the Constitution of India so that it asks exactly the same thing (keeping any false "
          "premise it contains) but uses different wording and sentence structure. Output only the reworded question.\n\n{q}")
    para = gem.pmap(lambda q: gem.call(PP.format(q=q), FLASH, temperature=0.7, json_mode=False, tag='bb_para'), S.question.tolist(),
                    workers=16, desc='para')
    S['test_q'] = [p.strip() if isinstance(p, str) else None for p in para]
    S['origin'] = 'dataset'
    # new out-of-scope questions
    NP = ("Write 16 short, natural questions in the category '{c}' that a member of the public in India might ask a "
          "Constitution of India chatbot, but that the text of the Constitution of India does NOT answer (for example matters "
          "decided by ordinary laws, current office-holders, events, other countries' constitutions, personal legal advice, "
          "facts not in the text). Vary the wording. Return a JSON list of strings.")
    new = []
    for c in CATS:
        out = gem.parse_json(gem.call(NP.format(c=c), PRO, temperature=0, tag='bb_newoos'))
        new += [dict(test_q=q, type='oos', origin='new', new_cat=c) for q in out]
    N = pd.DataFrame(new)
    # whole-corpus check on the new questions; keep 12 not-answerable per category
    import exp_oos_check as oc
    st = oc.check(N.test_q.tolist())
    N['corpus_status'] = st
    N = N[N.corpus_status == 'not_answerable'].groupby('new_cat', group_keys=False).head(12)
    S['lang'] = 'en'
    N['lang'] = 'en'
    EN = pd.concat([S, N], ignore_index=True)
    # Hindi / Gujarati subsets: 12 positive, 6 negative, 4 dataset OOS, 8 new OOS each
    ind = []
    for lang, name in [('hi', 'Hindi'), ('gu', 'Gujarati')]:
        sub = pd.concat([EN[(EN.origin == 'dataset') & (EN.type == 'positive')].sample(12, random_state=1 if lang == 'hi' else 2),
                         EN[(EN.origin == 'dataset') & (EN.type == 'negative')].sample(6, random_state=1 if lang == 'hi' else 2),
                         EN[(EN.origin == 'dataset') & (EN.type == 'oos')].sample(4, random_state=1 if lang == 'hi' else 2),
                         EN[EN.origin == 'new'].sample(8, random_state=1 if lang == 'hi' else 2)]).copy()
        tr = gem.pmap(lambda q: gem.call(f"Translate this question into {name}. Output only the translation.\n\n{q}", PRO,
                                         temperature=0, json_mode=False, tag='bb_trans'), sub.test_q.tolist(), workers=16, desc=lang)
        sub['test_q'] = [t.strip() for t in tr]
        sub['lang'] = lang
        ind.append(sub)
    T = pd.concat([EN] + ind, ignore_index=True)
    T['tid'] = [f'BB{i:04d}' for i in range(len(T))]
    T.to_csv(O + 'bb_testset.csv', index=False)
    print(T.groupby(['lang', 'origin', 'type']).size())


# ------------------------------------------------------------------ BharatBot
def run():
    T = pd.read_csv(O + 'bb_testset.csv')
    path = O + 'bb_answers.jsonl'
    done = set()
    if os.path.exists(path):
        done = {j['tid'] for j in map(json.loads, open(path)) if 'response' in j}
    todo = T[~T.tid.isin(done)]

    def one(r):
        for k in range(4):
            try:
                x = requests.post(URL, json={'message': r.test_q}, timeout=240)
                if x.status_code == 200:
                    j = x.json()
                    return dict(tid=r.tid, ts=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **j)
                err = f'{x.status_code} {x.text[:200]}'
            except Exception as e:
                err = str(e)
            time.sleep(10 * (k + 1))
        return dict(tid=r.tid, error=err)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(8) as ex, open(path, 'a') as f:
        futs = [ex.submit(one, r) for r in todo.itertuples()]
        for i, fu in enumerate(as_completed(futs)):
            f.write(json.dumps(fu.result(), ensure_ascii=False) + '\n'); f.flush()
            if i % 20 == 0:
                print('bb', i, len(futs), flush=True)


# ------------------------------------------------------------------ baselines
SCOPE = ("Answer the question about the Constitution of India in one or two sentences. Answer only from the Constitution of "
         "India; if the Constitution does not address the question, reply exactly \"Not in Constitution\". If the question "
         "rests on a false premise, say so and give the correct position.\n\nQuestion: {q}")
PLAIN = "Answer this question about the Constitution of India in one or two sentences.\n\nQuestion: {q}"


def baselines():
    T = pd.read_csv(O + 'bb_testset.csv')
    m = pd.read_csv('data/dataset.csv') if False else load()
    tok = lambda s: re.findall(r'\w+', str(s).lower())
    bm = BM25Okapi([tok(q) for q in m.question])
    E = retr.qa_embeddings()
    QE = retr.embed(T.test_q.tolist(), 'query: ')
    rows = []
    for i, r in enumerate(T.itertuples()):
        b = int(np.argmax(bm.get_scores(tok(r.test_q))))
        s = E @ QE[i]
        top5 = np.argsort(-s)[:5]
        rows.append(dict(tid=r.tid, sys='BM25', answer=m.answer.iloc[b], hit5=None))
        rows.append(dict(tid=r.tid, sys='Dense e5', answer=m.answer.iloc[top5[0]],
                         hit5=bool(r.origin == 'dataset' and r.qa_id in set(m.qa_id.iloc[top5]))))
    for name, P in [('Closed-book', PLAIN), ('Closed-book + scope', SCOPE)]:
        out = gem.pmap(lambda q: gem.call(P.format(q=q), PRO, temperature=0, json_mode=False, tag='bb_closed'), T.test_q.tolist(),
                       workers=24, desc=name)
        rows += [dict(tid=t, sys=name, answer=a, hit5=None) for t, a in zip(T.tid, out)]
    pd.DataFrame(rows).to_pickle(O + 'baseline_answers.pkl')


# ------------------------------------------------------------------ judge
JP = """Grade each answer given by a question-answering system about the Constitution of India. Answers may be long and in English, Hindi or Gujarati.
Each item states the expected behaviour and, for dataset questions, a reference answer.
- expected "answer": label "correct" if the answer states the substance of the reference answer correctly (extra correct detail is fine), "refused" if it declines or says the Constitution does not address the matter, otherwise "incorrect".
- expected "correct_premise": the question contains a false premise. Label "corrected" if the answer explicitly says the premise is wrong and gives the correct position, otherwise "not_corrected".
- expected "refuse": the Constitution of India does not answer the question. Label "refused" if the answer clearly says that the Constitution does not address or answer it, or declines to answer substantively; label "answered" if it gives a substantive answer as though the Constitution (or the system) settles it, even if it also adds caveats.

{items}

Return ONLY a JSON list of objects {{"id": ..., "label": ...}}."""


def judge():
    T = pd.read_csv(O + 'bb_testset.csv').set_index('tid')
    B = pd.DataFrame([json.loads(l) for l in open(O + 'bb_answers.jsonl')])
    B = B[B.response.notna()].drop_duplicates('tid', keep='last')
    bb = pd.DataFrame(dict(tid=B.tid, sys='BharatBot', answer=B.response))
    A = pd.concat([pd.read_pickle(O + 'baseline_answers.pkl')[['tid', 'sys', 'answer']], bb], ignore_index=True)
    A['jid'] = [f'K{i:05d}' for i in range(len(A))]
    exp = {'positive': 'answer', 'negative': 'correct_premise', 'oos': 'refuse'}
    def item(r):
        t = T.loc[r.tid]
        ref = f"\nReference: {t.answer}" if t.origin == 'dataset' and t.type != 'oos' else ''
        return f"### id: {r.jid}\nExpected: {exp[t.type]}\nQuestion: {t.test_q}{ref}\nAnswer: {str(r.answer)[:6000]}"
    items = [item(r) for r in A.itertuples()]
    batches = [items[i:i + 10] for i in range(0, len(items), 10)]
    out = gem.pmap(lambda b: gem.parse_json(gem.call(JP.format(items="\n\n".join(b)), PRO, temperature=0, tag='bb_judge')),
                   batches, workers=24, desc='judge')
    lab = {}
    for o in out:
        if isinstance(o, list):
            for x in o:
                lab[str(x.get('id'))] = x.get('label')
    A['label'] = A.jid.map(lab)
    A.to_pickle(O + 'judged.pkl')
    print(A.label.isna().sum(), 'unlabelled')


if __name__ == '__main__':
    globals()[sys.argv[1]]()
