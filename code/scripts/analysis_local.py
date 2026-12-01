"""Local (no-API) analyses requested in the review."""
import pandas as pd, numpy as np, json, re, itertools
from collections import Counter
O = 'out/'
D = 'data/'
res = {}
df = pd.read_csv(O + 'dataset_clean.csv')
units = pd.read_pickle(O + 'units.pkl')

# ---------- 1. 6x3 cross-tab ----------
ct = pd.crosstab(df.question_category, df.type).reindex(
    index=['What', 'How', 'Why', 'Who', 'Where', 'When'], columns=['positive', 'negative', 'oos'])
ct['Total'] = ct.sum(1)
ct.loc['Total'] = ct.sum()
ct.to_csv(O + 'crosstab_6x3.csv')
res['crosstab'] = ct.to_dict()
print(ct)
# target per-cell expected under independence (quota design) for comparison
row_share = ct.loc[['What', 'How', 'Why', 'Who', 'Where', 'When'], 'Total'] / len(df)
print((ct.loc[['What', 'How', 'Why', 'Who', 'Where', 'When'], ['positive', 'negative', 'oos']]
       .div(ct.loc[['What', 'How', 'Why', 'Who', 'Where', 'When'], 'Total'], axis=0) * 100).round(1))

# ---------- 2. duplicates: exact and character-level Jaccard ----------
qn = df.question.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
exact_groups = qn[qn.duplicated(keep=False)]
res['exact_dup_strings'] = int(exact_groups.nunique())
res['exact_dup_rows'] = int(len(exact_groups))
print('exact duplicate question strings', res['exact_dup_strings'], 'rows', res['exact_dup_rows'])


def shingles(s, n=3):
    s = re.sub(r'\s+', ' ', s.lower()).strip()
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


# Jaccard over character 3-gram sets, compared within the same source provision (where duplicates arise)
sh = [shingles(q) for q in df.question]
jac_pairs = []
for src, idx in df.groupby('source').groups.items():
    idx = list(idx)
    for a, b in itertools.combinations(idx, 2):
        A, B = sh[a], sh[b]
        j = len(A & B) / len(A | B)
        if j > 0.85:
            jac_pairs.append((a, b, j))
flag = set(b for a, b, j in jac_pairs)  # flag later occurrence
res['jaccard_char3_gt085_pairs'] = len(jac_pairs)
res['jaccard_char3_gt085_flagged_rows'] = len(flag)
# cross-provision exact duplicates
cross = df.assign(qn=qn).groupby('qn').source.nunique()
res['exact_dup_across_provisions'] = int((cross > 1).sum())
print('char-3gram Jaccard>0.85 pairs', len(jac_pairs), 'flagged rows', len(flag), 'cross-provision dup strings', res['exact_dup_across_provisions'])
df['flag_near_duplicate'] = [i in flag for i in range(len(df))]

# ---------- 3. other QC flags ----------
df['answer_len'] = df.answer.astype(str).str.len()
df['flag_long_answer'] = df.answer_len > 200
df['flag_oos_nonstandard'] = (df.type == 'oos') & (df.answer.str.strip().str.rstrip('.') != 'Not in Constitution')
df['flag_non_oos_says_not_in_constitution'] = (df.type != 'oos') & df.answer.str.contains('Not in Constitution', case=False)
df['flag_source_unmatched'] = df.n_candidate_units == 0
df['flag_ambiguous_source'] = df.n_candidate_units > 1
for c in [c for c in df.columns if c.startswith('flag_')]:
    res[c] = int(df[c].sum())
    print(c, int(df[c].sum()))
res['answer_len_mean'] = float(df.answer_len.mean()); res['answer_len_median'] = float(df.answer_len.median())
res['answer_len_by_type'] = df.groupby('type').answer_len.describe()[['mean', '50%', '25%', '75%']].round(1).to_dict()
print(df.groupby('type').answer_len.describe())
df.to_csv(O + 'dataset_flags.csv', index=False)

# ---------- 4. coverage: units ----------
cand = df.candidate_units.str.split('|')
covered = set(itertools.chain.from_iterable(cand))
units['has_candidate_qa'] = units.unit_id.isin(covered)
unc = units[~units.has_candidate_qa][['unit_id', 'article', 'title']]
unc.to_csv(O + 'units_without_qa.csv', index=False)
res['units_with_candidate_qa'] = int(units.has_candidate_qa.sum())
res['units_without_qa'] = len(unc)
print('units without any QA pair:', len(unc))
print(unc.to_string())
# schedules
sched = units[units.article.astype(str).str.contains('SCHEDULE')]
res['schedules_covered'] = sched[sched.has_candidate_qa].article.tolist()
res['schedules_not_covered'] = sched[~sched.has_candidate_qa].article.tolist()
print('schedules not covered', res['schedules_not_covered'])
# titles shared by several units
amb = units.groupby('ntitle').unit_id.count()
res['titles_shared'] = int((amb > 1).sum())
res['units_with_shared_title'] = int(amb[amb > 1].sum())

# ---------- 5. Part XIII check ----------
def artnum(a):
    m = re.match(r'(\d+)', str(a))
    return int(m.group(1)) if m else None
units['artnum'] = units.article.map(artnum)
p13 = units[(units.artnum >= 301) & (units.artnum <= 307)]
res['part_xiii_units'] = p13[['unit_id', 'article', 'title', 'has_candidate_qa']].to_dict('records')
print(p13[['article', 'title', 'has_candidate_qa']])

json.dump(res, open(O + 'analysis_local.json', 'w'), indent=1, default=str)
