import pandas as pd, json, re, difflib
O='out/'
df=pd.read_csv(O+'dataset_clean.csv'); units=pd.read_pickle(O+'units.pkl')
norm=lambda s: re.sub(r'\s+',' ',str(s).replace('_',' ')).strip().lower()
units['ntitle']=units.title.map(norm)
t2u=units.groupby('ntitle')['unit_id'].apply(list).to_dict()
manual={'emoluments and salaries':['U466'],'forms of oaths or affirmations':['U467'],
        'allocation of seats in the council of states':['U468'],
        'formation of an autonomous state comprising certain tribal areas in assam':None,
        'power of governor to grant pardons':None,
        'votes on account, votes of credit and bird grants':None}
def resolve(s):
    n=norm(s)
    if n in t2u: return t2u[n],'exact'
    if manual.get(n): return manual[n],'manual'
    c=difflib.get_close_matches(n,list(t2u),n=1,cutoff=0.5)
    return (t2u[c[0]],'fuzzy:'+c[0]) if c else ([],'none')
res={s:resolve(s) for s in df.source.unique()}
for s,(u,how) in res.items():
    if how!='exact': print(f'{s[:70]!r:75} -> {u} ({how[:60]})')
df['candidate_units']=df.source.map(lambda s: '|'.join(res[s][0]))
df['n_candidate_units']=df.source.map(lambda s: len(res[s][0]))
df.to_csv(O+'dataset_clean.csv',index=False)
units.to_pickle(O+'units.pkl')
print('unresolved:',(df.n_candidate_units==0).sum(),' ambiguous pairs (>1 unit):',(df.n_candidate_units>1).sum(),
      ' titles>1 unit used:',df[df.n_candidate_units>1].source.nunique())
