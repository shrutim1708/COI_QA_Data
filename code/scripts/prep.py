"""Build cleaned dataset with IDs, unit table and title->unit mapping."""
import pandas as pd, json, re
D='data/'; O='out/'
df=pd.read_csv(D+'dataset.csv')
# repair the two malformed records documented in the paper
m=df.question.isna() & df['Unnamed: 5'].notna()
df.loc[m,'question']=df.loc[m,'Unnamed: 5']
df=df.drop(columns=['Unnamed: 5'])
df.loc[df.type=='why','type']='positive'
def cat(q):
    for w in ["What","How","Why","When","Where","Who"]:
        if str(q).strip().lower().startswith(w.lower()): return w
    return 'Other'
df['question_category']=df.question.map(cat)
df.insert(0,'qa_id',[f'COI-QA-{i+1:05d}' for i in range(len(df))])
units=pd.read_excel(D+'corpus.xlsx','translated_constitution_ALL_ROW')
units['unit_id']=[f'U{i:03d}' for i in range(len(units))]
title2units=units.groupby('title')['unit_id'].apply(list).to_dict()
df['candidate_units']=df.source.map(lambda s: title2units.get(s,[]))
df.to_csv(O+'dataset_clean.csv',index=False)
units.to_pickle(O+'units.pkl')
json.dump(title2units,open(O+'title2units.json','w'),ensure_ascii=False,indent=0)
print(df.type.value_counts().to_dict(), df.question_category.value_counts().to_dict())
print('sources not in corpus titles:', sorted(set(df.source)-set(title2units))[:10], len(set(df.source)-set(title2units)))
print('units',len(units),'distinct titles',len(title2units),'titles w/ >1 unit',sum(len(v)>1 for v in title2units.values()))
print(units[['article','title']].head(8).to_string())
