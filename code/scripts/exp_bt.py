"""EXP-H: back-translation check of the multilingual corpus (20 units per language, chrF vs English)."""
import sys, numpy as np, pandas as pd, sacrebleu
sys.path.insert(0,'code/scripts'); import gem
O='out/'
u=pd.read_pickle(O+'units_corrected.pkl')
L=[c[12:] for c in u.columns if c.startswith('description_')]
ok=u[u.description.astype(str).str.len().between(200,2500)]
rng=np.random.default_rng(0); sample=ok.iloc[rng.choice(len(ok),20,replace=False)]
NAMES={'Meiteilon_Manipuri':'Manipuri (Meetei Mayek)','Odia_Oriya':'Odia','Punjabi_Gurmukhi':'Punjabi'}
jobs=[(lang,r.unit_id) for lang in L for r in sample.itertuples()]
def run(j):
    lang,uid=j; r=u[u.unit_id==uid].iloc[0]
    p=(f"Translate the following {NAMES.get(lang,lang)} text into English. Translate faithfully and completely; output only the English translation.\n\n{r['description_'+lang]}")
    hyp=gem.call(p,'gemini-3.5-flash',temperature=0,json_mode=False,tag='backtrans')
    return dict(language=lang,unit_id=uid,article=r.article,chrf=sacrebleu.sentence_chrf(hyp,[str(r.description)]).score,hyp=hyp)
out=gem.pmap(run,jobs,workers=24,desc='bt')
d=pd.DataFrame([o for o in out if 'chrf' in o]); d.to_csv(O+'backtranslation.csv',index=False)
s=d.groupby('language').chrf.agg(['mean','median','min','count']).round(1).sort_values('mean'); print(s.to_string()); s.to_csv(O+'backtranslation_summary.csv')
