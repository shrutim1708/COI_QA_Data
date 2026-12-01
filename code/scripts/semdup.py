import pandas as pd, numpy as np
from sentence_transformers import SentenceTransformer
O='out/'
df=pd.read_csv(O+'dataset_flags.csv')
m=SentenceTransformer('intfloat/multilingual-e5-small',device='cpu')
E=m.encode(['query: '+q for q in df.question.astype(str)],batch_size=128,normalize_embeddings=True,show_progress_bar=False)
np.save(O+'q_emb.npy',E)
S=E@E.T; np.fill_diagonal(S,0)
res={}
for th in [0.95,0.97,0.98]:
    iu=np.argwhere(np.triu(S>th,1))
    res[th]=(len(iu), len(set(iu[:,1])))
    print(th,'pairs',len(iu),'rows flagged (later occurrence)',len(set(iu[:,1])))
iu=np.argwhere(np.triu(S>0.95,1))
ex=[(df.question[a],df.question[b],round(float(S[a,b]),3),df.type[a],df.type[b]) for a,b in iu[:400]]
same_src=sum(df.source[a]==df.source[b] for a,b in iu)
print('same-source share',same_src,'/',len(iu))
import random; random.seed(1)
for e in random.sample(ex,8): print(e)
df['flag_semantic_duplicate']=False
df.loc[sorted(set(iu[:,1])),'flag_semantic_duplicate']=True
df.to_csv(O+'dataset_flags.csv',index=False)
