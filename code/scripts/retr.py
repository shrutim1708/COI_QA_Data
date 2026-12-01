"""Shared retrieval: passage index over corpus units (English) and question index over QA pairs."""
import os, re, numpy as np, pandas as pd
O = 'out/'
_model = None


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')
    return _model


def embed(texts, prefix):
    return model().encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def passages(max_chars=1200):
    path = O + 'passages.pkl'
    if os.path.exists(path):
        return pd.read_pickle(path)
    u = pd.read_pickle(O + 'units.pkl')
    rows = []
    for r in u.itertuples():
        text = re.sub(r'[ \t]+', ' ', str(r.description)).strip()
        paras = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
        buf = ''
        k = 0
        for p in paras:
            while len(p) > max_chars:  # very long paragraph
                rows.append((r.unit_id, r.article, str(r.title).strip(), k, p[:max_chars])); k += 1
                p = p[max_chars:]
            if len(buf) + len(p) + 1 > max_chars and buf:
                rows.append((r.unit_id, r.article, str(r.title).strip(), k, buf)); k += 1
                buf = ''
            buf = (buf + '\n' + p).strip()
        if buf or k == 0:
            rows.append((r.unit_id, r.article, str(r.title).strip(), k, buf))
    df = pd.DataFrame(rows, columns=['unit_id', 'article', 'title', 'chunk', 'text'])
    df['emb'] = list(embed([f"{t}. {x}" for t, x in zip(df.title, df.text)], 'passage: '))
    df.to_pickle(path)
    return df


def qa_embeddings():
    return np.load(O + 'q_emb.npy')
