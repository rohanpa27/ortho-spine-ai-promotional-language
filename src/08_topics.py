import os, sys, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, CFG
import numpy as np, pandas as pd, random
random.seed(42); np.random.seed(42)
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
tag = sys.argv[1] if len(sys.argv) > 1 else 'main'          # main | mcs300
mcs = CFG['topics']['min_cluster_size'] if tag == 'main' else CFG['topics']['robust_min_cluster_size']
p = os.path.join(ROOT, 'data/processed/abstracts_scored.parquet')
df = pd.read_parquet(p)
docs = (df.title.fillna('') + '. ' + df.abstract).tolist()
emb_path = os.path.join(ROOT, 'data/interim/embeddings_minilm.npy')
if os.path.exists(emb_path): emb = np.load(emb_path)
else:
    model = SentenceTransformer(CFG['topics']['embedding_model'], device='cpu')
    emb = model.encode(docs, batch_size=CFG['topics']['batch'], show_progress_bar=True, normalize_embeddings=False)
    np.save(emb_path, emb)
    h = model._first_module().auto_model.config.to_dict()
    open(os.path.join(ROOT, 'outputs/logs/embedding_model.txt'), 'w').write(CFG['topics']['embedding_model'] + '\n' + json.dumps(h, default=str)[:2000])
um = UMAP(n_neighbors=CFG['topics']['umap_neighbors'], n_components=CFG['topics']['umap_components'], min_dist=0.0, metric='cosine', random_state=42)
hd = HDBSCAN(min_cluster_size=mcs, min_samples=CFG['topics']['min_samples'], prediction_data=True)
cv = CountVectorizer(stop_words='english', ngram_range=(1, 2), min_df=10)
tm = BERTopic(embedding_model=None, umap_model=um, hdbscan_model=hd, vectorizer_model=cv, calculate_probabilities=False, verbose=True)
topics, _ = tm.fit_transform(docs, embeddings=emb)
topics = tm.reduce_outliers(docs, topics, strategy='embeddings', embeddings=emb)
tm.update_topics(docs, topics=topics, vectorizer_model=cv)
col = 'topic' if tag == 'main' else 'topic_' + tag
df[col] = topics
df.to_parquet(p, index=False)
info = tm.get_topic_info(); info.to_csv(os.path.join(ROOT, f'outputs/tables/topic_info_{tag}.csv'), index=False)
rep = []
for t in sorted(set(topics)):
    if t < 0: continue
    idx = np.where(np.array(topics) == t)[0]
    rep.append(dict(topic=t, n=len(idx), top_terms=', '.join(w for w, _ in tm.get_topic(t)[:10]), example_titles=' || '.join(df.title.iloc[idx[:3]].str[:90])))
pd.DataFrame(rep).to_csv(os.path.join(ROOT, f'outputs/tables/topic_labels_to_edit_{tag}.csv'), index=False)
print(tag, 'topics:', len(rep))
