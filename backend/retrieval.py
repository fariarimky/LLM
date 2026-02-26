import faiss
import numpy as np
import json
from openai import OpenAI
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"

def load_index(index_path):
    return faiss.read_index(index_path)

def load_metadata(meta_path):
    meta = {}
    with open(meta_path, "r") as f:
        for line in f:
            obj = json.loads(line)
            meta[obj["id"]] = obj["text"]
    return meta

def embed_query(query):
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=query
    )
    return np.array(resp.data[0].embedding).astype("float32").reshape(1, -1)

def search(index, query_vector, k=5):
    distances, ids = index.search(query_vector, k)
    return ids[0], distances[0]

def retrieve(query, index_path="data/faiss.index", meta_path="data/meta.jsonl"):
    index = load_index(index_path)
    meta = load_metadata(meta_path)

    q_vec = embed_query(query)
    ids, dists = search(index, q_vec)

    results = []
    for i, dist in zip(ids, dists):
        if i == -1:
            continue
        results.append({
            "id": int(i),
            "distance": float(dist),
            "text": meta[i]
        })
    return results

if __name__ == "__main__":
    res = retrieve("What does the document say about safety regulations?")
    for r in res:
        print(r["id"], r["distance"], r["text"][:120])