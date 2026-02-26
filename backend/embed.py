import faiss
import json
import numpy as np
from openai import OpenAI
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"

def load_chunks(path):
    with open(path, "r") as f:
        return [json.loads(line)["text"] for line in f]

def embed_text(texts):
    # API embedding call
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]

def build_faiss_index(embeddings):
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)   # L2 distance search
    index.add(np.array(embeddings).astype("float32"))
    return index

def save_index(index, path):
    faiss.write_index(index, path)

def embed_and_index(chunk_path, index_path, output_meta_path):
    chunks = load_chunks(chunk_path)
    embeddings = embed_text(chunks)

    index = build_faiss_index(embeddings)
    save_index(index, index_path)

    # save metadata
    with open(output_meta_path, "w") as f:
        for i, text in enumerate(chunks):
            f.write(json.dumps({"id": i, "text": text}) + "\n")

    print("FAISS index + metadata ready.")

if __name__ == "__main__":
    embed_and_index("data/chunks.jsonl", "data/faiss.index", "data/meta.jsonl")