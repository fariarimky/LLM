import os
import json
from pypdf import PdfReader
import re
import tiktoken

CHUNK_SIZE = 300       # tokens per chunk (ideal for RAG)
CHUNK_OVERLAP = 60     # overlap to maintain context

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def clean_text(text):
    text = re.sub(r"\s+", " ", text)        # normalize whitespace
    text = text.replace("\x00", "")         # remove null bytes
    return text.strip()

def tokenize_text(text, enc):
    return enc.encode(text)

def chunk_text(text):
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = tokenize_text(text, enc)

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + CHUNK_SIZE
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)

        chunks.append(chunk_text)
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks

def save_chunks(chunks, output_path):
    with open(output_path, "w") as f:
        for i, chunk in enumerate(chunks):
            record = {
                "id": i,
                "text": chunk
            }
            f.write(json.dumps(record) + "\n")

def ingest_pdf(pdf_path, output_path):
    raw = load_pdf(pdf_path)
    cleaned = clean_text(raw)
    chunks = chunk_text(cleaned)
    save_chunks(chunks, output_path)
    print(f"Ingested {len(chunks)} chunks → saved to {output_path}")

if __name__ == "__main__":
    ingest_pdf("data/Sample.pdf", "data/chunks.jsonl")