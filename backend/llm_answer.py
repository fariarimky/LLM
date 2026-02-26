from openai import OpenAI
client = OpenAI()
from retrieval import retrieve

LLM_MODEL = "gpt-4o-mini"

def build_prompt(query, documents):
    context = "\n\n".join([f"[chunk {d['id']}] {d['text']}" for d in documents])

    return f"""
You are a factual assistant. Use ONLY the context below.

### CONTEXT:
{context}

### USER QUESTION:
{query}

### INSTRUCTIONS:
- Use only provided chunks.
- Cite using [chunk id].
- If unsure, say "I don't know".

Answer:
"""

def answer_query(query):
    docs = retrieve(query)

    prompt = build_prompt(query, docs)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

if __name__ == "__main__":
    print(answer_query("Give a summary of chapter 2."))