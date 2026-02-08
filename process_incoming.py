import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests
import json

# ===============================
# CONFIG
# ===============================
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

EMBED_MODEL = "bge-m3"
LLM_MODEL = "llama3"


EMBED_TIMEOUT = 60
LLM_TIMEOUT = 180

TOP_K = 5
SIMILARITY_THRESHOLD = 0.25


# ===============================
# LOAD EMBEDDINGS
# ===============================
df = joblib.load("embeddings.joblib")
embedding_matrix = np.vstack(df["embedding"].values)


# ===============================
# EMBEDDING
# ===============================
def create_embedding(text: str):
    r = requests.post(
        OLLAMA_EMBED_URL,
        json={
            "model": EMBED_MODEL,
            "prompt": text
        },
        timeout=EMBED_TIMEOUT
    )
    r.raise_for_status()
    data = r.json()

    if "embedding" not in data:
        raise RuntimeError(data)

    return np.array(data["embedding"])


# ===============================
# CHAT INFERENCE (STREAMING)
# ===============================
def inference(prompt: str):
    r = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "stream": True
        },
        timeout=LLM_TIMEOUT,
        stream=True
    )

    r.raise_for_status()

    full_answer = ""

    for line in r.iter_lines():
        if not line:
            continue

        try:
            obj = json.loads(line.decode("utf-8"))
        except:
            continue

        if "message" in obj and "content" in obj["message"]:
            full_answer += obj["message"]["content"]

    if not full_answer:
        raise RuntimeError("Empty response from DeepSeek")

    return full_answer.strip()


# ===============================
# QUERY LOOP
# ===============================
incoming_query = input("Ask a Question: ").strip()

if not incoming_query:
    print("Empty query.")
    exit()

question_embedding = create_embedding(incoming_query)

similarities = cosine_similarity(
    embedding_matrix,
    [question_embedding]
).flatten()

best_score = similarities.max()

if best_score < SIMILARITY_THRESHOLD:
    print("\nThis question is outside the course content.")
    exit()

top_idx = similarities.argsort()[::-1][:TOP_K]
selected = df.loc[top_idx]

prompt = f"""
You are a Data Science Teaching Assistant.

Use ONLY the transcript chunks below.

{selected[['title','number','start','end','text']].to_json(orient='records')}

User Question: "{incoming_query}"

Rules:
- Answer only from the content above
- Mention lecture number and timestamp
- If not answerable, say it is outside the course
"""

response = inference(prompt)

print("\nANSWER:\n")
print(response)
