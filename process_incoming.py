import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests

df = joblib.load("embeddings.joblib")

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json()["embeddings"]

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3",      # free LLM
        "prompt": prompt,
        "stream": False
    })
    return r.json()

incoming_query = input("Ask a Question: ")

question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(
    np.vstack(df["embedding"]),
    [question_embedding]
).flatten()

top_k = 5
best_idx = similarities.argsort()[::-1][:top_k]
selected = df.loc[best_idx]

prompt = f"""
You are a **Data Science Teaching Assistant**.
Below are transcript chunks from my course:

{selected[["title","number","start","end","text"]].to_json(orient="records")}

------------------------

User Question: "{incoming_query}"

Your task:
1. Answer ONLY using the course content above.
2. Mention **which lecture number** and **timestamp** contains the answer.
3. If user asks something outside the course, say:
   "This question is outside the course content."
"""

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]

print("\nANSWER:\n", response)

with open("response.txt", "w") as f:
    f.write(response)
