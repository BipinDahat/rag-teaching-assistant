import requests
import os
import json
import pandas as pd
import joblib

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json()["embeddings"]

json_folder = r"C:\My_project\video_project\rag-teaching-assistant\jsons"
json_files = os.listdir(json_folder)

rows = []
chunk_id = 0

for jf in json_files:
    with open(f"{json_folder}/{jf}", encoding="utf-8") as f:
        content = json.load(f)

    print("Embedding:", jf)

    embeddings = create_embedding([c["text"] for c in content["chunks"]])

    for i, chunk in enumerate(content["chunks"]):
        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]
        rows.append(chunk)
        chunk_id += 1

df = pd.DataFrame(rows)
joblib.dump(df, "embeddings.joblib")

print("\nEmbeddings saved → embeddings.joblib")
