import requests
import os
import json
import pandas as pd
import joblib
import time

# ===============================
# CONFIG
# ===============================
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "bge-m3"
TIMEOUT = 120

JSON_FOLDER = r"C:\My_project\video_project\rag-teaching-assistant\jsons"
OUTPUT_FILE = "embeddings.joblib"


# ===============================
# EMBEDDING FUNCTION
# ===============================
def create_embedding(text: str):
    r = requests.post(
        OLLAMA_EMBED_URL,
        json={
            "model": EMBED_MODEL,
            "prompt": text
        },
        timeout=TIMEOUT
    )

    r.raise_for_status()
    data = r.json()

    if "embedding" not in data:
        raise RuntimeError(f"Invalid embedding response: {data}")

    return data["embedding"]


# ===============================
# MAIN PIPELINE
# ===============================
rows = []
chunk_id = 0

json_files = os.listdir(JSON_FOLDER)

for jf in json_files:
    if not jf.endswith(".json"):
        continue

    path = os.path.join(JSON_FOLDER, jf)

    with open(path, encoding="utf-8") as f:
        content = json.load(f)

    print(f"\nEmbedding file: {jf}")

    for chunk in content["chunks"]:
        text = chunk["text"].strip()

        # Skip useless chunks
        if len(text) < 20:
            continue

        try:
            embedding = create_embedding(text)
        except Exception as e:
            print("❌ Failed embedding chunk:", e)
            continue

        row = {
            "chunk_id": chunk_id,
            "number": chunk["number"],
            "title": chunk["title"],
            "start": chunk["start"],
            "end": chunk["end"],
            "text": text,
            "embedding": embedding
        }

        rows.append(row)
        chunk_id += 1

        # Prevent Ollama overload
        time.sleep(0.05)

print("\nBuilding DataFrame...")
df = pd.DataFrame(rows)

print("Saving embeddings →", OUTPUT_FILE)
joblib.dump(df, OUTPUT_FILE)

print("\n✅ Embedding pipeline completed successfully")
print(f"Total chunks embedded: {len(df)}")
