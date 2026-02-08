import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import json
import os
from sklearn.metrics.pairwise import cosine_similarity

# ===============================
# CONFIG
# ===============================
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_GEN_URL = "http://localhost:11434/api/generate"

EMBED_MODEL = "bge-m3"
LLM_MODEL = "llama3"

EMBED_TIMEOUT = 60
LLM_TIMEOUT = 90

TOP_K = 3
SIMILARITY_THRESHOLD = 0.25

VIDEO_FOLDER = "videos"


# ===============================
# LOAD EMBEDDINGS
# ===============================
@st.cache_resource
def load_embeddings():
    df = joblib.load("embeddings.joblib")
    df["embedding"] = df["embedding"].apply(np.array)
    matrix = np.vstack(df["embedding"].values)
    return df, matrix


df, embedding_matrix = load_embeddings()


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
# FAST GENERATION (LLAMA3)
# ===============================
def generate_answer(prompt: str):
    r = requests.post(
        OLLAMA_GEN_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=LLM_TIMEOUT
    )
    r.raise_for_status()
    return r.json()["response"]


def sec_to_mmss(sec):
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


# ===============================
# UI
# ===============================
st.title("AI Teaching Assistant")

query = st.text_input("Ask a question")

if st.button("Get Answer"):

    if not query.strip():
        st.warning("Enter a question")
        st.stop()

    with st.spinner("Embedding question..."):
        q_emb = create_embedding(query)

    similarities = cosine_similarity(
        embedding_matrix,
        [q_emb]
    ).flatten()

    best_score = similarities.max()

    if best_score < SIMILARITY_THRESHOLD:
        st.error("This question is outside the course content.")
        st.stop()

    idx = similarities.argsort()[::-1][:TOP_K]
    retrieved = df.loc[idx]

    prompt = f"""
You are a Data Science Teaching Assistant.

Use ONLY the transcript chunks below.

{retrieved[['title','number','start','end','text']].to_json(orient='records')}

User Question: "{query}"

Rules:
- Answer only from the content above
- Mention lecture number and timestamp
- If not answerable, say it is outside the course
"""

    with st.spinner("Generating answer..."):
        answer = generate_answer(prompt)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")

    for _, row in retrieved.iterrows():
        lecture_num = str(row["number"])
        start_time = int(row["start"])

        st.markdown(
            f"**Lecture {lecture_num}: {row['title']}**  \n"
            f"Time: `{sec_to_mmss(row['start'])} → {sec_to_mmss(row['end'])}`"
        )

        video_file = None
        for f in os.listdir(VIDEO_FOLDER):
            if f.startswith(lecture_num) and f.endswith(".mp4"):
                video_file = os.path.join(VIDEO_FOLDER, f)
                break

        if video_file:
            st.video(video_file, start_time=start_time)
        else:
            st.warning("Video file not found for this lecture.")

        st.write(row["text"])
        st.divider()
