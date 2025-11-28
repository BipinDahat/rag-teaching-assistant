import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# CONFIG
# ---------------------------
EMBED_MODEL = "bge-m3"
LLM_MODEL = "deepseek-r1"     # Use your working LLM
TOP_K = 5                     # Number of chunks to retrieve
# ---------------------------

# Load embeddings
@st.cache_resource
def load_embeddings():
    df = joblib.load("embeddings.joblib")
    return df

df = load_embeddings()

# Embedding function
def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": EMBED_MODEL,
        "input": text_list
    })
    return r.json()["embeddings"]

# LLM inference function
def generate_answer(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    })
    output = r.json()
    return output.get("response", "⚠️ No response from model")

# Streamlit UI
st.title("🎓 AI Teaching Assistant (RAG Powered)")
st.write("Ask questions from your course videos!")

query = st.text_input("Enter your question:")

if st.button("Get Answer"):
    if query.strip() == "":
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            # ---------------------------
            # 1. Embed the question
            # ---------------------------
            q_embedding = create_embedding([query])[0]

            # ---------------------------
            # 2. Compute similarity
            # ---------------------------
            similarities = cosine_similarity(
                np.vstack(df["embedding"].values), 
                [q_embedding]
            ).flatten()

            top_idx = similarities.argsort()[::-1][:TOP_K]
            retrieved = df.loc[top_idx]

            # ---------------------------
            # 3. Build Prompt
            # ---------------------------
            chunks_json = retrieved[["title","number","start","end","text"]].to_json(orient="records")

            prompt = f"""
You are a helpful Data Science Teaching Assistant. Use only the following chunks to answer:

{chunks_json}

User Question: "{query}"

Rules:
1. Cite which lecture & timestamp contains the answer.
2. Answer in a human, friendly way.
3. If question is outside the course, say: "This is outside the course content."
"""

            # ---------------------------
            # 4. Generate answer
            # ---------------------------
            answer = generate_answer(prompt)

        # ---------------------------
        # Display answer
        # ---------------------------
        st.subheader("💡 Answer")
        st.write(answer)

        # ---------------------------
        # Display Sources
        # ---------------------------
        st.subheader("📚 Source Chunks Used")

        for _, row in retrieved.iterrows():
            with st.expander(f"Lecture {row['number']} — {row['title']}"):
                st.write(f"**Timestamp:** {row['start']}s → {row['end']}s")
                st.write(row["text"])
