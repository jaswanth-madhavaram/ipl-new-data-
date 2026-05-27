import os
import faiss
import pickle
import numpy as np
import ollama

from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# =========================================================
# CONFIG
# =========================================================

INDEX_PATH = os.path.join(VECTORSTORE_DIR, "ipl_faiss.index")
DOCS_PATH = os.path.join(VECTORSTORE_DIR, "documents.pkl")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

LLM_MODEL = "tinyllama"

TOP_K = 3

# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

print("\nLoading embedding model...\n")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

# =========================================================
# LOAD FAISS INDEX
# =========================================================

print("Loading FAISS index...\n")

index = faiss.read_index(INDEX_PATH)

# =========================================================
# LOAD DOCUMENTS
# =========================================================

print("Loading documents...\n")

with open(DOCS_PATH, "rb") as f:

    documents = pickle.load(f)

print(f"Loaded {len(documents)} documents\n")

# =========================================================
# RETRIEVAL FUNCTION
# =========================================================

def retrieve_documents(query, top_k=TOP_K):

    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_docs = []

    for idx in indices[0]:

        retrieved_docs.append(documents[idx])

    return retrieved_docs

# =========================================================
# PROMPT BUILDER
# =========================================================

def build_prompt(query, context):

    prompt = f"""
You are an expert IPL cricket analyst.

Use ONLY the provided cricket context.

Do not make up statistics.

Provide:
- player insights
- tactical observations
- statistical reasoning
- concise explanations

================================================

CRICKET CONTEXT:

{context}

================================================

USER QUESTION:

{query}

================================================

ANSWER:
"""

    return prompt

# =========================================================
# GENERATE RESPONSE
# =========================================================

def _extract_ollama_content(response):

    if isinstance(response, dict):
        if 'message' in response and isinstance(response['message'], dict):
            return response['message'].get('content', '')

        if 'choices' in response and response['choices']:
            choice = response['choices'][0]
            if isinstance(choice, dict):
                if 'message' in choice and isinstance(choice['message'], dict):
                    return choice['message'].get('content', '')
                if 'content' in choice:
                    return choice.get('content', '')

    return str(response)


def generate_response(prompt):

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return _extract_ollama_content(response)

# =========================================================
# MAIN RAG PIPELINE
# =========================================================

def ask_question(query):

    print("\nRetrieving relevant IPL knowledge...\n")

    retrieved_docs = retrieve_documents(query)

    context = "\n".join(retrieved_docs)

    print("Retrieved Documents:\n")

    for i, doc in enumerate(retrieved_docs, start=1):

        print(f"========== DOCUMENT {i} ==========")
        print(doc)
        print("\n")

    prompt = build_prompt(query, context)

    print("Generating AI cricket analysis...\n")

    answer = generate_response(prompt)

    return answer

# =========================================================
# INTERACTIVE CHAT LOOP
# =========================================================

def main():

    print("======================================")
    print("🏏 IPL RAG Analytics System")
    print("======================================")

    print("\nType 'exit' to quit.\n")

    while True:

        query = input("Ask IPL Question: ")

        if query.lower() == "exit":

            print("\nExiting IPL RAG system...\n")

            break

        try:

            answer = ask_question(query)

            print("\n======================================")
            print("🤖 AI IPL ANALYST")
            print("======================================\n")

            print(answer)

            print("\n")

        except Exception as e:

            print(f"\nError: {e}\n")

# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()
