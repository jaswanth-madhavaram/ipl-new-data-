import os
import faiss
import pickle
import numpy as np
import pandas as pd
import duckdb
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

DELIVERIES_PATH = os.path.join(DATA_DIR, "deliveries.csv")
MATCHES_PATH = os.path.join(DATA_DIR, "matches.csv")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

LLM_MODEL = "tinyllama"

TOP_K = 3

# =========================================================
# LOAD DATA
# =========================================================

print("\nLoading IPL datasets...\n")

deliveries = pd.read_csv(DELIVERIES_PATH)
matches = pd.read_csv(MATCHES_PATH)

print(f"Deliveries rows: {len(deliveries)}")
print(f"Matches rows: {len(matches)}")

# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

print("\nLoading embedding model...\n")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

# =========================================================
# LOAD VECTOR DATABASE
# =========================================================

print("Loading FAISS index...\n")

index = faiss.read_index(INDEX_PATH)

# =========================================================
# LOAD DOCUMENTS
# =========================================================

print("Loading IPL documents...\n")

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
# SQL ANALYTICS ENGINE
# =========================================================

def run_sql_analysis(query):

    query_lower = query.lower()

    try:

        # =================================================
        # TOP SCORERS
        # =================================================

        if (
            "most runs" in query_lower
            or "top scorer" in query_lower
            or "highest runs" in query_lower
        ):

            result = duckdb.sql("""
                SELECT batter,
                SUM(batsman_runs) as runs
                FROM deliveries
                GROUP BY batter
                ORDER BY runs DESC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # BEST STRIKE RATE
        # =================================================

        elif "strike rate" in query_lower:

            result = duckdb.sql("""
                SELECT batter,
                ROUND(
                    SUM(batsman_runs) * 100.0 / COUNT(*),
                    2
                ) as strike_rate
                FROM deliveries
                GROUP BY batter
                HAVING COUNT(*) > 200
                ORDER BY strike_rate DESC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # MOST SIXES
        # =================================================

        elif "most sixes" in query_lower:

            result = duckdb.sql("""
                SELECT batter,
                COUNT(*) as sixes
                FROM deliveries
                WHERE batsman_runs = 6
                GROUP BY batter
                ORDER BY sixes DESC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # MOST FOURS
        # =================================================

        elif "most fours" in query_lower:

            result = duckdb.sql("""
                SELECT batter,
                COUNT(*) as fours
                FROM deliveries
                WHERE batsman_runs = 4
                GROUP BY batter
                ORDER BY fours DESC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # MOST WICKETS
        # =================================================

        elif "most wickets" in query_lower:

            result = duckdb.sql("""
                SELECT bowler,
                COUNT(*) as wickets
                FROM deliveries
                WHERE player_dismissed IS NOT NULL
                GROUP BY bowler
                ORDER BY wickets DESC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # BEST ECONOMY
        # =================================================

        elif "economy" in query_lower:

            result = duckdb.sql("""
                SELECT bowler,
                ROUND(
                    SUM(total_runs) * 6.0 / COUNT(*),
                    2
                ) as economy
                FROM deliveries
                GROUP BY bowler
                HAVING COUNT(*) > 200
                ORDER BY economy ASC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # POWERPLAY ANALYSIS
        # =================================================

        elif "powerplay" in query_lower:

            result = duckdb.sql("""
                SELECT batter,
                ROUND(
                    SUM(batsman_runs) * 100.0 / COUNT(*),
                    2
                ) as powerplay_sr
                FROM deliveries
                WHERE over <= 6
                GROUP BY batter
                HAVING COUNT(*) > 100
                ORDER BY powerplay_sr DESC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # DEATH OVER ANALYSIS
        # =================================================

        elif "death over" in query_lower:

            result = duckdb.sql("""
                SELECT bowler,
                ROUND(
                    SUM(total_runs) * 6.0 / COUNT(*),
                    2
                ) as death_over_economy
                FROM deliveries
                WHERE over >= 16
                GROUP BY bowler
                HAVING COUNT(*) > 100
                ORDER BY death_over_economy ASC
                LIMIT 10
            """).df()

            return result

        # =================================================
        # TEAM TOTALS
        # =================================================

        elif "best batting team" in query_lower:

            result = duckdb.sql("""
                SELECT batting_team,
                SUM(total_runs) as total_runs
                FROM deliveries
                GROUP BY batting_team
                ORDER BY total_runs DESC
                LIMIT 10
            """).df()

            return result

        else:

            return None

    except Exception as e:

        print(f"\nSQL Error: {e}\n")

        return None

# =========================================================
# BUILD PROMPT
# =========================================================

def build_prompt(query, context, sql_context=None):

    prompt = f"""
You are an expert IPL cricket analyst.

Use ONLY the provided cricket data.

Provide:
- tactical insights
- player analysis
- bowling/batting observations
- concise explanations
- statistical reasoning

================================================

VECTOR CONTEXT:

{context}

================================================

SQL ANALYTICS:

{sql_context}

================================================

QUESTION:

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
# MAIN QUERY FUNCTION
# =========================================================

def process_query(query):

    print("\n======================================")
    print("🔍 Retrieving Cricket Knowledge")
    print("======================================\n")

    retrieved_docs = retrieve_documents(query)

    context = "\n".join(retrieved_docs)

    for i, doc in enumerate(retrieved_docs, start=1):

        print(f"========== DOCUMENT {i} ==========")
        print(doc)
        print("\n")

    # =====================================================
    # SQL ANALYSIS
    # =====================================================

    print("======================================")
    print("📊 Running SQL Analytics")
    print("======================================\n")

    sql_result = run_sql_analysis(query)

    sql_context = ""

    if sql_result is not None:

        print(sql_result)

        sql_context = sql_result.to_string()

    else:

        print("No SQL analytics triggered.\n")

    # =====================================================
    # BUILD PROMPT
    # =====================================================

    prompt = build_prompt(
        query,
        context,
        sql_context
    )

    # =====================================================
    # GENERATE RESPONSE
    # =====================================================

    print("\n======================================")
    print("🤖 TinyLlama Generating Analysis")
    print("======================================\n")

    answer = generate_response(prompt)

    return answer

# =========================================================
# MAIN INTERACTIVE LOOP
# =========================================================

def main():

    print("======================================")
    print("🏏 IPL RAG QUERY SYSTEM")
    print("======================================")

    print("\nAsk IPL analytics questions.")
    print("Type 'exit' to quit.\n")

    while True:

        query = input("Ask Question: ")

        if query.lower() == "exit":

            print("\nExiting IPL RAG system...\n")

            break

        try:

            answer = process_query(query)

            print("\n======================================")
            print("🏏 AI IPL ANALYST RESPONSE")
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
