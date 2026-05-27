import os
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import pickle
import duckdb
import ollama

from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="IPL RAG Analytics",
    page_icon="🏏",
    layout="wide"
)

st.title("🏏 IPL RAG Analytics System")
st.write("Ask anything about IPL statistics, players, teams, venues, and matchups.")

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    deliveries = pd.read_csv(
        os.path.join(DATA_DIR, "deliveries.csv")
    )
    matches = pd.read_csv(
        os.path.join(DATA_DIR, "matches.csv")
    )

    return deliveries, matches


deliveries, matches = load_data()

# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "BAAI/bge-small-en-v1.5"
    )

    return model


embedding_model = load_embedding_model()

# =========================================================
# BUILD DOCUMENTS
# =========================================================

@st.cache_resource
def build_documents():

    documents = []

    batters = deliveries['batter'].dropna().unique()

    for batter in batters:

        batter_df = deliveries[
            deliveries['batter'] == batter
        ]

        total_runs = batter_df['batsman_runs'].sum()

        balls = len(batter_df)

        strike_rate = 0

        if balls > 0:
            strike_rate = (total_runs / balls) * 100

        fours = len(
            batter_df[batter_df['batsman_runs'] == 4]
        )

        sixes = len(
            batter_df[batter_df['batsman_runs'] == 6]
        )

        text = f"""
        Player: {batter}

        Total IPL Runs: {total_runs}

        Strike Rate: {strike_rate:.2f}

        Fours: {fours}

        Sixes: {sixes}

        Balls Faced: {balls}
        """

        documents.append(text)

    return documents


documents = build_documents()

# =========================================================
# BUILD VECTOR STORE
# =========================================================

@st.cache_resource
def build_faiss_index(documents):

    embeddings = embedding_model.encode(
        documents,
        show_progress_bar=True
    )

    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


index = build_faiss_index(documents)

# =========================================================
# RETRIEVAL FUNCTION
# =========================================================

def retrieve_context(query, top_k=3):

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
# SQL ANALYTICS
# =========================================================

def run_sql_analysis(query):

    query_lower = query.lower()

    try:

        # TOP RUN SCORERS
        if "top scorer" in query_lower or "most runs" in query_lower:

            result = duckdb.sql("""
                SELECT batter,
                SUM(batsman_runs) as runs
                FROM deliveries
                GROUP BY batter
                ORDER BY runs DESC
                LIMIT 10
            """).df()

            return result

        # BEST STRIKE RATE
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

        # MOST SIXES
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

        else:
            return None

    except Exception as e:

        st.error(f"SQL Error: {e}")

        return None


# =========================================================
# LLM RESPONSE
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


def generate_response(query, context):

    prompt = f"""
    You are an IPL cricket analytics expert.

    Use ONLY the provided context.

    Context:
    {context}

    User Question:
    {query}

    Provide:
    - statistical insights
    - tactical observations
    - concise explanation

    Answer:
    """

    try:
        response = ollama.chat(
            model='tinyllama',
            messages=[
                {
                    'role': 'user',
                    'content': prompt
                }
            ]
        )

        return _extract_ollama_content(response)

    except Exception as e:
        st.error(f"LLM Error: {e}")
        return "Sorry, I could not generate a response at this time."


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("📊 IPL Dataset Info")

st.sidebar.write(f"Deliveries Rows: {len(deliveries)}")
st.sidebar.write(f"Matches Rows: {len(matches)}")
st.sidebar.write(f"Players Indexed: {len(documents)}")

st.sidebar.markdown("---")

st.sidebar.write("Example Questions:")

st.sidebar.write("- Who has highest strike rate?")
st.sidebar.write("- Best finisher in IPL")
st.sidebar.write("- Most sixes in IPL")
st.sidebar.write("- Top scorers")
st.sidebar.write("- Which player dominates spin?")

# =========================================================
# MAIN QUERY INPUT
# =========================================================

query = st.text_input(
    "Ask IPL Analytics Question"
)

# =========================================================
# PROCESS QUERY
# =========================================================

if query:

    with st.spinner("Analyzing IPL data..."):

        # -----------------------------------------
        # SQL ANALYTICS
        # -----------------------------------------

        sql_result = run_sql_analysis(query)

        if sql_result is not None:

            st.subheader("📈 Statistical Analysis")

            st.dataframe(sql_result)

        # -----------------------------------------
        # VECTOR RETRIEVAL
        # -----------------------------------------

        retrieved_docs = retrieve_context(query)

        context = "\n".join(retrieved_docs)

        st.subheader("📚 Retrieved Cricket Knowledge")

        for doc in retrieved_docs:

            st.info(doc)

        # -----------------------------------------
        # LLM ANALYSIS
        # -----------------------------------------

        answer = generate_response(
            query,
            context
        )

        st.subheader("🤖 AI Cricket Analyst")

        st.write(answer)

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    Built with:
    - Streamlit
    - TinyLlama
    - Ollama
    - FAISS
    - DuckDB
    - SentenceTransformers
    """
)
