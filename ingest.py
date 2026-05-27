import os
import pickle

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# =========================================================
# CONFIG
# =========================================================

DELIVERIES_PATH = os.path.join(DATA_DIR, "deliveries.csv")
MATCHES_PATH = os.path.join(DATA_DIR, "matches.csv")

INDEX_PATH = os.path.join(VECTORSTORE_DIR, "ipl_faiss.index")
DOCS_PATH = os.path.join(VECTORSTORE_DIR, "documents.pkl")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# =========================================================
# CREATE VECTORSTORE DIRECTORY
# =========================================================

os.makedirs(VECTORSTORE_DIR, exist_ok=True)

# =========================================================
# LOAD DATASETS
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
# DOCUMENT GENERATION
# =========================================================

documents = []

print("\nGenerating batter summaries...\n")

batters = deliveries['batter'].dropna().unique()

for batter in batters:
    batter_df = deliveries[deliveries['batter'] == batter]
    total_runs = batter_df['batsman_runs'].sum()
    balls_faced = len(batter_df)
    strike_rate = 0

    if balls_faced > 0:
        strike_rate = (total_runs / balls_faced) * 100

    fours = len(batter_df[batter_df['batsman_runs'] == 4])
    sixes = len(batter_df[batter_df['batsman_runs'] == 6])
    dismissals = len(batter_df[batter_df['player_dismissed'].notna()])
    average = total_runs / dismissals if dismissals > 0 else 0

    summary = f"""
    Batter Analysis:

    Player: {batter}

    Total Runs: {total_runs}

    Balls Faced: {balls_faced}

    Strike Rate: {strike_rate:.2f}

    Batting Average: {average:.2f}

    Total Fours: {fours}

    Total Sixes: {sixes}

    Dismissals: {dismissals}
    """

    documents.append(summary)

print("\nGenerating bowler summaries...\n")

bowlers = deliveries['bowler'].dropna().unique()

for bowler in bowlers:
    bowler_df = deliveries[deliveries['bowler'] == bowler]
    wickets = len(bowler_df[bowler_df['player_dismissed'].notna()])
    total_runs_given = bowler_df['total_runs'].sum()
    balls_bowled = len(bowler_df)
    overs = balls_bowled / 6
    economy = total_runs_given / overs if overs > 0 else 0
    dot_balls = len(bowler_df[bowler_df['total_runs'] == 0])

    summary = f"""
    Bowling Analysis:

    Bowler: {bowler}

    Total Wickets: {wickets}

    Runs Conceded: {total_runs_given}

    Balls Bowled: {balls_bowled}

    Overs Bowled: {overs:.1f}

    Economy Rate: {economy:.2f}

    Dot Balls: {dot_balls}
    """

    documents.append(summary)

print("\nGenerating venue summaries...\n")

if 'venue' in matches.columns:
    venues = matches['venue'].dropna().unique()

    for venue in venues:
        venue_matches = matches[matches['venue'] == venue]
        total_matches = len(venue_matches)
        venue_match_ids = venue_matches['id'].tolist()
        venue_deliveries = deliveries[deliveries['match_id'].isin(venue_match_ids)]
        total_runs = venue_deliveries['total_runs'].sum()
        total_balls = len(venue_deliveries)
        avg_score = total_runs / total_matches if total_matches > 0 else 0

        summary = f"""
        Venue Analysis:

        Venue: {venue}

        Total Matches: {total_matches}

        Total Runs Scored: {total_runs}

        Average Match Runs: {avg_score:.2f}

        Total Balls Played: {total_balls}
        """

        documents.append(summary)

print("\nGenerating team summaries...\n")

if 'batting_team' in deliveries.columns:
    teams = deliveries['batting_team'].dropna().unique()

    for team in teams:
        team_df = deliveries[deliveries['batting_team'] == team]
        total_runs = team_df['total_runs'].sum()
        matches_played = len(team_df['match_id'].unique())
        avg_runs = total_runs / matches_played if matches_played > 0 else 0

        summary = f"""
        Team Analysis:

        Team: {team}

        Total Runs Scored: {total_runs}

        Matches Played: {matches_played}

        Average Runs per Match: {avg_runs:.2f}
        """

        documents.append(summary)

print(f"\nFinal document count: {len(documents)}\n")

print("\nGenerating embeddings...\n")

embeddings = embedding_model.encode(documents, show_progress_bar=True)
embeddings = np.array(embeddings, dtype=np.float32)

if embeddings.ndim == 1:
    embeddings = embeddings.reshape(1, -1)

print("\nBuilding FAISS index...\n")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

with open(DOCS_PATH, 'wb') as f:
    pickle.dump(documents, f)

faiss.write_index(index, INDEX_PATH)

print(f"Saved {len(documents)} documents to {DOCS_PATH}")
print(f"Saved FAISS index to {INDEX_PATH}")

print("\n======================================")
print("IPL RAG ingestion completed successfully")
print("======================================\n")
