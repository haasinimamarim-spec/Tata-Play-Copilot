
import os
import re
import csv
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm


POLICY_DIR = "data/policies"
EVAL_FILE = "data/raw/policy_eval.csv"
OUTPUT_FILE = "outputs/rag_eval.csv"

THRESHOLD = 0.32


def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping chunks."""
    chunks = []
    step = size - overlap
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step

    return chunks


def load_policies(size=400, overlap=60):
    """Read all policy files and create their text chunks."""
    documents = []
    metadatas = []
    ids = []

    for filename in sorted(os.listdir(POLICY_DIR)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(POLICY_DIR, filename)

        with open(path, "r", encoding="utf-8") as file:
            content = file.read()

        chunks = chunk_text(content, size, overlap)

        for number, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source": filename,
                "chunk": number
            })
            ids.append(f"{filename}_{number}")

    return documents, metadatas, ids


def build_collection(size=400, overlap=60):
    """Build an in-memory Chroma collection using cosine distance."""
    documents, metadatas, ids = load_policies(size, overlap)

    client = chromadb.Client()

    collection = client.create_collection(
        name=f"policy_collection_{size}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    return client, collection, documents


def retrieve(query, collection, k=3):
    """Retrieve the most relevant policy chunks for a question."""
    result = collection.query(
        query_texts=[query],
        n_results=k
    )

    matches = []

    for i, document in enumerate(result["documents"][0]):
        distance = result["distances"][0][i]

        matches.append({
            "source": result["metadatas"][0][i]["source"],
            "similarity": 1 - distance,
            "text": document
        })

    return matches


def keyword_baseline(question, policy_texts):
    """Find the policy with the most words shared with the question."""
    stop_words = set(mock_llm.STOP)
    question_words = set(re.findall(r"[a-z]+", question.lower())) - stop_words

    scores = {}

    for filename, text in policy_texts.items():
        policy_words = set(re.findall(r"[a-z]+", text.lower())) - stop_words
        scores[filename] = len(question_words & policy_words)

    return sorted(scores, key=lambda name: (-scores[name], name))[0]


def make_context(matches):
    """Format retrieved chunks for the language model."""
    parts = []

    for match in matches:
        parts.append(f"[{match['source']}]\n{match['text']}")

    return "\n\n".join(parts)


def answer(question, collection):
    """Answer using retrieved policy context and a similarity threshold."""
    matches = retrieve(question, collection, k=3)

    if not matches or matches[0]["similarity"] < THRESHOLD:
        return "I don't have enough information to answer that.", matches

    context = make_context(matches)

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the policy context below. "
                "If the answer is not in the context, say you do not have enough information."
            )
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"
        }
    ]

    return call_llm(messages), matches


def main():
    """Build the policy assistant, evaluate retrieval and save results."""
    os.makedirs("outputs", exist_ok=True)

    print("Building policy collection...")

    client, collection, documents = build_collection()

    print("Total policy chunks:", collection.count())

    policy_texts = {}

    for filename in sorted(os.listdir(POLICY_DIR)):
        if filename.endswith(".txt"):
            with open(os.path.join(POLICY_DIR, filename), "r", encoding="utf-8") as file:
                policy_texts[filename] = file.read()

    evaluation = pd.read_csv(EVAL_FILE)

    grounded_results = []

    print("\nEvaluating 16 policy questions...")

    mock_llm.reset()

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        grounded_answer, matches = answer(question, collection)

        sources = [item["source"] for item in matches]
        top1_source = sources[0] if sources else ""
        top1_similarity = matches[0]["similarity"] if matches else 0

        hit_at_3 = expected_file in sources if expected_file else False

        ungrounded_messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        ungrounded_answer = call_llm(ungrounded_messages)

        grounded_results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

    results_df = pd.DataFrame(grounded_results)
    results_df.to_csv(OUTPUT_FILE, index=False)

    answerable = results_df[results_df["expected_file"].notna() & (results_df["expected_file"] != "")]
    unanswerable = results_df[results_df["expected_file"].isna() | (results_df["expected_file"] == "")]

    print("\nRETRIEVAL RESULTS")
    print("Total questions:", len(results_df))
    print("Top-3 correct file hits:", answerable["hit_at_3"].sum(), "of", len(answerable))
    print("Top-1 correct file hits:", (answerable["top1_source"] == answerable["expected_file"]).sum(), "of", len(answerable))

    print("\nAnswerable similarity range:")
    print(answerable["top1_similarity"].min(), "to", answerable["top1_similarity"].max())

    print("\nUnanswerable similarities:")
    print(unanswerable["top1_similarity"].tolist())

    baseline_hits = 0

    for _, row in answerable.iterrows():
        predicted = keyword_baseline(row["question"], policy_texts)
        if predicted == row["expected_file"]:
            baseline_hits += 1

    print("\nKeyword baseline:", baseline_hits, "of", len(answerable))

    grounded_hits = 0
    fallback_hits = 0

    # Check answerable questions
    for _, row in answerable.iterrows():
     if str(row["expected_fact"]).lower() in str(row["grounded_answer"]).lower():
        grounded_hits += 1

    # Check unanswerable questions
    for _, row in unanswerable.iterrows():
      if row["grounded_answer"] == "I don't have enough information to answer that.":
        fallback_hits += 1

    print("\nGROUNDED ANSWER RESULTS")
    print("Expected facts found:", grounded_hits, "of", len(answerable))
    print("Correct unanswerable fallbacks:", fallback_hits, "of", len(unanswerable))

    print("\nSaved:", OUTPUT_FILE)

    print("\nTesting smaller chunks (200 characters)...")

    small_client, small_collection, small_documents = build_collection(
        size=200,
        overlap=30
    )

    print("Smaller chunk count:", small_collection.count())

    small_fact_hits = 0
    small_answer_hits = 0

    for _, row in answerable.iterrows():
        matches = retrieve(row["question"], small_collection, k=3)

        combined_text = " ".join(item["text"] for item in matches)

        if str(row["expected_fact"]).lower() in combined_text.lower():
            small_fact_hits += 1

        small_answer, _ = answer(row["question"], small_collection)

        if str(row["expected_fact"]).lower() in small_answer.lower():
            small_answer_hits += 1

    print("Expected facts in top 3 small chunks:", small_fact_hits, "of", len(answerable))
    print("Small-chunk grounded answers with expected fact:", small_answer_hits, "of", len(answerable))


if __name__ == "__main__":
    main()
