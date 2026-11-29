
import json
import math
from collections import Counter
from pathlib import Path

from queries import (
    load_index, phrase_query, boolean_query, parse_boolean_query,
    PHRASE_QUERIES, BOOLEAN_QUERIES, doc_sort_key,
)
from term_statistics import compute_term_statistics
from tf_idf import (
    calculate_tfidf, calculate_document_lengths, normalize_tfidf,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_DIR / "outputs" / "query_results.json"


# Build the collection model
def build_model(index):
    terms, tf, wtf, df, idf = compute_term_statistics(index)
    tfidf = calculate_tfidf(wtf, idf)
    lengths = calculate_document_lengths(tfidf)
    normalized = normalize_tfidf(tfidf, lengths)
    return idf, normalized


# weighted TF x IDF, length, normalization
def query_terms_for(query):
    """Terms used to build the query vector."""
    if " AND " in query:
        first, op, second = parse_boolean_query(query)
        # AND     -> terms of both phrases

        text = f"{first} {second}" if op == "AND" else first
    else:
        text = query
    return text.lower().split()


def query_vector(terms, idf):
    counts = Counter(t for t in terms if t in idf)
    q_tfidf = {t: (1 + math.log10(c)) * idf[t] for t, c in counts.items()}
    length = math.sqrt(sum(w ** 2 for w in q_tfidf.values()))
    q_norm = {t: (w / length if length else 0.0) for t, w in q_tfidf.items()}
    return q_tfidf, length, q_norm


# Cosine similarity
def similarity(q_norm, normalized, doc_id):
    return sum(w * normalized[t][doc_id] for t, w in q_norm.items())


# Rank matching documents
def rank(q_norm, normalized, doc_ids):
    scores = {d: similarity(q_norm, normalized, d) for d in doc_ids}
    ranked = sorted(scores.items(), key=lambda x: (-x[1], doc_sort_key(x[0])))
    return scores, ranked


def evaluate(query, matched_docs, idf, normalized):
    terms = query_terms_for(query)
    q_tfidf, q_len, q_norm = query_vector(terms, idf)
    scores, ranked = rank(q_norm, normalized, matched_docs)
    return {
        "query": query,
        "query_vector_length": q_len,
        "query_terms": {t: {"tfidf": q_tfidf[t], "normalized": q_norm[t]}
                        for t in q_tfidf},
        "matched_documents": sorted(matched_docs, key=doc_sort_key),
        "similarity": scores,
        "ranking": [d for d, _ in ranked],
        "ranked_scores": ranked,
    }


# Display
def display(result, kind):
    print(f'\n{kind}: "{result["query"]}"')
    print(f'    Query vector length = {result["query_vector_length"]:.6f}')
    print("    Query term".ljust(18) + "Query TF-IDF".rjust(14) + "Normalized".rjust(14))
    for t, v in result["query_terms"].items():
        print(f"    {t.ljust(14)}{v['tfidf']:14.4f}{v['normalized']:14.4f}")
    print("\n    Matched document   Similarity")
    if not result["ranked_scores"]:
        print("    (no matching documents)")
    for d, s in result["ranked_scores"]:
        print(f"    {d.ljust(18)} {s:.4f}")
    print("    Ranking (highest first): " +
          (" > ".join(result["ranking"]) or "-"))


def run_query(index, idf, normalized, query):
    """Used by both the batch run and the interactive mode."""
    if " AND " in query:
        docs, *_ = boolean_query(index, query)
        return evaluate(query, docs, idf, normalized), "Boolean query"
    return evaluate(query, list(phrase_query(index, query)), idf, normalized), "Phrase query"


def main():
    index = load_index()
    idf, normalized = build_model(index)
    all_results = []

    print("\n========== SIMILARITY & RANKING: PHRASE QUERIES ==========")
    for q in PHRASE_QUERIES:
        res, kind = run_query(index, idf, normalized, q)
        display(res, kind)
        all_results.append(res)

    print("\n========== SIMILARITY & RANKING: BOOLEAN QUERIES ==========")
    for q in BOOLEAN_QUERIES:
        res, kind = run_query(index, idf, normalized, q)
        display(res, kind)
        all_results.append(res)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)
    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
