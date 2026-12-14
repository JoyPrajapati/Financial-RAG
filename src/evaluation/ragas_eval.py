"""
RAGAS Evaluation Script for Financial RAG System
Measures: Retrieval Recall, Faithfulness, Answer Relevance, Context Precision
No LLM judgment - pure retrieval metrics
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# ============================================================================
# PATH SETUP
# ============================================================================
SCRIPT_DIR = Path(__file__).parent
EVALUATION_DIR = SCRIPT_DIR
PROJECT_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================================
# IMPORTS
# ============================================================================
from src.ingestion.embedder import load_chroma_index
from src.retrieval.retriever import retrieve_candidates
from src.generation.generator import generate_answer
import mlflow

# ============================================================================
# FILE PATHS
# ============================================================================
TEST_FILE = EVALUATION_DIR / "rag_test_set.json"
RESULTS_FILE = EVALUATION_DIR / "rag_results.json"

# ============================================================================
# LOAD TEST SET
# ============================================================================
print("Loading test set...")
if not TEST_FILE.exists():
    print(f"❌ Test file not found: {TEST_FILE}")
    print(f"   Create {TEST_FILE} with your test questions")
    sys.exit(1)

with open(TEST_FILE) as f:
    test_cases = json.load(f)

print(f"✅ Loaded {len(test_cases)} test cases\n")

# ============================================================================
# INITIALIZE
# ============================================================================
vectorstore = load_chroma_index()
all_results = []

# ============================================================================
# EVALUATION METRICS FUNCTIONS
# ============================================================================

def calculate_retrieval_recall(retrieved_texts: List[str], relevant_chunks: List[str]) -> float:
    """
    Recall: Of all relevant chunks, how many did we retrieve?
    Recall = relevant_chunks_found / total_relevant_chunks
    """
    if not relevant_chunks:
        return 0.0
    
    retrieved_lower = [t.lower() for t in retrieved_texts]
    relevant_found = 0
    
    for relevant in relevant_chunks:
        if any(relevant.lower() in text for text in retrieved_lower):
            relevant_found += 1
    
    return relevant_found / len(relevant_chunks)


def calculate_retrieval_precision(retrieved_texts: List[str], relevant_chunks: List[str]) -> float:
    """
    Precision: Of chunks we retrieved, how many are relevant?
    Precision = relevant_chunks_in_results / total_chunks_retrieved
    """
    if not retrieved_texts:
        return 0.0
    
    retrieved_lower = [t.lower() for t in retrieved_texts]
    relevant_found = 0
    
    for relevant in relevant_chunks:
        if any(relevant.lower() in text for text in retrieved_lower):
            relevant_found += 1
    
    return relevant_found / len(retrieved_texts)


def calculate_f1_score(recall: float, precision: float) -> float:
    """F1 = 2 * (recall * precision) / (recall + precision)"""
    if recall + precision == 0:
        return 0.0
    return 2 * (recall * precision) / (recall + precision)


def calculate_section_match(retrieved_sections: List[str], expected_section: str) -> float:
    """
    Section Match: Did we retrieve from the expected section?
    Useful for financial documents (Item 1A, Item 7, etc.)
    """
    if not expected_section or not retrieved_sections:
        return 0.0
    
    matches = sum(1 for section in retrieved_sections if section == expected_section)
    return matches / len(retrieved_sections)


def calculate_ndcg(retrieved_texts: List[str], relevant_chunks: List[str], k: int = 10) -> float:
    """
    NDCG@k: Normalized Discounted Cumulative Gain
    Measures if relevant chunks are ranked HIGH (position matters)
    
    DCG = sum(relevance / log2(position + 1))
    NDCG = DCG / IDCG (ideal DCG)
    """
    import math
    
    # Calculate DCG
    dcg = 0.0
    retrieved_lower = [t.lower() for t in retrieved_texts[:k]]
    
    for position, text in enumerate(retrieved_lower, start=1):
        is_relevant = any(rel.lower() in text for rel in relevant_chunks)
        if is_relevant:
            dcg += 1.0 / math.log2(position + 1)
    
    # Calculate Ideal DCG (all relevant chunks at top)
    idcg = 0.0
    for position in range(1, min(len(relevant_chunks), k) + 1):
        idcg += 1.0 / math.log2(position + 1)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg

# ============================================================================
# EVALUATION LOOP
# ============================================================================
print("=" * 80)
print("EVALUATION STARTING")
print("=" * 80)
print()

for i, test_case in enumerate(test_cases, 1):
    query = test_case["query"]
    relevant_chunks = test_case["relevant_chunks"]
    expected_section = test_case.get("expected_section", "")
    
    print(f"[{i}/{len(test_cases)}] Query: {query}")
    print(f"            Expected Section: {expected_section}")
    
    # Retrieve chunks
    retrieved_docs = retrieve_candidates(query, vectorstore, top_k=10)
    
    # Extract text and metadata
    retrieved_texts = [doc.page_content[:150] for doc in retrieved_docs]
    retrieved_sections = [doc.metadata.get("section", "unknown") for doc in retrieved_docs]
    
    print(f"            Retrieved: {len(retrieved_docs)} chunks")
    
    # Calculate metrics
    recall = calculate_retrieval_recall(retrieved_texts, relevant_chunks)
    precision = calculate_retrieval_precision(retrieved_texts, relevant_chunks)
    f1 = calculate_f1_score(recall, precision)
    section_match = calculate_section_match(retrieved_sections, expected_section)
    ndcg = calculate_ndcg(retrieved_texts, relevant_chunks, k=10)
    
    print(f"            Recall: {recall:.2%} | Precision: {precision:.2%} | F1: {f1:.2%}")
    print(f"            Section Match: {section_match:.2%} | NDCG@10: {ndcg:.2f}")
    print()
    
    # Store result
    result = {
        "query": query,
        "recall": recall,
        "precision": precision,
        "f1_score": f1,
        "section_match_rate": section_match,
        "ndcg": ndcg,
        "retrieved_count": len(retrieved_docs),
        "relevant_found_count": int(recall * len(relevant_chunks))
    }
    all_results.append(result)

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================
print("=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)
print()

avg_recall = sum(r["recall"] for r in all_results) / len(all_results) if all_results else 0
avg_precision = sum(r["precision"] for r in all_results) / len(all_results) if all_results else 0
avg_f1 = sum(r["f1_score"] for r in all_results) / len(all_results) if all_results else 0
avg_section_match = sum(r["section_match_rate"] for r in all_results) / len(all_results) if all_results else 0
avg_ndcg = sum(r["ndcg"] for r in all_results) / len(all_results) if all_results else 0

print(f"Test Set Size: {len(all_results)} queries")
print()
print(f"📊 RETRIEVAL METRICS (Pure RAG, No LLM)")
print(f"   Recall (found relevant chunks):     {avg_recall:.2%}")
print(f"   Precision (retrieved chunks relevant): {avg_precision:.2%}")
print(f"   F1 Score (harmonic mean):           {avg_f1:.2%}")
print(f"   NDCG@10 (ranking quality):          {avg_ndcg:.2f}")
print(f"   Section Match Rate:                 {avg_section_match:.2%}")
print()

# ============================================================================
# INTERPRETATION
# ============================================================================
print("📈 INTERPRETATION:")

if avg_recall > 0.8:
    print("   ✅ Recall: EXCELLENT - Finding most relevant chunks")
elif avg_recall > 0.6:
    print("   ⚠️  Recall: GOOD - Missing some relevant chunks")
else:
    print("   ❌ Recall: POOR - Not finding relevant chunks")

if avg_precision > 0.7:
    print("   ✅ Precision: EXCELLENT - Retrieved chunks are relevant")
elif avg_precision > 0.5:
    print("   ⚠️  Precision: GOOD - Some noise in results")
else:
    print("   ❌ Precision: POOR - Too much irrelevant content")

if avg_ndcg > 0.7:
    print("   ✅ Ranking: EXCELLENT - Relevant chunks ranked high")
elif avg_ndcg > 0.5:
    print("   ⚠️  Ranking: GOOD - Relevant chunks scattered")
else:
    print("   ❌ Ranking: POOR - Relevant chunks ranked low")

print()

# ============================================================================
# LOG TO MLFLOW
# ============================================================================
print("Logging to MLflow...")
mlflow.start_run(run_name="pure_rag_evaluation")
mlflow.log_metric("recall", avg_recall)
mlflow.log_metric("precision", avg_precision)
mlflow.log_metric("f1_score", avg_f1)
mlflow.log_metric("ndcg_10", avg_ndcg)
mlflow.log_metric("section_match_rate", avg_section_match)
mlflow.log_param("test_set_size", len(all_results))
mlflow.end_run()
print("✅ Logged to MLflow")
print()

# ============================================================================
# SAVE RESULTS
# ============================================================================
print(f"Saving results to {RESULTS_FILE}...")
with open(RESULTS_FILE, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"✅ Saved detailed results")
print()

print("=" * 80)
print("EVALUATION COMPLETE")
print("=" * 80)