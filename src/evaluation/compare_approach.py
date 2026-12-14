"""
Ablation Study: Compare Single-Query vs Multi-Query Retrieval
Pure RAG Evaluation - No LLM Involved
"""

import json
import sys
from pathlib import Path
from typing import List, Tuple

# ============================================================================
# PATH SETUP
# ============================================================================
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================================
# IMPORTS
# ============================================================================
from src.ingestion.embedder import load_chroma_index
from src.retrieval.retriever import retrieve_candidates
from src.retrieval.query_transform import generate_multi_queries
import mlflow

# ============================================================================
# FILE PATHS
# ============================================================================
TEST_FILE = SCRIPT_DIR / "rag_test_set.json"
COMPARISON_RESULTS = SCRIPT_DIR / "comparison_results.json"

# ============================================================================
# LOAD TEST SET
# ============================================================================
print("Loading test set...")
if not TEST_FILE.exists():
    print(f"❌ Test file not found: {TEST_FILE}")
    sys.exit(1)

with open(TEST_FILE) as f:
    test_cases = json.load(f)

print(f"✅ Loaded {len(test_cases)} test cases\n")

# ============================================================================
# INITIALIZE
# ============================================================================
vectorstore = load_chroma_index()
all_comparisons = []

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_recall_precision(retrieved_texts: List[str], relevant_chunks: List[str]) -> Tuple[float, float]:
    """
    Calculate recall and precision
    Recall: relevant chunks found / total relevant chunks
    Precision: relevant chunks found / total retrieved chunks
    """
    if not relevant_chunks:
        return 0.0, 0.0
    
    retrieved_lower = [t.lower() for t in retrieved_texts]
    relevant_found = 0
    
    for relevant in relevant_chunks:
        if any(relevant.lower() in text for text in retrieved_lower):
            relevant_found += 1
    
    recall = relevant_found / len(relevant_chunks)
    precision = relevant_found / len(retrieved_texts) if retrieved_texts else 0.0
    
    return recall, precision


def calculate_f1(recall: float, precision: float) -> float:
    """F1 = 2 * (recall * precision) / (recall + precision)"""
    if recall + precision == 0:
        return 0.0
    return 2 * (recall * precision) / (recall + precision)

# ============================================================================
# EVALUATION LOOP
# ============================================================================
print("=" * 90)
print("ABLATION STUDY: SINGLE-QUERY vs MULTI-QUERY RETRIEVAL")
print("=" * 90)
print()

for i, test_case in enumerate(test_cases, 1):
    query = test_case["query"]
    relevant_chunks = test_case["relevant_chunks"]
    
    print(f"[{i}/{len(test_cases)}] Query: {query}")
    
    # ========================================================================
    # APPROACH 1: Single Query
    # ========================================================================
    docs_single = retrieve_candidates(query, vectorstore, top_k=10)
    texts_single = [doc.page_content[:150] for doc in docs_single]
    
    recall_single, precision_single = calculate_recall_precision(texts_single, relevant_chunks)
    f1_single = calculate_f1(recall_single, precision_single)
    
    print(f"  [Single-Query]")
    print(f"    Recall:    {recall_single:.2%}")
    print(f"    Precision: {precision_single:.2%}")
    print(f"    F1 Score:  {f1_single:.2%}")
    
    # ========================================================================
    # APPROACH 2: Multi-Query (3 variations of same question)
    # ========================================================================
    try:
        queries = generate_multi_queries(query, n=3)
        print(f"    Generated {len(queries)} queries:")
        for q in queries:
            print(f"      - {q[:60]}...")
    except Exception as e:
        print(f"    ⚠️  Could not generate multi-queries: {e}")
        print(f"    Using fallback: single query only")
        queries = [query]
    
    # Retrieve from all generated queries
    docs_multi_all = []
    for q in queries:
        docs = retrieve_candidates(q, vectorstore, top_k=5)
        docs_multi_all.extend(docs)
    
    # Deduplicate by content and take top-10
    seen_content = set()
    docs_multi_unique = []
    for doc in docs_multi_all:
        content_hash = hash(doc.page_content[:100])
        if content_hash not in seen_content:
            seen_content.add(content_hash)
            docs_multi_unique.append(doc)
    
    docs_multi = docs_multi_unique[:10]
    texts_multi = [doc.page_content[:150] for doc in docs_multi]
    
    recall_multi, precision_multi = calculate_recall_precision(texts_multi, relevant_chunks)
    f1_multi = calculate_f1(recall_multi, precision_multi)
    
    print(f"  [Multi-Query]")
    print(f"    Recall:    {recall_multi:.2%}")
    print(f"    Precision: {precision_multi:.2%}")
    print(f"    F1 Score:  {f1_multi:.2%}")
    
    # ========================================================================
    # IMPROVEMENT
    # ========================================================================
    recall_improvement = recall_multi - recall_single
    precision_improvement = precision_multi - precision_single
    f1_improvement = f1_multi - f1_single
    
    winner = "Multi-Query" if f1_multi > f1_single else "Single-Query" if f1_single > f1_multi else "TIE"
    
    print(f"  [Improvement] {winner}")
    print(f"    Recall:    {recall_improvement:+.2%}")
    print(f"    Precision: {precision_improvement:+.2%}")
    print(f"    F1 Score:  {f1_improvement:+.2%}")
    print()
    
    # Store result
    comparison = {
        "query": query,
        "single_query": {
            "recall": recall_single,
            "precision": precision_single,
            "f1_score": f1_single,
            "chunks_retrieved": len(docs_single)
        },
        "multi_query": {
            "recall": recall_multi,
            "precision": precision_multi,
            "f1_score": f1_multi,
            "chunks_retrieved": len(docs_multi),
            "num_variations": len(queries)
        },
        "improvement": {
            "recall": recall_improvement,
            "precision": precision_improvement,
            "f1_score": f1_improvement,
            "winner": winner
        }
    }
    all_comparisons.append(comparison)

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 90)
print("SUMMARY: SINGLE-QUERY vs MULTI-QUERY")
print("=" * 90)
print()

# Calculate averages
avg_recall_single = sum(c["single_query"]["recall"] for c in all_comparisons) / len(all_comparisons)
avg_recall_multi = sum(c["multi_query"]["recall"] for c in all_comparisons) / len(all_comparisons)

avg_precision_single = sum(c["single_query"]["precision"] for c in all_comparisons) / len(all_comparisons)
avg_precision_multi = sum(c["multi_query"]["precision"] for c in all_comparisons) / len(all_comparisons)

avg_f1_single = sum(c["single_query"]["f1_score"] for c in all_comparisons) / len(all_comparisons)
avg_f1_multi = sum(c["multi_query"]["f1_score"] for c in all_comparisons) / len(all_comparisons)

# Improvement
recall_improvement_avg = avg_recall_multi - avg_recall_single
precision_improvement_avg = avg_precision_multi - avg_precision_single
f1_improvement_avg = avg_f1_multi - avg_f1_single

print(f"Test Set Size: {len(all_comparisons)} queries")
print()

print("📊 RECALL (Finding relevant chunks)")
print(f"   Single-Query:  {avg_recall_single:.2%}")
print(f"   Multi-Query:   {avg_recall_multi:.2%}")
print(f"   Improvement:   {recall_improvement_avg:+.2%} {'✅' if recall_improvement_avg > 0 else '❌'}")
print()

print("📊 PRECISION (Chunks retrieved are relevant)")
print(f"   Single-Query:  {avg_precision_single:.2%}")
print(f"   Multi-Query:   {avg_precision_multi:.2%}")
print(f"   Improvement:   {precision_improvement_avg:+.2%} {'✅' if precision_improvement_avg > 0 else '❌'}")
print()

print("📊 F1 SCORE (Harmonic mean)")
print(f"   Single-Query:  {avg_f1_single:.2%}")
print(f"   Multi-Query:   {avg_f1_multi:.2%}")
print(f"   Improvement:   {f1_improvement_avg:+.2%} {'✅' if f1_improvement_avg > 0 else '❌'}")
print()

# ============================================================================
# RECOMMENDATION
# ============================================================================
print("=" * 90)
print("RECOMMENDATION")
print("=" * 90)
print()

if avg_f1_multi > avg_f1_single + 0.05:
    print("✅ MULTI-QUERY is SIGNIFICANTLY BETTER")
    print("   Recommendation: Use multi-query retrieval in production")
    print(f"   Reason: +{f1_improvement_avg:.2%} F1 score improvement")
elif avg_f1_multi > avg_f1_single:
    print("✅ MULTI-QUERY is SLIGHTLY BETTER")
    print("   Recommendation: Use multi-query retrieval if computational budget allows")
    print(f"   Reason: +{f1_improvement_avg:.2%} F1 score improvement")
else:
    print("⚠️  SINGLE-QUERY is EQUAL or BETTER")
    print("   Recommendation: Stick with single-query for efficiency")
    print(f"   Reason: No meaningful improvement from multi-query")

print()

# ============================================================================
# LOG TO MLFLOW
# ============================================================================
print("Logging to MLflow...")
mlflow.start_run(run_name="retrieval_comparison")

# Single-query metrics
mlflow.log_metric("single_query_recall", avg_recall_single)
mlflow.log_metric("single_query_precision", avg_precision_single)
mlflow.log_metric("single_query_f1", avg_f1_single)

# Multi-query metrics
mlflow.log_metric("multi_query_recall", avg_recall_multi)
mlflow.log_metric("multi_query_precision", avg_precision_multi)
mlflow.log_metric("multi_query_f1", avg_f1_multi)

# Improvements
mlflow.log_metric("recall_improvement", recall_improvement_avg)
mlflow.log_metric("precision_improvement", precision_improvement_avg)
mlflow.log_metric("f1_improvement", f1_improvement_avg)

mlflow.log_param("test_set_size", len(all_comparisons))
mlflow.log_param("approach_comparison", "single_vs_multi_query")

mlflow.end_run()
print("✅ Logged to MLflow")
print()

# ============================================================================
# SAVE RESULTS
# ============================================================================
print(f"Saving results to {COMPARISON_RESULTS}...")
with open(COMPARISON_RESULTS, "w") as f:
    json.dump(all_comparisons, f, indent=2)
print(f"✅ Saved detailed comparison results")
print()

print("=" * 90)
print("COMPARISON COMPLETE")
print("=" * 90)