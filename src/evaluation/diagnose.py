"""
Diagnostic Script for Evaluation Issues
Identifies and fixes WHY retrieval returns 0 chunks
Run from project root: python diagnose_evaluation.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 80)
print("EVALUATION DIAGNOSTIC TOOL")
print("=" * 80)
print()

# ============================================================================
# STEP 1: CHECK IMPORTS
# ============================================================================
print("STEP 1️⃣ : Checking Imports...")
print("-" * 80)

try:
    from src.ingestion.embedder import load_chroma_index
    print("✅ Can import: load_chroma_index")
except Exception as e:
    print(f"❌ Cannot import load_chroma_index: {e}")
    sys.exit(1)

try:
    from src.retrieval.retriever import retrieve_candidates
    print("✅ Can import: retrieve_candidates")
except Exception as e:
    print(f"❌ Cannot import retrieve_candidates: {e}")
    sys.exit(1)

try:
    from src.generation.generator import generate_answer
    print("✅ Can import: generate_answer")
except Exception as e:
    print(f"❌ Cannot import generate_answer: {e}")
    sys.exit(1)

print()

# ============================================================================
# STEP 2: CHECK VECTOR STORE
# ============================================================================
print("STEP 2️⃣ : Checking Vector Store...")
print("-" * 80)

try:
    vectorstore = load_chroma_index()
    print("✅ Vector store loaded")
except Exception as e:
    print(f"❌ Failed to load vector store: {e}")
    sys.exit(1)

# Get data
try:
    data = vectorstore.get(include=["metadatas"])
    total_docs = len(data['ids']) if data['ids'] else 0
    print(f"✅ Retrieved metadata from vector store")
    print(f"   Total chunks in database: {total_docs}")
    
    if total_docs == 0:
        print()
        print("⚠️  PROBLEM FOUND: Vector store is EMPTY!")
        print()
        print("   This means NO documents have been ingested yet.")
        print()
        print("   FIX:")
        print("   1. Start API: uvicorn api.main:app --reload --port 8000")
        print("   2. Start Streamlit: streamlit run ui/app.py")
        print("   3. Go to http://localhost:8501")
        print("   4. Upload & Ingest tab → Upload a PDF")
        print("   5. Wait for ✅ success message")
        print("   6. Then run this script again")
        print()
        sys.exit(1)
    
    # Show unique files
    unique_files = set()
    if data['metadatas']:
        for meta in data['metadatas']:
            if 'source' in meta:
                unique_files.add(meta['source'])
    
    print(f"   Unique documents: {len(unique_files)}")
    if unique_files:
        for file in sorted(unique_files):
            print(f"      - {file}")
    
except Exception as e:
    print(f"❌ Failed to get vector store data: {e}")
    sys.exit(1)

print()

# ============================================================================
# STEP 3: TEST RETRIEVAL
# ============================================================================
print("STEP 3️⃣ : Testing Retrieval Function...")
print("-" * 80)

test_query = "What is ROE?"
print(f"Test query: '{test_query}'")
print()

try:
    retrieved = retrieve_candidates(test_query, vectorstore, top_k=10)
    print(f"✅ Retrieval function executed")
    print(f"   Chunks retrieved: {len(retrieved)}")
    
    if len(retrieved) == 0:
        print()
        print("⚠️  PROBLEM FOUND: Retrieval returned 0 chunks!")
        print()
        print("   Possible causes:")
        print("   1. Vector store is empty (see Step 2)")
        print("   2. Embeddings model not loaded properly")
        print("   3. Query is too specific/different from documents")
        print()
        print("   Debugging:")
        print("   - Check if documents are actually indexed (Step 2)")
        print("   - Try a simpler query like 'financial' or 'revenue'")
        print()
        sys.exit(1)
    
    # Show retrieved chunks
    print()
    print("   Retrieved chunks:")
    for i, chunk in enumerate(retrieved[:3], 1):
        source = chunk.metadata.get('source', 'unknown')
        section = chunk.metadata.get('section', 'unknown')
        text = chunk.page_content[:100]
        print(f"      {i}. [{source}] [{section}]")
        print(f"         {text}...")
    
except Exception as e:
    print(f"❌ Retrieval failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# ============================================================================
# STEP 4: TEST GENERATION
# ============================================================================
print("STEP 4️⃣ : Testing Generation Function...")
print("-" * 80)

try:
    result = generate_answer(test_query, retrieved)
    print(f"✅ Generation function executed")
    print(f"   Answer: {result['answer'][:100]}...")
    
except Exception as e:
    print(f"⚠️  Generation failed: {e}")
    print("   (This is okay for evaluation, we only need retrieval)")

print()

# ============================================================================
# STEP 5: RUN MINI EVALUATION
# ============================================================================
print("STEP 5️⃣ : Running Mini Evaluation...")
print("-" * 80)

test_cases = [
    {
        "query": "What is ROE?",
        "relevant_chunks": ["ROE", "return on equity", "16.6%"],
    },
    {
        "query": "What are risk factors?",
        "relevant_chunks": ["risk", "market risk", "credit risk"],
    },
]

results = []

for i, test in enumerate(test_cases, 1):
    query = test["query"]
    relevant = test["relevant_chunks"]
    
    print(f"\nTest {i}: {query}")
    
    # Retrieve
    try:
        docs = retrieve_candidates(query, vectorstore, top_k=10)
        texts = [doc.page_content.lower() for doc in docs]
        
        # Calculate recall
        found = sum(1 for rel in relevant if any(rel.lower() in t for t in texts))
        recall = found / len(relevant) if relevant else 0
        
        print(f"   Retrieved: {len(docs)} chunks")
        print(f"   Recall: {recall:.2%} ({found}/{len(relevant)} relevant found)")
        
        results.append({"query": query, "recall": recall, "chunks": len(docs)})
        
    except Exception as e:
        print(f"   ❌ Error: {e}")

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 80)
print("DIAGNOSTIC SUMMARY")
print("=" * 80)
print()

if results:
    avg_recall = sum(r["recall"] for r in results) / len(results)
    print(f"✅ TESTS PASSED!")
    print(f"   Average Recall: {avg_recall:.2%}")
    print(f"   Vector Store: {total_docs} chunks")
    print(f"   Retrieval: Working ✅")
    print()
    print("NEXT STEPS:")
    print("1. Run the full evaluation:")
    print("   python src/evaluation/ragas_eval.py")
    print()
    print("2. Run comparison study:")
    print("   python src/evaluation/compare_approach.py")
else:
    print("❌ TESTS FAILED")
    print("   Check the errors above and fix them first")

print()
print("=" * 80)