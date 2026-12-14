import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion.file_parser import parse_file
from src.ingestion.chunker import chunk_documents
from src.ingestion.embedder import embed_and_store_chunks

# Path to your test PDF
pdf_path = Path(__file__).parent.parent.parent / "data" / "uploads" / "morgan_stanley_10k.pdf"

if not pdf_path.exists():
    print(f"❌ PDF not found: {pdf_path}")
    print("   Download Morgan Stanley 10-K and place in data/uploads/")
    sys.exit(1)

print(f"Loading {pdf_path.name}...")

# Parse PDF
parsed_docs = parse_file(str(pdf_path), "pdf")
print(f"  ✓ Parsed: {len(parsed_docs)} documents")

# Chunk
chunks = chunk_documents(parsed_docs)
print(f"  ✓ Chunked: {len(chunks)} chunks")

# Embed and store
embed_and_store_chunks(chunks, str(pdf_path))
print(f"  ✅ Stored in ChromaDB")

# Verify
from src.ingestion.embedder import load_chroma_index
vectorstore = load_chroma_index()
data = vectorstore.get(include=["metadatas"])
print(f"\n✅ Total documents indexed: {len(data['ids'])}")