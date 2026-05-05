import argparse
from src.ingest import ingest_all
from src.chunker import chunk_all
from src.retriever import TelecomVectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Delete and rebuild ChromaDB collection")
    args = parser.parse_args()

    print("Loading documents...")
    docs = ingest_all()
    print(f"Loaded documents: {len(docs)}")

    if not docs:
        print("No documents found. Put PDFs/TXT/MD/CSV/JSON/JSONL into data folders first.")
        return

    print("Chunking documents...")
    chunks = chunk_all(docs)
    print(f"Created chunks: {len(chunks)}")

    store = TelecomVectorStore()
    if args.reset:
        store.reset()
    store.add_chunks(chunks)
    print(f"Index ready. Chroma count: {store.count()}")


if __name__ == "__main__":
    main()