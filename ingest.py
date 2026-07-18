import hashlib
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent

CHUNK_SIZE = 256
CHUNK_OVERLAP = 32
CHROMA_DIR = BASE_DIR / "chromadb"
COLLECTION = "documents"
DOCS_DIR = BASE_DIR / "docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

supported_extensions = [".txt", ".md", ".pdf", ".docx"]

# ── Parsers ──────────────────────────────────────────────────────────────────

def parse_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def parse_md(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def parse_pdf(file_path):
    from PyPDF2 import PdfReader
    reader = PdfReader(str(file_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def parse_docx(file_path):
    from docx import Document
    doc = Document(str(file_path))
    return "\n".join(para.text for para in doc.paragraphs)

def get_parser(file_path: Path):
    ext = file_path.suffix.lower()
    parsers = {".txt": parse_txt, ".md": parse_md, ".pdf": parse_pdf, ".docx": parse_docx}
    if ext not in parsers:
        raise ValueError(f"Unsupported file extension: {ext}")
    return parsers[ext]

# ── Chunker ───────────────────────────────────────────────────────────────────

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

# ── Content hash ──────────────────────────────────────────────────────────────

def file_hash(file_path):
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()

# ── ChromaDB helpers (used by app.py) ─────────────────────────────────────────

def get_chroma_client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))

def get_collection(client):
    return client.get_or_create_collection(name=COLLECTION)

def get_embedder():
    return SentenceTransformer(EMBED_MODEL)

# ── Per-file ingest (used by app.py) ──────────────────────────────────────────

def ingest_file(file_path: Path, collection, embedder) -> int:
    """Ingest a single file. Returns number of chunks added (0 if duplicate)."""
    file_path = Path(file_path)
    doc_hash = file_hash(file_path)

    # Guard: skip if already ingested
    existing = collection.get(where={"hash": doc_hash})
    if existing["ids"]:
        return 0

    parser = get_parser(file_path)
    text = parser(file_path)
    chunks = chunk_text(text)
    if not chunks:
        return 0

    embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()

    ids = [f"{file_path.stem}__{doc_hash[:8]}__{i}" for i in range(len(chunks))]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"source": file_path.name, "chunk_index": i, "hash": doc_hash} for i in range(len(chunks))],
        ids=ids,
    )
    return len(chunks)

def delete_file(file_path, collection):
    """Remove all chunks for a given file from the collection."""
    name = Path(file_path).name
    results = collection.get(where={"source": name})
    if results["ids"]:
        collection.delete(ids=results["ids"])

# ── Bulk ingest (CLI usage) ───────────────────────────────────────────────────

def ingest_documents(docs_dir=DOCS_DIR):
    client = get_chroma_client()
    collection = get_collection(client)
    embedder = get_embedder()

    for file_path in docs_dir.rglob("*"):
        if file_path.suffix.lower() in supported_extensions:
            try:
                n = ingest_file(file_path, collection, embedder)
                if n:
                    print(f"Ingested {n} chunks from {file_path.name}")
                else:
                    print(f"Skipped (already indexed): {file_path.name}")
            except Exception as e:
                print(f"Failed to ingest {file_path}: {e}", file=sys.stderr)

    print("Ingestion complete.")

if __name__ == "__main__":
    ingest_documents()
