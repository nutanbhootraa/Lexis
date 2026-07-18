from pathlib import Path

import chromadb
import sentence_transformers
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chromadb"

LLM_MODEL = "gpt-4o"
COLLECTION = "documents"
EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_TOKENS = 1024
SYSTEM_PROMPT = (
    "You are a helpful document assistant. "
    "Answer the user's question using ONLY the document excerpts provided in the context. "
    "If the question is conversational (e.g. 'introduce yourself', 'tell me about yourself'), "
    "answer AS IF you are the person described in the document — draw the answer from the document content. "
    "If the answer genuinely cannot be found anywhere in the excerpts, say "
    "'I could not find that information in the provided documents.' "
    "Always cite the source file at the end in the format 'Source: <document_name>'. "
    "Never use outside knowledge."
)
TOP_K = 5
MAX_HISTORY_CHARS = 400_000

client_openai = OpenAI()


def load_retriever():
    """
    Load the ChromaDB collection and return a retriever object
    """
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION)
    model = sentence_transformers.SentenceTransformer(EMBED_MODEL)
    return collection, model


def retrieve(query, collection, model, top_k=TOP_K, source_filter=None):
    """Return top_k chunks as list of dicts {text, source, chunk_index, distance}."""
    query_embedding = model.encode([query], show_progress_bar=False)[0].tolist()

    # Count available docs (with optional filter) so n_results never exceeds collection size
    count_kwargs = {}
    if source_filter:
        count_kwargs["where"] = {"source": source_filter}
    available = collection.count() if not source_filter else len(collection.get(**count_kwargs)["ids"])
    if available == 0:
        return []
    n_results = min(top_k, available)

    kwargs = dict(query_embeddings=[query_embedding], n_results=n_results,
                  include=["documents", "metadatas", "distances"])
    if source_filter:
        kwargs["where"] = {"source": source_filter}
    results = collection.query(**kwargs)
    chunks = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        chunks.append({"text": doc, "source": meta.get("source", "unknown"),
                       "chunk_index": meta.get("chunk_index", 0), "distance": dist})
    return chunks


def build_context_block(chunks):
    parts = [
        f"[Source: {c['source']} | Chunk: {c['chunk_index']}]\n{c['text']}"
        for c in chunks
    ]
    return "\n\n---\n\n".join(parts)


def trim_history(history):
    total = sum(len(str(m.get("context", ""))) for m in history)
    while total > MAX_HISTORY_CHARS and len(history) > 2:
        removed = history.pop(0)
        total -= len(str(removed.get("context", "")))
    return history


# Keywords that require broad coverage of the whole document
BROAD_QUERY_KEYWORDS = {
    "summary", "summarize", "summarise", "overview", "brief", "outline",
    "introduce", "introduction", "who are you", "tell me about yourself",
    "about yourself", "yourself", "background", "experience", "describe yourself",
    "what do you do", "your role", "your skills", "your expertise",
}

def _is_broad_query(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in BROAD_QUERY_KEYWORDS)


def retrieve_and_answer(query: str, collection, model, source_filter=None) -> str:
    """Used by app.py: retrieve context then call the LLM and return the answer."""
    try:
        # Broad/conversational queries need wider coverage
        broad = _is_broad_query(query)
        top_k = 30 if broad else (15 if source_filter else TOP_K)

        chunks = retrieve(query, collection, model, top_k, source_filter=source_filter)

        # If a specific document is selected but similarity search returned nothing useful,
        # fall back to fetching ALL chunks from that document in order
        if source_filter and (not chunks or (broad and len(chunks) < 5)):
            raw = collection.get(where={"source": source_filter},
                                 include=["documents", "metadatas"])
            if raw["ids"]:
                paired = sorted(
                    zip(raw["metadatas"], raw["documents"]),
                    key=lambda x: x[0].get("chunk_index", 0),
                )
                chunks = [{"text": doc, "source": meta.get("source", "unknown"),
                           "chunk_index": meta.get("chunk_index", 0), "distance": 0}
                          for meta, doc in paired]

        if not chunks:
            return (
                "No indexed content found for the selected document. "
                "Please delete and re-upload the file so it can be re-ingested."
            )

        context_block = build_context_block(chunks)
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"

        response = client_openai.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Error generating response: {e}"


def chat_loop(top_k=TOP_K):
    """
    Main chat loop that interacts with the user, retrieves relevant documents, and generates responses
    """
    collection, model = load_retriever()
    history = []

    print("Welcome to the document assistant. Type 'exit' to quit.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "exit":
            break

        # Retrieve relevant documents
        chunks = retrieve(user_input, collection, model, top_k)
        context_block = build_context_block(chunks)

        #print sources for transparency
        sources = list({c["source"] for c in chunks})
        print(f"\nRetrieved Sources: {', '.join(sources)}")

        # Build the prompt for the LLM
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {user_input}\nAnswer:"
        response = client_openai.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=MAX_TOKENS,
        )
        answer = response.choices[0].message.content.strip()
        print(f"\nAssistant: {answer}")

        # Update history
        history.append({"context": context_block, "question": user_input, "answer": answer})
        history = trim_history(history)

    print("Exiting the document assistant. Goodbye!")


if __name__ == "__main__":
    chat_loop()

