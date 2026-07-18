import uuid
from pathlib import Path

import streamlit as st

import ingest
import chat as chat_module

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Study Bot",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# ChromaDB / embedder — created once per server process
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model & ChromaDB…")
def get_ingest_resources():
    client = ingest.get_chroma_client()
    collection = ingest.get_collection(client)
    embedder = ingest.get_embedder()
    return collection, embedder


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
if "files" not in st.session_state:
    # filename -> {"size": int, "type": str, "text": str | None, "path": str,
    #              "chunks": int, "status": "ingested" | "duplicate" | "error", "error": str | None}
    st.session_state.files = {}

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None


def new_chat():
    chat_id = str(uuid.uuid4())
    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": [],
        "context_file": "None",
    }
    st.session_state.active_chat_id = chat_id


def ensure_active_chat():
    if not st.session_state.active_chat_id or st.session_state.active_chat_id not in st.session_state.chats:
        if st.session_state.chats:
            # most recently created chat (dicts preserve insertion order)
            st.session_state.active_chat_id = list(st.session_state.chats.keys())[-1]
        else:
            new_chat()


ensure_active_chat()


def generate_response(query: str, context_file: str) -> str:
    """Retrieve relevant chunks from ChromaDB and answer using the LLM."""
    try:
        collection, embedder = get_ingest_resources()

        # Optionally filter by the selected file
        source_filter = None
        if context_file and context_file != "None" and context_file in st.session_state.files:
            meta = st.session_state.files[context_file]
            if meta.get("status") == "error":
                return f"⚠️ `{context_file}` failed to ingest: {meta.get('error')}"
            source_filter = context_file  # metadata "source" is stored as filename

        return chat_module.retrieve_and_answer(query, collection, embedder, source_filter=source_filter)
    except Exception as e:
        return f"⚠️ Unexpected error: {e}"


# ----------------------------------------------------------------------------
# Global styling — dark theme
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        html, body, [class*="css"]  {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
        }

        .stApp { background-color: #262624; }

        /* -------- Sidebar -------- */
        section[data-testid="stSidebar"] {
            background-color: #1E1E1C;
            border-right: 1px solid #35342F;
        }
        section[data-testid="stSidebar"] .stMarkdown h1,
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3,
        section[data-testid="stSidebar"] .stMarkdown h4 {
            color: #ECEAE3;
        }

        h1, h2, h3, h4 { color: #ECEAE3; font-weight: 600; letter-spacing: -0.01em; }
        p, li, span, label, div { color: #D0CDC3; }

        /* -------- Buttons -------- */
        .stButton > button {
            background-color: #D97757;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1.1rem;
            font-weight: 500;
            transition: background-color 0.15s ease;
        }
        .stButton > button:hover { background-color: #C2653F; color: #FFFFFF; }

        .stButton > button[kind="secondary"] {
            background-color: transparent;
            color: #D0CDC3;
            border: 1px solid #3A3934;
            text-align: left;
            justify-content: flex-start;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: #2E2D29;
            border-color: #4A4943;
            color: #ECEAE3;
        }
        .stButton > button:disabled {
            background-color: #34322C !important;
            color: #ECEAE3 !important;
            border: 1px solid #D97757 !important;
            opacity: 1 !important;
        }

        /* -------- New chat button -------- */
        .stButton > button[kind="primary"] {
            background-color: transparent;
            color: #ECEAE3;
            border: 1px solid #4A4943;
            width: 100%;
            font-weight: 500;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #2E2D29;
            border-color: #D97757;
            color: #D97757;
        }

        /* -------- File chip -------- */
        .file-chip {
            display: flex; align-items: center; justify-content: space-between;
            background-color: #2A2926;
            border: 1px solid #3A3934;
            border-radius: 8px;
            padding: 0.45rem 0.65rem;
            margin-bottom: 0.35rem;
            font-size: 0.82rem;
            color: #D0CDC3;
        }

        /* -------- Chat history -------- */
        .history-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #7A776D;
            font-weight: 600;
            margin: 0.3rem 0 0.4rem 0.1rem;
        }

        /* -------- Chat bubbles -------- */
        div[data-testid="stChatMessage"] {
            background-color: #2A2926;
            border: 1px solid #3A3934;
            border-radius: 12px;
            padding: 0.6rem 0.9rem;
            margin-bottom: 0.6rem;
        }

        /* -------- Inputs -------- */
        .stTextInput > div > div > input,
        .stTextArea textarea,
        .stSelectbox > div > div,
        div[data-baseweb="select"] > div {
            border-radius: 8px !important;
            border: 1px solid #3A3934 !important;
            background-color: #2A2926 !important;
            color: #ECEAE3 !important;
        }
        div[data-testid="stFileUploaderDropzone"] {
            background-color: #2A2926;
            border: 1px dashed #4A4943;
        }
        [data-testid="stChatInput"] textarea {
            background-color: #2A2926 !important;
            color: #ECEAE3 !important;
            border: 1px solid #3A3934 !important;
        }

        hr { border-color: #35342F; }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Sidebar — file upload (top), chat history (rest)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("#### 📎 Files")
    uploaded_files = st.file_uploader(
        "Upload study material",
        type=[ext.lstrip(".") for ext in ingest.supported_extensions],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="uploader",
    )
    if uploaded_files:
        collection, embedder = get_ingest_resources()
        for uf in uploaded_files:
            if uf.name in st.session_state.files:
                continue

            raw = uf.getvalue()
            ingest.DOCS_DIR.mkdir(parents=True, exist_ok=True)
            saved_path = ingest.DOCS_DIR / uf.name
            with open(saved_path, "wb") as out:
                out.write(raw)

            entry = {"size": len(raw), "type": uf.type or "unknown", "path": str(saved_path)}
            with st.spinner(f"Ingesting {uf.name} into ChromaDB…"):
                try:
                    entry["text"] = ingest.get_parser(saved_path)(saved_path)
                    n_chunks = ingest.ingest_file(saved_path, collection, embedder)
                    entry["chunks"] = n_chunks
                    entry["status"] = "ingested" if n_chunks else "duplicate"
                    entry["error"] = None
                except Exception as e:
                    entry["text"] = None
                    entry["chunks"] = 0
                    entry["status"] = "error"
                    entry["error"] = str(e)
            st.session_state.files[uf.name] = entry

    if st.session_state.files:
        for fname, meta in list(st.session_state.files.items()):
            c1, c2 = st.columns([5, 1])
            with c1:
                size_kb = meta["size"] / 1024
                if meta["status"] == "ingested":
                    status = f"✓ {meta['chunks']} chunks"
                elif meta["status"] == "duplicate":
                    status = "already indexed"
                else:
                    status = "⚠ ingest failed"
                st.markdown(
                    f"""<div class="file-chip">📄 {fname}<span style="color:#7A776D;">{size_kb:.0f} KB · {status}</span></div>""",
                    unsafe_allow_html=True,
                )
                if meta["status"] == "error":
                    st.caption(meta["error"])
            with c2:
                if st.button("🗑", key=f"del_file_{fname}", help=f"Remove {fname}"):
                    collection, _ = get_ingest_resources()
                    ingest.delete_file(meta["path"], collection)
                    Path(meta["path"]).unlink(missing_ok=True)
                    del st.session_state.files[fname]
                    st.rerun()
    else:
        st.caption("No files uploaded yet.")

    st.markdown("---")

    if st.button("＋ New chat", key="new_chat", type="primary"):
        new_chat()
        st.rerun()

    st.markdown('<div class="history-label">Recent</div>', unsafe_allow_html=True)

    ordered_ids = list(st.session_state.chats.keys())[::-1]  # most recent first
    if not ordered_ids:
        st.caption("No conversations yet.")
    for chat_id in ordered_ids:
        chat = st.session_state.chats[chat_id]
        is_active = chat_id == st.session_state.active_chat_id
        rcol1, rcol2 = st.columns([5, 1])
        with rcol1:
            if st.button(
                chat["title"],
                key=f"select_chat_{chat_id}",
                disabled=is_active,
                use_container_width=True,
            ):
                st.session_state.active_chat_id = chat_id
                st.rerun()
        with rcol2:
            if st.button("✕", key=f"del_chat_{chat_id}", help="Delete chat"):
                del st.session_state.chats[chat_id]
                if st.session_state.active_chat_id == chat_id:
                    st.session_state.active_chat_id = None
                st.rerun()

# ----------------------------------------------------------------------------
# Main chat area
# ----------------------------------------------------------------------------
ensure_active_chat()
active_chat = st.session_state.chats[st.session_state.active_chat_id]

st.title("✦ Study Bot")
st.markdown("---")

for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

ctx_col, input_col = st.columns([1, 4])
with ctx_col:
    file_options = ["None"] + list(st.session_state.files.keys())
    current = active_chat.get("context_file", "None")
    if current not in file_options:
        current = "None"
    selected_context = st.selectbox(
        "Context",
        file_options,
        index=file_options.index(current),
        label_visibility="collapsed",
        help="Ground the assistant's answer in one of your uploaded files.",
        key="context_select",
    )
    active_chat["context_file"] = selected_context
with input_col:
    prompt = st.chat_input("Message Study Bot…")

if prompt:
    active_chat["messages"].append({"role": "user", "content": prompt})
    if active_chat["title"] == "New chat":
        active_chat["title"] = (prompt[:40] + "…") if len(prompt) > 40 else prompt

    response = generate_response(prompt, active_chat["context_file"])
    active_chat["messages"].append({"role": "assistant", "content": response})
    st.rerun()
