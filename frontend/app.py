import os
import uuid
import requests
import streamlit as st

API = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Spotify Architecture Explorer",
    page_icon="🎧",
    layout="wide",
)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #1b3a26 0%, #121212 22%, #121212 100%);
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background-color: #000000;
        border-right: 1px solid #282828;
    }
    h1, h2, h3, label, .stMarkdown {
        color: #FFFFFF !important;
    }
    p, .stCaption {
        color: #B3B3B3 !important;
    }
    .spotify-hero {
        display: flex;
        align-items: center;
        gap: 20px;
        padding: 20px 24px;
        border-radius: 12px;
        background: linear-gradient(135deg, #1DB954 0%, #14532d 55%, #181818 100%);
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }
    .spotify-icon {
        width: 68px;
        height: 68px;
        border-radius: 12px;
        background: #000000;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 34px;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.5);
    }
    .spotify-kicker {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #E5E7EB;
        margin: 0;
    }
    .spotify-title {
        font-size: 30px;
        font-weight: 800;
        color: #FFFFFF;
        margin: 2px 0 4px 0;
    }
    .spotify-sub {
        font-size: 14px;
        color: #D1D5DB;
        margin: 0;
    }
    div.stButton > button[kind="primary"] {
        background-color: #1DB954;
        color: #000000;
        font-weight: 700;
        border: none;
        border-radius: 999px;
        padding: 0.55rem 1.8rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1ed760;
        color: #000000;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #282828;
        color: #FFFFFF;
        border: 1px solid #3E3E3E;
        border-radius: 999px;
        font-size: 13px;
    }
    div[data-testid="stExpander"] {
        background-color: #181818;
        border: 1px solid #282828;
        border-radius: 8px;
        margin-bottom: 8px;
    }
    .answer-card {
        background-color: #181818;
        border-left: 4px solid #1DB954;
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 10px;
        line-height: 1.6;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="spotify-hero">
        <div class="spotify-icon">🎧</div>
        <div>
            <p class="spotify-kicker">Architecture Companion • Hybrid BM25 + Dense RAG + Memory</p>
            <p class="spotify-title">Spotify Web Architecture</p>
            <p class="spotify-sub">Multi-turn chat over Web Player flows, BFF, streaming, auth, caching, and CDN delivery.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def parse_json_response(resp: requests.Response) -> dict | None:
    if not resp.ok:
        st.error(f"Backend error ({resp.status_code}): {resp.text}")
        return None
    try:
        payload = resp.json()
    except ValueError:
        st.error(f"Invalid JSON from backend: {resp.text}")
        return None
    if not isinstance(payload, dict):
        st.error(f"Unexpected backend payload: {payload}")
        return None
    return payload


try:
    reg_resp = requests.get(f"{API}/documents", timeout=10)
except Exception as e:
    st.error(f"Backend unreachable at `{API}`: {e}")
    st.stop()

reg = parse_json_response(reg_resp)
if reg is None:
    st.stop()

if reg.get("last_error"):
    st.warning(f"Default PDF failed to auto-index: {reg['last_error']}")

with st.sidebar:
    st.markdown("### 🎵 Your Library")
    docs = reg.get("documents") or []
    active_id = reg.get("active_doc_id")
    selected_id = None

    if docs:
        labels = {d["doc_id"]: f"{d['filename']}  •  {d['chunks']} chunks" for d in docs}
        ids = list(labels.keys())
        idx = ids.index(active_id) if active_id in ids else 0
        selected_id = st.selectbox(
            "Now Playing (Active PDF)",
            ids,
            index=idx,
            format_func=lambda x: labels[x],
        )
        if selected_id != active_id:
            requests.post(f"{API}/documents/{selected_id}/select", timeout=10)
            st.rerun()
    else:
        st.caption("No architecture PDFs indexed yet.")

    st.divider()
    st.markdown("### ➕ Add to Library")
    uploaded = st.file_uploader("Upload Spotify PDF", type=["pdf"])
    if uploaded and st.button("Index PDF", type="primary", use_container_width=True):
        with st.spinner("Indexing chunks into FAISS + BM25..."):
            r = requests.post(
                f"{API}/ingest",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                timeout=180,
            )
        ingest_data = parse_json_response(r)
        if ingest_data is not None:
            st.success(f"Added `{uploaded.name}`")
            st.rerun()

    st.divider()
    st.markdown("### 🎛️ Equalizer (Model Controls)")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
    top_k = st.slider("Context Chunks (top_k)", 2, 8, 4)

    st.divider()
    st.markdown(f"### 💬 Session (`{st.session_state.session_id}`)")
    if st.button("New Chat / Clear Memory", use_container_width=True):
        requests.post(
            f"{API}/sessions/reset",
            params={"session_id": st.session_state.session_id},
            timeout=10,
        )
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.rerun()

has_doc = bool(docs) and (selected_id is not None)

if not has_doc:
    st.info("No PDF is indexed yet. Upload a PDF in the sidebar (**Add to Library → Index PDF**) before asking questions.")

st.markdown("**Quick Tracks**")
q_cols = st.columns(4)
quick_questions = [
    "How does Spotify Web Player handle authentication?",
    "Explain the BFF / API Gateway layer",
    "How is audio streaming and CDN caching designed?",
    "What are the main frontend architecture components?",
]
for col, prompt_text in zip(q_cols, quick_questions):
    if col.button(prompt_text, use_container_width=True, disabled=not has_doc):
        st.session_state.pending_prompt = prompt_text

for msg in st.session_state.messages:
    avatar = "🎧" if msg["role"] == "assistant" else "🧑"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant":
            st.markdown(f"<div class='answer-card'>{msg.get('content', '')}</div>", unsafe_allow_html=True)
            sources = msg.get("sources") or []
            if sources:
                st.caption(f"Source: **{msg.get('filename', 'PDF')}**")
                for i, s in enumerate(sources, 1):
                    with st.expander(f"Track {i}  —  Page {s.get('page', '?')}"):
                        st.write(s.get("text", ""))
        else:
            st.write(msg.get("content", ""))

user_prompt = st.chat_input(
    "Ask a question or follow-up about Spotify's web architecture...",
    disabled=not has_doc,
)
if has_doc and not user_prompt and st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if has_doc and user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="🧑"):
        st.write(user_prompt)

    with st.chat_message("assistant", avatar="🎧"):
        with st.spinner("Retrieving with BM25 + Dense vectors..."):
            r = requests.post(
                f"{API}/query",
                json={
                    "question": user_prompt,
                    "session_id": st.session_state.session_id,
                    "doc_id": selected_id,
                    "temperature": temperature,
                    "top_k": top_k,
                    "history": [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ],
                },
                timeout=120,
            )

        data = parse_json_response(r)
        if data is None or "answer" not in data:
            st.error(f"Unexpected backend payload: {data}")
            st.stop()

        answer = data.get("answer") or ""
        filename = data.get("filename") or "PDF"
        sources = data.get("sources") or []

        st.markdown(f"<div class='answer-card'>{answer}</div>", unsafe_allow_html=True)
        st.caption(f"Source: **{filename}**  •  Temperature `{temperature}`")
        for i, s in enumerate(sources, 1):
            with st.expander(f"Track {i}  —  Page {s.get('page', '?')}"):
                st.write(s.get("text", ""))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "filename": filename,
                "sources": sources,
            }
        )