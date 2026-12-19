import hashlib
import os
import re
import shutil
import tempfile
import traceback
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
DATA_DIR.mkdir(exist_ok=True)
STORAGE_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Spotify Architecture RAG Backend")

_DOCS: Dict[str, dict] = {}
_SESSIONS: Dict[str, List[dict]] = {}
_ACTIVE_ID: Optional[str] = None
_EMBEDDINGS: Optional[OpenAIEmbeddings] = None
_LAST_ERROR: Optional[str] = None

_SECTION_QUERY_RE = re.compile(
    r"\b(section|structure|routes|pages|checklist|list all|everything|full|overview|tree)\b",
    re.IGNORECASE,
)


class QueryReq(BaseModel):
    question: str
    session_id: str = "default"
    doc_id: Optional[str] = None
    temperature: float = 0.2
    top_k: int = 40
    history: Optional[List[dict]] = None


def get_embeddings() -> OpenAIEmbeddings:
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    return _EMBEDDINGS


def _dedupe_docs(docs: List[Document], limit: int) -> List[Document]:
    seen = set()
    unique: List[Document] = []
    for d in docs:
        key = (d.metadata.get("page"), re.sub(r"\s+", " ", d.page_content.strip())[:140])
        if key in seen:
            continue
        seen.add(key)
        unique.append(d)
        if len(unique) >= limit:
            break
    return unique


def index_pdf(pdf_path: Path, filename: str) -> dict:
    global _ACTIVE_ID, _LAST_ERROR
    doc_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:12]
    index_dir = STORAGE_DIR / f"faiss_{doc_id}"

    pages = PyPDFLoader(str(pdf_path)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=160,
    ).split_documents(pages)
    if not chunks:
        raise ValueError("No text could be extracted from this PDF.")

    emb = get_embeddings()
    expected_dim = len(emb.embed_query("dimension check"))

    if (index_dir / "index.faiss").exists():
        vs = FAISS.load_local(
            str(index_dir),
            emb,
            allow_dangerous_deserialization=True,
        )
        if vs.index.d != expected_dim:
            shutil.rmtree(index_dir, ignore_errors=True)
            vs = FAISS.from_documents(chunks, emb)
            vs.save_local(str(index_dir))
    else:
        vs = FAISS.from_documents(chunks, emb)
        vs.save_local(str(index_dir))

    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 60
    dense = vs.as_retriever(search_kwargs={"k": 60})
    retriever = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])

    record = {
        "doc_id": doc_id,
        "filename": filename,
        "chunks": len(chunks),
        "all_chunks": chunks,
        "retriever": retriever,
    }
    _DOCS[doc_id] = record
    _ACTIVE_ID = doc_id
    _LAST_ERROR = None
    return record


def try_bootstrap_default() -> None:
    global _LAST_ERROR
    default_pdf = DATA_DIR / "spotify_web_architecture.pdf"
    if not _DOCS and default_pdf.exists():
        try:
            index_pdf(default_pdf, default_pdf.name)
        except Exception as exc:
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"


@app.get("/health")
def health():
    try_bootstrap_default()
    return {
        "status": "ok",
        "active_doc_id": _ACTIVE_ID,
        "docs_count": len(_DOCS),
        "last_error": _LAST_ERROR,
    }


@app.get("/documents")
def list_documents():
    try_bootstrap_default()
    return {
        "active_doc_id": _ACTIVE_ID,
        "last_error": _LAST_ERROR,
        "documents": [
            {
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "chunks": d["chunks"],
            }
            for d in _DOCS.values()
        ],
    }


@app.post("/documents/{doc_id}/select")
def select_document(doc_id: str):
    global _ACTIVE_ID
    if doc_id not in _DOCS:
        raise HTTPException(status_code=404, detail="Document not found")
    _ACTIVE_ID = doc_id
    return {"active_doc_id": _ACTIVE_ID}


@app.post("/sessions/reset")
def reset_session(session_id: str = "default"):
    _SESSIONS.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a PDF file")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        rec = index_pdf(tmp_path, file.filename)
        return {
            "doc_id": rec["doc_id"],
            "filename": rec["filename"],
            "chunks": rec["chunks"],
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/query")
def query(req: QueryReq):
    try:
        try_bootstrap_default()
        doc_id = req.doc_id or _ACTIVE_ID
        if not doc_id or doc_id not in _DOCS:
            raise HTTPException(
                status_code=400,
                detail="No PDF indexed yet. Upload a Spotify PDF first.",
            )

        doc = _DOCS[doc_id]
        retrieved = doc["retriever"].invoke(req.question)
        docs = _dedupe_docs(retrieved, req.top_k)

        # For broad section/structure questions, pull all chunks from hit pages
        # (and the immediately following page) so multi-page lists aren't cut off.
        if _SECTION_QUERY_RE.search(req.question):
            hit_pages = {d.metadata.get("page") for d in docs if d.metadata.get("page") is not None}
            expanded_pages = hit_pages | {p + 1 for p in hit_pages}
            page_chunks = [
                c for c in doc.get("all_chunks", []) if c.metadata.get("page") in expanded_pages
            ]
            docs = _dedupe_docs(docs + page_chunks, max(req.top_k, 60))

        context = "\n\n---\n\n".join(
            f"[Page {d.metadata.get('page', '?')}] {d.page_content}" for d in docs
        )

        past_turns = _SESSIONS.get(req.session_id, [])
        if req.history is not None and not past_turns:
            past_turns = req.history

        chat_history = [
            HumanMessage(content=m["content"])
            if m.get("role") == "user"
            else AIMessage(content=m.get("content", ""))
            for m in past_turns[-20:]
        ]

        llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=req.temperature,
        )
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a Spotify catalog and web-architecture RAG assistant."
                "Answer strictly from the retrieved [Page X] context. Never invent songs, artists, albums, BPMs, or routes not present in the context."
                "How to handle different query types:"
                "1. Architecture / section / checklist queries: List every route, service, and sub-item in the retrieved chunks without omitting later pages; cite page numbers."
                "2. Song / playlist catalog queries (e.g., 50-page playlists):"
                "- For exact lookups (track title, artist, playlist #, BPM, duration), return matching rows with their exact page numbers."
                "- For broad/aggregating queries (genres, mood, BPM ranges, counts), state clearly that results are limited to the retrieved pages unless full-document scan is run, and group by page/playlist."
                "3. Follow-ups: Resolve pronouns using chat_history, but re-anchor claims to retrieved [Page X] chunks."
                "If the answer is not in the context, say so plainly.,"
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
        ])
        answer = (prompt | llm | StrOutputParser()).invoke(
            {
                "chat_history": chat_history,
                "context": context,
                "question": req.question,
            }
        )

        _SESSIONS.setdefault(req.session_id, []).extend([
            {"role": "user", "content": req.question},
            {"role": "assistant", "content": answer},
        ])

        return {
            "answer": answer,
            "filename": doc["filename"],
            "session_id": req.session_id,
            "sources": [
                {"page": d.metadata.get("page", "?"), "text": d.page_content}
                for d in docs
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")