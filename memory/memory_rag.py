import os
import re
import io
import json
import hashlib
import logging
from typing import List, Dict, Optional, Union, Tuple
from urllib.parse import urlparse

import requests
import docx
import ollama
import chromadb
import pandas as pd
from pypdf import PdfReader
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Text extraction (works on bytes so the SAME code handles file / URL / raw)
# ---------------------------------------------------------------------------

def _extract_txt(content: bytes) -> str:
    return content.decode("utf-8", errors="ignore")

def _extract_pdf(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    parts = []
    for page in reader.pages:
        try:
            t = page.extract_text()
            if t:
                parts.append(t)
        except Exception as e:
            logger.warning("[RAG] PDF page error: %s", e)
    return "\n".join(parts)

def _extract_docx(content: bytes) -> str:
    doc = docx.Document(io.BytesIO(content))
    return "\n".join(p.text for p in doc.paragraphs if p.text)

def _extract_html(content: bytes) -> str:
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)

def _extract_csv(content: bytes) -> str:
    return pd.read_csv(io.BytesIO(content)).to_string()

def _extract_xlsx(content: bytes) -> str:
    return pd.read_excel(io.BytesIO(content)).to_string()

def _extract_json(content: bytes) -> str:
    return json.dumps(json.loads(content), ensure_ascii=False, indent=2)

EXTRACTORS = {
    "txt":  _extract_txt,
    "md":   _extract_txt,
    "log":  _extract_txt,
    "pdf":  _extract_pdf,
    "docx": _extract_docx,
    "html": _extract_html,
    "htm":  _extract_html,
    "csv":  _extract_csv,
    "xlsx": _extract_xlsx,
    "xls":  _extract_xlsx,
    "json": _extract_json,
}


def _detect_ext_from_url(url: str, content_type: str = "") -> str:
    path = urlparse(url).path
    fname = path.rsplit("/", 1)[-1]
    if "." in fname:
        ext = fname.rsplit(".", 1)[-1].lower()
        if ext in EXTRACTORS:
            return ext
    ct = (content_type or "").lower()
    if "pdf" in ct:                                 return "pdf"
    if "json" in ct:                                return "json"
    if "csv" in ct:                                 return "csv"
    if "word" in ct or "officedocument" in ct:      return "docx"
    if "excel" in ct or "spreadsheet" in ct:        return "xlsx"
    return "html"


def fetch_from_url(url: str, timeout: int = 30) -> Tuple[bytes, str]:
    headers = {"User-Agent": "Mozilla/5.0 (MemoryRAG/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    ext = _detect_ext_from_url(url, resp.headers.get("Content-Type", ""))
    return resp.content, ext


def extract_text_from_file(file_path: str) -> str:
    """Giữ API cũ: đọc 1 file local -> text."""
    return _extract_any(file_path, source_type="file")


def _extract_any(source: str, source_type: str) -> str:
    if source_type == "url":
        content, ext = fetch_from_url(source)
    elif source_type == "file":
        if not os.path.exists(source):
            raise FileNotFoundError(f"[RAG] File not found: {source}")
        with open(source, "rb") as f:
            content = f.read()
        ext = source.rsplit(".", 1)[-1].lower()
    else:  # raw text
        content = source.encode("utf-8")
        ext = "txt"

    extractor = EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(f"[RAG] Unsupported format: '.{ext}'.")
    return extractor(content)


# ---------------------------------------------------------------------------
# Chunking (paragraph-aware, fallback sliding window)
# ---------------------------------------------------------------------------

def _split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    buf = ""

    def flush():
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    for para in _split_paragraphs(text):
        if len(para) > chunk_size:
            flush()
            start = 0
            while start < len(para):
                end = min(start + chunk_size, len(para))
                chunks.append(para[start:end])
                if end == len(para):
                    break
                start = end - overlap
            continue

        if len(buf) + len(para) + 2 <= chunk_size:
            buf = (buf + "\n\n" + para) if buf else para
        else:
            flush()
            buf = para
    flush()
    return chunks


def _chunk_id(source: str, idx: int, chunk: str) -> str:
    h = hashlib.sha1(f"{source}|{idx}|{chunk}".encode("utf-8")).hexdigest()[:16]
    return f"{h}_{idx}"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class MemoryRAGSystem:
    def __init__(
        self,
        embed_model: str = "nomic-embed-text",
        path: str = "./rag_db",
    ):
        self.embed_model = embed_model
        self.chroma_client = chromadb.PersistentClient(path=path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="document_memory",
            metadata={"hnsw:space": "cosine"},
        )
        self.chat_history: List[Dict[str, str]] = []
        print(f"[RAG] Embedding model: {self.embed_model}")

    # ----------------------------- embeddings ------------------------------
    def _embed(self, text: str, is_query: bool = False) -> List[float]:
        opts = {"num_gpu": 0} if is_query else {}
        last = None
        for attempt in range(3):
            try:
                resp = ollama.embeddings(
                    model=self.embed_model, prompt=text, options=opts
                )
                return resp["embedding"]
            except Exception as e:
                last = e
                logger.warning("[RAG] embed attempt %d failed: %s", attempt + 1, e)
        raise RuntimeError(f"[RAG] Embedding failed: {last}")

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        # Prefer the batch API (faster) if available; fall back to loop.
        try:
            resp = ollama.embed(model=self.embed_model, input=texts)
            return resp["embeddings"]
        except Exception:
            return [self._embed(t) for t in texts]

    # ----------------------------- ingestion -------------------------------
    def insert_document(
        self,
        source: Union[str, bytes],
        *,
        source_type: Optional[str] = None,   # 'file' | 'url' | 'text' | 'bytes'
        metadata: Optional[Dict] = None,
    ) -> int:
        """
        Thêm tài liệu từ BẤT KỲ nguồn nào.

        source:
          - str  -> đường dẫn file local (mặc định)
          - str bắt đầu http(s):// -> tự động coi là URL
          - str khác -> raw text
          - bytes -> cần truyền source_type='bytes' và metadata['ext']

        Trả về số chunk đã nạp.
        """
        metadata = dict(metadata or {})

        # ---- 1) resolve nguồn -> bytes + ext + name ----
        if isinstance(source, bytes):
            stype  = source_type or "bytes"
            content = source
            ext     = metadata.get("ext", "txt").lower()
            name    = metadata.get("name", "raw_bytes")

        else:
            stype = source_type or (
                "url" if source.startswith(("http://", "https://")) else "file"
            )
            if stype == "url":
                content, ext = fetch_from_url(source)
                name = source
            elif stype == "file":
                if not os.path.exists(source):
                    raise FileNotFoundError(f"[RAG] File not found: {source}")
                with open(source, "rb") as f:
                    content = f.read()
                ext  = source.rsplit(".", 1)[-1].lower()
                name = os.path.basename(source)
            else:  # raw text
                content = source.encode("utf-8")
                ext     = "txt"
                name    = metadata.get("name", "raw_text")

        # ---- 2) extract ----
        extractor = EXTRACTORS.get(ext)
        if extractor is None:
            raise ValueError(f"[RAG] Unsupported format: '.{ext}'.")
        text = extractor(content)
        if not text or not text.strip():
            print(f"[RAG] Empty document: {name}")
            return 0

        # ---- 3) chunk + embed + upsert ----
        chunks = chunk_text(text)
        if not chunks:
            return 0

        print(f"[RAG] {name} -> {len(chunks)} chunks. Embedding...")

        ids, docs, metas = [], [], []
        for i, chunk in enumerate(chunks):
            ids.append(_chunk_id(name, i, chunk))
            docs.append(chunk)
            metas.append({
                **metadata,
                "source":       name,
                "chunk_index":  i,
                "ext":          ext,
                "source_type":  stype,
            })

        embeddings = self._embed_batch(docs)
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=docs,
            metadatas=metas,
        )
        print(f"[RAG] Added {len(chunks)} chunks from {name}.")
        return len(chunks)

    # ---- convenience / backward-compat wrappers ---------------------------
    def ingest_document(self, file_path: str):
        """Backward compatible."""
        return self.insert_document(file_path)

    def insert_url(self, url: str, metadata: Optional[Dict] = None) -> int:
        return self.insert_document(url, source_type="url", metadata=metadata)

    def insert_text(self, text: str, name: str = "raw_text") -> int:
        return self.insert_document(text, source_type="text", metadata={"name": name})

    # ------------------------------ search ---------------------------------
    def search(
        self,
        question: str,
        n_results: int = 3,
        where: Optional[Dict] = None,
    ) -> str:
        if not question.strip():
            return ""

        qvec = self._embed(question, is_query=True)
        results = self.collection.query(
            query_embeddings=[qvec],
            n_results=n_results,
            where=where,
        )
        docs = results.get("documents") or []
        if docs and docs[0]:
            return "\n\n".join(docs[0])
        return ""

    def search_with_metadata(
        self, question: str, n_results: int = 3, where: Optional[Dict] = None
    ) -> List[Dict]:
        """Trả về list {text, metadata, distance} để UI hiển thị trích dẫn."""
        if not question.strip():
            return []
        qvec = self._embed(question, is_query=True)
        results = self.collection.query(
            query_embeddings=[qvec], n_results=n_results, where=where
        )
        docs  = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        out = []
        for i, d in enumerate(docs):
            out.append({
                "text":     d,
                "metadata": metas[i] if i < len(metas) else {},
                "distance": dists[i] if i < len(dists) else None,
            })
        return out