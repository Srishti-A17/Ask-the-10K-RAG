"""Ask the 10-K: retrieval-augmented question answering over SEC filings.

Pipeline
1. Ingest: extract text page by page from each 10-K PDF (PyMuPDF) and split it
   into overlapping ~220-word chunks that remember their document and page.
2. Retrieve: two-stage search inside the filing the question is about.
   The LLM first expands the question with the line items and statement names
   likely to appear on the answer page. BM25 (keyword) on the expanded query
   finds 30 candidates; dense embeddings (BAAI/bge-small-en-v1.5)
   re-rank them, and the two rankings are fused with reciprocal rank fusion.
3. Generate: a local open model (Qwen2.5-3B-Instruct, 4-bit GGUF, llama.cpp)
   answers from the retrieved passages only and cites pages as [p.N].
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent
CHUNK_WORDS, OVERLAP = 220, 60
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


@dataclass
class Chunk:
    doc: str
    page: int  # 0-indexed page in the PDF
    text: str


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def chunk_pdf(path: Path) -> list[Chunk]:
    chunks = []
    with fitz.open(path) as pdf:
        for page_no, page in enumerate(pdf):
            words = page.get_text().split()
            step = CHUNK_WORDS - OVERLAP
            for start in range(0, max(len(words), 1), step):
                piece = words[start:start + CHUNK_WORDS]
                if len(piece) < 25:
                    break
                chunks.append(Chunk(path.stem, page_no, " ".join(piece)))
    return chunks


class Index:
    """Two-stage retrieval inside one filing.

    Stage 1: BM25 keyword search over every chunk of the filing (fast).
    Stage 2: the top-30 BM25 chunks are embedded with bge-small-en-v1.5 and
    re-ranked by cosine similarity; the two rankings are fused with
    reciprocal rank fusion (k=60). Embeddings are cached to disk.
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, pdf_dir: Path, cache: Path, embed_path: Path | None = None):
        cache.mkdir(parents=True, exist_ok=True)
        self.cache = cache
        self.embed_path = embed_path or ROOT / "models/bge-small-en-v1.5-f16.gguf"
        self._embedder = None
        self.docs: dict[str, dict] = {}
        for pdf in sorted(pdf_dir.glob("*.pdf")):
            meta = cache / f"{pdf.stem}.json"
            if meta.exists():
                chunks = [Chunk(**c) for c in json.loads(meta.read_text())]
            else:
                chunks = chunk_pdf(pdf)
                meta.write_text(json.dumps([c.__dict__ for c in chunks]))
            vec = cache / f"{pdf.stem}.emb.json"
            emb = {int(k): np.array(v, dtype=np.float32) for k, v in json.loads(vec.read_text()).items()} if vec.exists() else {}
            self.docs[pdf.stem] = {"chunks": chunks, "emb": emb,
                                   "bm25": BM25Okapi([tokenize(c.text) for c in chunks])}

    def _embed(self, text: str) -> np.ndarray:
        if self._embedder is None:
            from llama_cpp import Llama
            self._embedder = Llama(str(self.embed_path), embedding=True, n_ctx=512, n_threads=2, verbose=False)
        v = np.array(self._embedder.embed(text[:1800]), dtype=np.float32)
        return v / np.linalg.norm(v)

    def _doc_vectors(self, doc: str, ids) -> np.ndarray:
        d, new = self.docs[doc], False
        for i in ids:
            if i not in d["emb"]:
                d["emb"][i] = self._embed(d["chunks"][i].text)
                new = True
        if new:
            (self.cache / f"{doc}.emb.json").write_text(json.dumps({k: v.tolist() for k, v in d["emb"].items()}))
        return np.stack([d["emb"][i] for i in ids])

    def search(self, doc: str, query: str, k: int = 5, mode: str = "hybrid", shortlist: int = 30,
               expansion: str = "") -> list[Chunk]:
        d = self.docs[doc]
        keyword_query = f"{query} {expansion}".strip()  # BM25 uses the LLM-expanded query
        bm25_order = [int(i) for i in np.argsort(-d["bm25"].get_scores(tokenize(keyword_query)))[:shortlist]]
        if mode == "bm25":
            return [d["chunks"][i] for i in bm25_order[:k]]
        q = self._embed(self.QUERY_PREFIX + query)
        sims = self._doc_vectors(doc, bm25_order) @ q
        dense_order = [bm25_order[j] for j in np.argsort(-sims)]
        if mode == "dense":
            return [d["chunks"][i] for i in dense_order[:k]]
        fused: dict[int, float] = {}
        for order in (bm25_order, dense_order):  # reciprocal rank fusion (Cormack et al., 2009)
            for r, idx in enumerate(order):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + r + 1)
        return [d["chunks"][i] for i in sorted(fused, key=fused.get, reverse=True)[:k]]


EXPAND = ("Rewrite this question about a company's 10-K filing into a search query. List the exact "
          "line items, financial statement names and section titles that would appear on the page "
          "containing the answer (e.g. 'Consolidated Statements of Cash Flows', 'Purchases of property, "
          "plant and equipment'). Output only the search terms, one line.")


def expand_query(llm, question: str) -> str:
    """Query expansion: the LLM predicts the vocabulary of the page that holds the answer."""
    out = llm.create_chat_completion([{"role": "system", "content": EXPAND},
                                      {"role": "user", "content": question}], max_tokens=60, temperature=0)
    return out["choices"][0]["message"]["content"].strip()


SYSTEM = ("You are a financial analyst answering questions about a company's SEC filing. "
          "Use ONLY the excerpts provided. Show any calculation briefly, give the final answer "
          "with units, and cite the pages you used like [p.12]. If the excerpts do not contain "
          "the answer, say \"Not found in the filing.\"")


def build_prompt(question: str, passages: list[Chunk]) -> list[dict]:
    context = "\n\n".join(f"[p.{c.page + 1}] {c.text}" for c in passages)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Excerpts from {passages[0].doc}:\n\n{context}\n\nQuestion: {question}\nAnswer:"}]


def load_llm(path: str, n_ctx: int = 4096):
    from llama_cpp import Llama
    return Llama(path, n_ctx=n_ctx, n_threads=2, verbose=False, seed=0)


def answer(llm, question: str, passages: list[Chunk] | None, max_tokens: int = 200) -> str:
    if passages:
        messages = build_prompt(question, passages)
    else:  # closed-book baseline: no retrieved context
        messages = [{"role": "system", "content": "You are a financial analyst. Answer concisely with units."},
                    {"role": "user", "content": question}]
    out = llm.create_chat_completion(messages, max_tokens=max_tokens, temperature=0)
    return out["choices"][0]["message"]["content"].strip()


if __name__ == "__main__":
    import sys
    idx = Index(ROOT / "data/pdfs", ROOT / "data/index")
    llm = load_llm(str(ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf"))
    doc, question = sys.argv[1], " ".join(sys.argv[2:])
    hits = idx.search(doc, question, expansion=expand_query(llm, question))
    print(answer(llm, question, hits))
