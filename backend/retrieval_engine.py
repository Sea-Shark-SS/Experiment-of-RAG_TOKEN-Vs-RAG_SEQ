import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import bm25s
import numpy as np
import Stemmer
import torch
from qdrant_client import QdrantClient
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from backend.config import (
    HF_CACHE_DIR,
    OPENSEARCH_INDEX,
    OPENSEARCH_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)

StrategyType = Literal["dense", "bm25", "hybrid", "rerank"]


class HybridRetrievalEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

        self._lock = threading.Lock()
        self.stemmer = Stemmer.Stemmer("english")

        self.qdrant: QdrantClient | None = None
        self.qdrant_url = ""
        self.dense_collection = QDRANT_COLLECTION
        self.connected = False
        self.chunks_by_id: dict[str, dict] = {}
        self.bm25_retriever = None
        self.embed_dim = 1024
        self.embed_model_name = "BAAI/bge-large-en-v1.5"
        self.embed_tok = None
        self.embed_model = None

        # Optional OpenSearch sparse backend
        self.os_client = None
        self.sparse_backend = "BM25S (built from Qdrant payloads)"
        if OPENSEARCH_URL:
            from opensearchpy import OpenSearch
            self.os_client = OpenSearch(hosts=[OPENSEARCH_URL], verify_certs=True)
            self.sparse_backend = f"OpenSearch ({OPENSEARCH_INDEX})"

        # Load Cross-Encoder Reranker once
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.rerank_model_name = (
            "BAAI/bge-reranker-base" if self.device == "cuda" else "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        cache = str(HF_CACHE_DIR)
        self.rerank_tok = AutoTokenizer.from_pretrained(self.rerank_model_name, cache_dir=cache)
        self.rerank_model = AutoModelForSequenceClassification.from_pretrained(
            self.rerank_model_name, torch_dtype=dtype, cache_dir=cache
        ).to(self.device).eval()

        # Auto-connect if Space Secrets / .env provided QDRANT_URL + QDRANT_API_KEY
        if QDRANT_URL and QDRANT_API_KEY and "your_qdrant" not in QDRANT_API_KEY:
            try:
                self.connect_qdrant(QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION)
            except Exception as exc:
                print(f"[Retrieval] Startup Qdrant connection failed ({exc}); waiting for /api/connect.")

    def _ensure_embedder(self, dim: int):
        target_name = "BAAI/bge-large-en-v1.5" if dim == 1024 else "BAAI/bge-small-en-v1.5"
        if self.embed_model is not None and self.embed_model_name == target_name:
            return
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        cache = str(HF_CACHE_DIR)
        self.embed_model_name = target_name
        self.embed_dim = dim
        self.embed_tok = AutoTokenizer.from_pretrained(target_name, cache_dir=cache)
        self.embed_model = AutoModel.from_pretrained(target_name, torch_dtype=dtype, cache_dir=cache).to(self.device).eval()

    def connect_qdrant(self, url: str, api_key: str, collection: str = "active_dense") -> dict:
        with self._lock:
            client = QdrantClient(url=url.strip(), api_key=api_key.strip(), timeout=60)
            available = [c.name for c in client.get_collections().collections]
            aliases = [a.alias_name for a in client.get_aliases().aliases]

            target_coll = collection.strip() or "active_dense"
            if target_coll not in aliases and target_coll not in available:
                if "triviaqa_wikipedia_v1" in available:
                    target_coll = "triviaqa_wikipedia_v1"
                elif available:
                    target_coll = available[0]
                else:
                    raise RuntimeError("No collections found in this Qdrant cluster.")

            info = client.get_collection(collection_name=target_coll)
            vec_cfg = info.config.params.vectors
            dim = int(next(iter(vec_cfg.values())).size) if isinstance(vec_cfg, dict) else int(vec_cfg.size)
            self._ensure_embedder(dim)

            # Scroll payloads directly from Qdrant Cloud (zero zip files needed!)
            corpus_records: list[dict] = []
            offset = None
            while True:
                pts, offset = client.scroll(
                    collection_name=target_coll,
                    limit=500,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in pts:
                    pl = pt.payload or {}
                    cid = str(pl.get("chunk_id") or pt.id)
                    corpus_records.append(
                        {
                            "chunk_id": cid,
                            "doc_id": str(pl.get("doc_id") or cid),
                            "title": str(pl.get("title") or "Wikipedia Passage"),
                            "text": str(pl.get("text") or ""),
                        }
                    )
                if offset is None:
                    break

            chunks_map = {r["chunk_id"]: r for r in corpus_records}

            # Build BM25S sparse index in memory from Qdrant payloads (unless OpenSearch is used)
            bm25_idx = None
            if self.os_client is None and corpus_records:
                bm25_texts = [f"{r['title']} {r['title']} {r['text']}" for r in corpus_records]
                tokens = bm25s.tokenize(bm25_texts, stopwords="en", stemmer=self.stemmer)
                bm25_idx = bm25s.BM25(corpus=corpus_records)
                bm25_idx.index(tokens)

            self.qdrant = client
            self.qdrant_url = url.strip()
            self.dense_collection = target_coll
            self.chunks_by_id = chunks_map
            self.bm25_retriever = bm25_idx
            self.connected = True

            return {
                "connected": True,
                "collection": target_coll,
                "chunks_loaded": len(corpus_records),
                "embedding_dim": dim,
                "embed_model": self.embed_model_name,
            }

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], is_query: bool = True) -> np.ndarray:
        if is_query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        inp = self.embed_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        emb = self.embed_model(**inp).last_hidden_state[:, 0]
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        return emb.cpu().float().numpy()

    def _sparse_search(self, query_text: str, top_k: int) -> list[dict]:
        if self.os_client is not None:
            resp = self.os_client.search(
                index=OPENSEARCH_INDEX,
                body={"size": top_k, "query": {"multi_match": {"query": query_text, "fields": ["title^2", "text"]}}},
            )
            return [{"chunk_id": h["_source"]["chunk_id"], "score": float(h["_score"])} for h in resp["hits"]["hits"]]

        if self.bm25_retriever is None or not self.chunks_by_id:
            return []
        q_tok = bm25s.tokenize([query_text], stopwords="en", stemmer=self.stemmer)
        docs, scores = self.bm25_retriever.retrieve(q_tok, k=min(top_k, len(self.chunks_by_id)))
        return [{"chunk_id": docs[0, i]["chunk_id"], "score": float(scores[0, i])} for i in range(docs.shape[1])]

    def _dense_search(self, vec: list[float], top_k: int) -> list[dict]:
        res = self.qdrant.query_points(
            collection_name=self.dense_collection,
            query=vec,
            limit=top_k,
            with_payload=["chunk_id"],
        ).points
        return [
            {"chunk_id": str((pt.payload or {}).get("chunk_id") or pt.id), "score": float(pt.score)}
            for pt in res
        ]

    @torch.inference_mode()
    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        pairs = [[query, f"{c['title']} | {c['text']}"] for c in candidates]
        inp = self.rerank_tok(pairs, padding=True, truncation=True, max_length=384, return_tensors="pt").to(self.device)
        logits = self.rerank_model(**inp).logits.view(-1).float().cpu().numpy()

        for c, logit in zip(candidates, logits):
            c["cross_encoder_score"] = round(float(logit), 4)

        reranked = sorted(candidates, key=lambda x: x["cross_encoder_score"], reverse=True)[:top_k]
        scores = np.array([c["cross_encoder_score"] for c in reranked], dtype=np.float64)
        exp_s = np.exp(scores - np.max(scores))
        for c, prior in zip(reranked, exp_s / exp_s.sum()):
            c["p_eta"] = round(float(prior), 4)
        return reranked

    def search(
        self,
        query: str,
        strategy: StrategyType = "rerank",
        top_k: int = 5,
        rewritten_query: str | None = None,
        hyde_passage: str | None = None,
        k_rrf: int = 60,
    ) -> dict:
        if not self.connected or self.qdrant is None:
            raise RuntimeError("Qdrant is not connected. Provide QDRANT_URL & QDRANT_API_KEY first.")

        t0 = time.perf_counter()
        pool_k = max(15, top_k * 3)
        q_eff = rewritten_query or query

        q_vec = self.encode_texts([query], is_query=True)[0].tolist()
        hyde_vec = self.encode_texts([hyde_passage], is_query=False)[0].tolist() if hyde_passage else None

        sparse_hits, dense_hits, hyde_hits = [], [], []
        if strategy == "bm25":
            sparse_hits = self._sparse_search(q_eff, pool_k)
        elif strategy == "dense":
            dense_hits = self._dense_search(q_vec, pool_k)
        else:
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_sp = pool.submit(self._sparse_search, q_eff, pool_k)
                f_dn = pool.submit(self._dense_search, q_vec, pool_k)
                f_hy = pool.submit(self._dense_search, hyde_vec, pool_k) if hyde_vec else None
                sparse_hits = f_sp.result()
                dense_hits = f_dn.result()
                hyde_hits = f_hy.result() if f_hy else []

        candidates_map: dict[str, dict] = {}

        def _ensure(cid: str) -> dict | None:
            if cid not in self.chunks_by_id:
                return None
            if cid not in candidates_map:
                row = self.chunks_by_id[cid]
                candidates_map[cid] = {
                    "chunk_id": cid,
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "text": row["text"],
                    "bm25_score": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "dense_rank": None,
                    "hyde_rank": None,
                    "rrf_score": 0.0,
                    "rrf_rank": None,
                    "cross_encoder_score": None,
                    "p_eta": None,
                }
            return candidates_map[cid]

        for rank, h in enumerate(sparse_hits, 1):
            e = _ensure(h["chunk_id"])
            if e:
                e["bm25_score"] = round(h["score"], 4)
                e["bm25_rank"] = rank
                e["rrf_score"] += 1.0 / (k_rrf + rank)

        for rank, h in enumerate(dense_hits, 1):
            e = _ensure(h["chunk_id"])
            if e:
                e["dense_score"] = round(h["score"], 4)
                e["dense_rank"] = rank
                e["rrf_score"] += 1.0 / (k_rrf + rank)

        for rank, h in enumerate(hyde_hits, 1):
            e = _ensure(h["chunk_id"])
            if e:
                e["hyde_rank"] = rank
                e["rrf_score"] += 0.7 / (k_rrf + rank)

        if strategy == "bm25":
            ordered = sorted(candidates_map.values(), key=lambda x: x["bm25_score"] or 0.0, reverse=True)
        elif strategy == "dense":
            ordered = sorted(candidates_map.values(), key=lambda x: x["dense_score"] or -1.0, reverse=True)
        else:
            ordered = sorted(candidates_map.values(), key=lambda x: x["rrf_score"], reverse=True)

        for r_idx, item in enumerate(ordered, 1):
            item["rrf_score"] = round(item["rrf_score"], 5)
            item["rrf_rank"] = r_idx

        if strategy == "rerank":
            final_docs = self._rerank(query, ordered[:pool_k], top_k=top_k)
        else:
            final_docs = ordered[:top_k]
            raw_scores = np.array([
                (d["bm25_score"] or 0.0) if strategy == "bm25" else (d["dense_score"] or 0.0) if strategy == "dense" else d["rrf_score"] * 20.0
                for d in final_docs
            ], dtype=np.float64)
            if len(raw_scores):
                exp_s = np.exp(raw_scores - np.max(raw_scores))
                for d, p in zip(final_docs, exp_s / exp_s.sum()):
                    d["p_eta"] = round(float(p), 4)

        for idx, d in enumerate(final_docs, 1):
            d["source_label"] = f"Source {idx}"

        return {
            "docs": final_docs,
            "total_candidates": len(candidates_map),
            "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
        }