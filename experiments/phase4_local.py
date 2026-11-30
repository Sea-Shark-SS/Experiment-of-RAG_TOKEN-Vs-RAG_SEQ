# --- START OF FILE phase4_local.py ---

# ==============================================================================
# PRE-PHASE 4 (QUERY WRITING & VALIDATION: 25..35 QUERIES) + PHASE 4 (PYSPARK)
# Matches Phase 3 (`phase3_local_cpu.py`) directly with ZERO edits to Phase 3:
#   - Uses Phase 3 objects: retriever (BM25S + Qdrant HNSW/.npy + HyDE + RRF + Cross-Encoder),
#     rag_token (QwenRAGTokenGenerator), rag_sequence (QwenRAGSequenceGenerator),
#     qwen_generate_text (for LLM-Only baseline), encode_texts, chunks_df, chunks_by_id
#   - Enforces 25..35 queries comparing RAG-Token vs RAG-Sequence vs LLM-Only (1-5 Rubric)
#   - Computes Precision@K, Recall@K, MRR@10, Hit@K, NDCG@10, Cross-Encoder P@K Gain,
#     Latency (P50/P95/P99), QPS, Paired t-test & Wilcoxon tests, Failure Cases & Report
#
# LOCAL VERSION (Windows / VS Code / PowerShell / HP EliteBook 845 G8, CPU)
# ==============================================================================

import gc
import glob
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

# [LOCAL] Spark on Windows needs Java, and workers must use this same Python
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
if not os.environ.get("JAVA_HOME"):
    for _pattern in (
        r"C:\Program Files\Eclipse Adoptium\jdk-17*",
        r"C:\Program Files\Eclipse Adoptium\jdk-11*",
        r"C:\Program Files\Eclipse Adoptium\jdk-21*",
        r"C:\Program Files\Microsoft\jdk-17*",
        r"C:\Program Files\Java\jdk-17*",
        r"C:\Program Files\Java\jdk-11*",
    ):
        _found = sorted(glob.glob(_pattern))
        if _found:
            os.environ["JAVA_HOME"] = _found[-1]
            os.environ["PATH"] = os.path.join(_found[-1], "bin") + os.pathsep + os.environ.get("PATH", "")
            break

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # [LOCAL] safe console output on Windows
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd
import torch
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from scipy import stats
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# [LOCAL] Work from the script folder (same folder as the Phase 3 script)
if "__file__" in globals():
    try:
        os.chdir(Path(__file__).resolve().parent)
    except Exception:
        pass

# Verify Phase 3 objects are loaded in memory
required_objs = [
    "retriever", "rag_token", "rag_sequence", "chunks_df",
    "chunks_by_id", "encode_texts", "qwen_generate_text", "DEVICE", "CACHE"
]
missing = [name for name in required_objs if name not in globals()]

# [LOCAL] If you ran this file on its own, offer to run Phase 3 first (same session)
if missing:
    print(f"Phase 3 objects not found in memory: {missing}")
    _here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    _p3 = next((p for p in (_here / "phase3_local_cpu.py", _here / "phase3_local.py") if p.exists()), None)
    if _p3 is not None:
        ans = input(f"Run Phase 3 now from '{_p3.name}' (this takes a while: loads models + runs its demo)? [y/n]: ").strip().lower()
        if ans == "y":
            _ns = runpy.run_path(str(_p3), run_name="phase3_session")
            globals().update({k: v for k, v in _ns.items() if not (k.startswith("__") and k.endswith("__"))})
            missing = [name for name in required_objs if name not in globals()]
if missing:
    raise RuntimeError(
        f"Missing Phase 3 objects {missing}. Run Phase 3 first in the SAME Python session, e.g.:\n"
        f"  python -i phase3_local_cpu.py\n"
        f"  >>> exec(open('phase4_local.py', encoding='utf-8').read())"
    )

PHASE4_DIR = Path("./triviaqa_phase4_analytics")
PHASE4_DIR.mkdir(parents=True, exist_ok=True)

VECTOR_BACKEND = (
    f"Qdrant Cloud HNSW ({aliases['active_dense']})"
    if globals().get("use_qdrant_cloud", False) and "aliases" in globals()
    else "Local .npy MIPS Fallback"
)
print(f"Phase 4 connected to Phase 3 dense backend: {VECTOR_BACKEND}")


# ==============================================================================
# STEP 3.9A: PRE-GENERATED LIST OF 35 TEST QUERIES (WITH EXPECTED KEYWORDS)
# ==============================================================================
PREGENERATED_35_QUERIES = [
    {"qid": 1,  "query": "Which country won the first FIFA World Cup in 1930?", "keywords": ["uruguay", "1930", "world cup"]},
    {"qid": 2,  "query": "Who wrote the novel Pride and Prejudice?", "keywords": ["jane austen", "austen"]},
    {"qid": 3,  "query": "What is the capital city of Australia?", "keywords": ["canberra"]},
    {"qid": 4,  "query": "Which planet in our solar system is known as the Red Planet?", "keywords": ["mars"]},
    {"qid": 5,  "query": "Who painted the Mona Lisa?", "keywords": ["leonardo da vinci", "da vinci"]},
    {"qid": 6,  "query": "In what year did the Titanic sink in the North Atlantic?", "keywords": ["1912", "titanic"]},
    {"qid": 7,  "query": "What chemical element has the symbol Au?", "keywords": ["gold"]},
    {"qid": 8,  "query": "Who was the first person to walk on the Moon?", "keywords": ["neil armstrong", "armstrong"]},
    {"qid": 9,  "query": "Which river flows through Cairo, Egypt?", "keywords": ["nile"]},
    {"qid": 10, "query": "Who composed the Fifth Symphony and Fur Elise?", "keywords": ["beethoven", "ludwig van beethoven"]},
    {"qid": 11, "query": "What is the largest ocean on Earth?", "keywords": ["pacific"]},
    {"qid": 12, "query": "Which British playwright wrote Hamlet and Macbeth?", "keywords": ["william shakespeare", "shakespeare"]},
    {"qid": 13, "query": "In which city is the Colosseum located?", "keywords": ["rome"]},
    {"qid": 14, "query": "Who discovered penicillin in 1928?", "keywords": ["alexander fleming", "fleming"]},
    {"qid": 15, "query": "What is the currency used in Japan?", "keywords": ["yen"]},
    {"qid": 16, "query": "Which mountain is the tallest above sea level on Earth?", "keywords": ["everest", "mount everest"]},
    {"qid": 17, "query": "Who was the first President of the United States?", "keywords": ["george washington", "washington"]},
    {"qid": 18, "query": "Which gas makes up the majority of Earth's atmosphere?", "keywords": ["nitrogen"]},
    {"qid": 19, "query": "What is the boiling point of water at standard sea-level pressure?", "keywords": ["100", "212"]},
    {"qid": 20, "query": "Who wrote The Hobbit and The Lord of the Rings?", "keywords": ["tolkien", "j. r. r. tolkien"]},
    {"qid": 21, "query": "Which country gifted the Statue of Liberty to the United States?", "keywords": ["france"]},
    {"qid": 22, "query": "What is the smallest prime number?", "keywords": ["2", "two"]},
    {"qid": 23, "query": "Which scientist formulated the theory of general relativity?", "keywords": ["albert einstein", "einstein"]},
    {"qid": 24, "query": "In which sport do players compete for the Wimbledon title?", "keywords": ["tennis"]},
    {"qid": 25, "query": "What is the capital city of Canada?", "keywords": ["ottawa"]},
    {"qid": 26, "query": "Which organ in the human body pumps blood?", "keywords": ["heart"]},
    {"qid": 27, "query": "Who invented the World Wide Web in 1989?", "keywords": ["tim berners-lee", "berners-lee"]},
    {"qid": 28, "query": "Which continent has the largest land area?", "keywords": ["asia"]},
    {"qid": 29, "query": "What is the hardest naturally occurring mineral on the Mohs scale?", "keywords": ["diamond"]},
    {"qid": 30, "query": "Which ancient civilization built Machu Picchu?", "keywords": ["inca"]},
    {"qid": 31, "query": "Who wrote the novel 1984 and Animal Farm?", "keywords": ["george orwell", "orwell"]},
    {"qid": 32, "query": "Which metal is liquid at standard room temperature?", "keywords": ["mercury"]},
    {"qid": 33, "query": "In what year did World War II end?", "keywords": ["1945"]},
    {"qid": 34, "query": "Which European country is famous for the Eiffel Tower?", "keywords": ["france", "paris"]},
    {"qid": 35, "query": "What is the speed of light in vacuum approximately in km/s?", "keywords": ["300,000", "299,792", "300000"]},
]


# ==============================================================================
# STEP 3.9B: INTERACTIVE QUERY WRITING SELECTOR (25 TO 35 QUERIES)
# ==============================================================================
def collect_evaluation_queries() -> list[dict]:
    print("=" * 75)
    print("QUERY WRITING & VALIDATION SETUP (Phase 4 Benchmark: 25 to 35 Queries)")
    print("  [1] Use Pre-Generated 35-Query List (built into script)")
    print("  [2] Enter User-Defined Queries (interactive input)")
    print("=" * 75)

    while True:
        mode = input("Select query source (1 or 2): ").strip()
        if mode in {"1", "2"}:
            break
        print("Invalid choice. Please enter '1' or '2'.")

    while True:
        raw_n = input("How many queries to evaluate? (min 25, max 35; 30-35 recommended): ").strip()
        if raw_n.isdigit() and 25 <= int(raw_n) <= 35:
            n_queries = int(raw_n)
            break
        print("Invalid count. Please enter a number between 25 and 35.")

    if n_queries < 30:
        print(f"Note: {n_queries} queries satisfy >=20 generation evaluation; >=30 is recommended for Section 3.7 retrieval.")

    if mode == "1":
        selected = PREGENERATED_35_QUERIES[:n_queries]
        print(f"\nSelected {len(selected)} pre-generated queries (independent of Phase 3 demo queries).")
        return selected

    user_queries = []
    print(f"\nEnter {n_queries} custom queries (between 25 and 35):")
    for idx in range(1, n_queries + 1):
        while True:
            q_text = input(f"  Query {idx}/{n_queries}: ").strip()
            if q_text:
                break
            print("  Query cannot be empty. Please type a question.")
        kw_raw = input("    Optional expected answer keywords (comma-separated, or press Enter to skip): ").strip()
        keywords = [k.strip().lower() for k in kw_raw.split(",") if k.strip()] if kw_raw else []
        user_queries.append({"qid": idx, "query": q_text, "keywords": keywords})

    print(f"\nCollected {len(user_queries)} user-defined queries for validation & Phase 4.")
    return user_queries


eval_queries = collect_evaluation_queries()


# ==============================================================================
# STEP 3.9C: RELEVANCE ORACLE, RETRIEVAL HELPERS & 1-5 RUBRIC SCORING
# ==============================================================================
ORACLE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# [LOCAL] Reuse Phase 3's already-loaded MiniLM reranker if identical to save RAM on 16GB CPU
if globals().get("RERANK_MODEL_NAME") == ORACLE_MODEL and "rerank_tok" in globals() and "rerank_model" in globals():
    oracle_tok = rerank_tok
    oracle_model = rerank_model
else:
    oracle_tok = AutoTokenizer.from_pretrained(ORACLE_MODEL, cache_dir=CACHE)
    oracle_model = AutoModelForSequenceClassification.from_pretrained(ORACLE_MODEL, cache_dir=CACHE).to(DEVICE).eval()


@torch.inference_mode()
def judge_pooled_relevance(query: str, keywords: list[str], pooled_docs: list[dict]) -> dict[str, int]:
    """
    Assigns graded relevance {0: irrelevant, 1: partial, 2: highly relevant}
    over pooled candidates from Naive, Hybrid_PreRerank, and Hybrid.
    """
    if not pooled_docs:
        return {}
    pairs = [[query, f"{d['title']} | {d['text']}"] for d in pooled_docs]
    inp = oracle_tok(pairs, padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEVICE)
    scores = oracle_model(**inp).logits.view(-1).float().cpu().numpy()

    rel_map = {}
    for doc, sc in zip(pooled_docs, scores):
        text_lower = f"{doc['title']} {doc['text']}".lower()
        kw_hit = any(kw in text_lower for kw in keywords) if keywords else False
        if (sc >= 1.5 and (not keywords or kw_hit)) or (kw_hit and sc >= 0.0):
            rel = 2
        elif sc >= 0.0 or kw_hit:
            rel = 1
        else:
            rel = 0
        rel_map[doc["chunk_id"]] = rel
    return rel_map


def compute_ir_metrics(ranked_chunk_ids: list[str], rel_map: dict[str, int]) -> dict:
    """Computes Precision@1/5/10, Recall@1/5/10, Hit@1/5/10, MRR@10, and NDCG@10."""
    top10 = ranked_chunk_ids[:10]
    rels = [rel_map.get(cid, 0) for cid in top10]
    total_relevant = sum(1 for r in rel_map.values() if r >= 1)

    def _prec_at(k: int) -> float:
        return sum(1 for r in rels[:k] if r >= 1) / float(k)

    def _rec_at(k: int) -> float:
        if total_relevant == 0:
            return 0.0
        return sum(1 for r in rels[:k] if r >= 1) / float(total_relevant)

    hit1 = 1.0 if any(r >= 1 for r in rels[:1]) else 0.0
    hit5 = 1.0 if any(r >= 1 for r in rels[:5]) else 0.0
    hit10 = 1.0 if any(r >= 1 for r in rels[:10]) else 0.0

    mrr10 = 0.0
    for rank, r in enumerate(rels, start=1):
        if r >= 1:
            mrr10 = 1.0 / rank
            break

    dcg = sum(((2 ** r) - 1) / math.log2(rank + 1) for rank, r in enumerate(rels, start=1))
    ideal_rels = sorted(rel_map.values(), reverse=True)[:10]
    idcg = sum(((2 ** r) - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
    ndcg10 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "precision_at_1": _prec_at(1),
        "precision_at_5": _prec_at(5),
        "precision_at_10": _prec_at(10),
        "recall_at_1": _rec_at(1),
        "recall_at_5": _rec_at(5),
        "recall_at_10": _rec_at(10),
        "hit_at_1": hit1,
        "hit_at_5": hit5,
        "hit_at_10": hit10,
        "mrr_at_10": mrr10,
        "ndcg_at_10": ndcg10,
    }


def naive_dense_retrieve(query: str, top_k: int = 10) -> tuple[list[dict], float]:
    """Naive Baseline: single dense vector search only (Qdrant HNSW / .npy fallback; no HyDE, no BM25, no RRF, no rerank)."""
    t0 = time.perf_counter()
    q_vec = encode_texts([query], is_query=True)[0].tolist()
    hits = retriever._dense_search(q_vec, top_k=top_k)
    docs = [chunks_by_id[h["chunk_id"]] for h in hits if h["chunk_id"] in chunks_by_id]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return docs, latency_ms


def hybrid_retrieve_with_pre_rerank(query: str, top_k: int = 10) -> dict:
    """
    Runs Phase 3's exact hybrid pipeline steps in one pass:
      rewrite_and_hyde -> encode_texts -> parallel_retrieve_and_rrf -> cross_encoder_rerank
    Returns BOTH pre-rerank RRF docs (to measure Cross-Encoder Precision@K gain)
    and reranked docs (with exact Top-5 p_eta priors for RAG-Token & RAG-Sequence).
    """
    t0 = time.perf_counter()
    rewritten, hyde_doc = retriever.rewrite_and_hyde(query)
    q_vec = encode_texts([query], is_query=True)[0].tolist()
    hyde_vec = encode_texts([hyde_doc], is_query=False)[0].tolist()
    rrf_cands = retriever.parallel_retrieve_and_rrf(query, rewritten, q_vec, hyde_vec)
    pre_rerank_ms = (time.perf_counter() - t0) * 1000.0

    # Copy dicts so in-place rerank_score/p_eta mutations don't affect pre-rerank metadata
    pre_rerank_docs = [dict(d) for d in rrf_cands[:top_k]]
    rerank_pool_copy = [dict(d) for d in rrf_cands]
    reranked_top10 = retriever.cross_encoder_rerank(
        query, rerank_pool_copy, top_k=top_k, temp=retriever.params["prior_temp"]
    )
    hybrid_ms = (time.perf_counter() - t0) * 1000.0

    # Exact Top-5 p_eta normalization (matches retriever.retrieve(..., top_k=5) bit-for-bit)
    top5_docs = [dict(d) for d in reranked_top10[:5]]
    if top5_docs:
        temp = max(retriever.params["prior_temp"], 1e-4)
        scores = np.array([d["rerank_score"] / temp for d in top5_docs], dtype=np.float64)
        exp_s = np.exp(scores - np.max(scores))
        priors = exp_s / exp_s.sum()
        for d, p in zip(top5_docs, priors):
            d["p_eta"] = float(p)

    return {
        "pre_rerank_docs": pre_rerank_docs,
        "pre_rerank_ms": pre_rerank_ms,
        "hybrid_docs": reranked_top10,
        "top5_docs": top5_docs,
        "hybrid_ms": hybrid_ms,
    }


def llm_only_generate(query: str, max_new_tokens: int = 36) -> tuple[str, float]:
    """Section 3.7 LLM-Only Baseline (No Retrieval) using Phase 3's qwen_generate_text."""
    prompt = (
        "Answer the following question concisely in 1-2 sentences using only your own knowledge. "
        "If you are not sure, state that you are unsure.\n"
        f"Question: {query}\nAnswer:"
    )
    t0 = time.perf_counter()
    answer = qwen_generate_text(prompt, max_new_tokens=max_new_tokens)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return answer.strip(), latency_ms


def score_answer_rubric_1_to_5(
    query: str,
    answer: str,
    context_docs: list[dict],
    keywords: list[str],
    has_retrieval: bool = True,
) -> dict:
    """
    CSE488 Section 3.7 1-5 Rubric:
      - correctness_1_5: alignment with expected keywords + oracle QA match
      - groundedness_1_5: faithfulness to retrieved context (LLM-Only has no context -> 1)
      - relevance_1_5: directness and helpfulness in answering the query
    """
    ans_clean = answer.strip()
    ans_lower = ans_clean.lower()
    is_refusal = any(
        phrase in ans_lower
        for phrase in ("not enough information", "insufficient", "cannot answer", "i am unsure", "do not know", "don't know", "not mentioned")
    )
    kw_match = any(kw in ans_lower for kw in keywords) if keywords else None
    ctx_blob = " ".join(f"{d['title']} {d['text']}" for d in context_docs[:3]) if context_docs else ""

    with torch.inference_mode():
        q_ans_inp = oracle_tok([[query, ans_clean or "empty"]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        qa_logit = float(oracle_model(**q_ans_inp).logits.view(-1)[0].item())

        if ctx_blob:
            ctx_inp = oracle_tok([[f"{query} {ans_clean}", ctx_blob]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
            support_logit = float(oracle_model(**ctx_inp).logits.view(-1)[0].item())
        else:
            support_logit = -5.0

    # 1) Correctness (1-5)
    if not ans_clean:
        correctness = 1
    elif kw_match is True:
        correctness = 5 if qa_logit >= 0.0 else 4
    elif kw_match is False:
        correctness = 2 if (is_refusal or qa_logit >= 0.5) else 1
    else:
        if qa_logit >= 2.0 and support_logit >= 0.5:
            correctness = 5
        elif qa_logit >= 0.5:
            correctness = 4
        elif qa_logit >= -1.0:
            correctness = 3
        else:
            correctness = 2

    # 2) Groundedness (1-5)
    if not has_retrieval or not context_docs:
        groundedness = 1
    elif not ans_clean:
        groundedness = 1
    elif support_logit >= 2.0:
        groundedness = 5
    elif support_logit >= 0.5:
        groundedness = 4
    elif support_logit >= -0.5 or is_refusal:
        groundedness = 3
    elif support_logit >= -2.0:
        groundedness = 2
    else:
        groundedness = 1

    # 3) Relevance (1-5)
    if not ans_clean:
        relevance = 1
    elif qa_logit >= 2.5 and not is_refusal:
        relevance = 5
    elif qa_logit >= 0.5 and not is_refusal:
        relevance = 4
    elif qa_logit >= -1.0 or is_refusal:
        relevance = 3
    elif qa_logit >= -2.5:
        relevance = 2
    else:
        relevance = 1

    grounded_pass = bool(has_retrieval and groundedness >= 3 and len(ans_clean) > 0)
    passed = bool(grounded_pass and (kw_match is None or kw_match))

    return {
        "correctness_1_5": int(correctness),
        "groundedness_1_5": int(groundedness),
        "relevance_1_5": int(relevance),
        "keyword_match": "N/A" if kw_match is None else str(bool(kw_match)),
        "support_score": round(support_logit, 3),
        "grounded": grounded_pass,
        "passed": passed,
    }


# ==============================================================================
# STEP 3.9D: RUN VALIDATION OVER THE 25..35 SELECTED QUERIES
# ==============================================================================
print(f"\nRunning Validation on {len(eval_queries)} queries (Naive vs Hybrid + RAG-Token vs RAG-Sequence vs LLM-Only)...")
retrieval_records = []
generation_records = []
validation_logs = []

for item in tqdm(eval_queries, desc="Validating queries"):
    qid = item["qid"]
    q = item["query"]
    kws = item["keywords"]

    # 1. Naive Dense Retrieval (Top-10)
    naive_docs, naive_ms = naive_dense_retrieve(q, top_k=10)

    # 2. Phase 3 Hybrid Pre-Rerank & Hybrid Cross-Encoder Retrieval (Top-10 IR; Top-5 to Qwen3.5)
    hyb_out = hybrid_retrieve_with_pre_rerank(q, top_k=10)
    pre_rerank_docs = hyb_out["pre_rerank_docs"]
    pre_rerank_ms = hyb_out["pre_rerank_ms"]
    hybrid_docs = hyb_out["hybrid_docs"]
    top5_docs = hyb_out["top5_docs"]
    hybrid_ms = hyb_out["hybrid_ms"]

    # 3. Independent Pooled Relevance Judgment across all 3 candidate pools
    pooled_map = {d["chunk_id"]: d for d in naive_docs + pre_rerank_docs + hybrid_docs}
    rel_map = judge_pooled_relevance(q, kws, list(pooled_map.values()))

    naive_metrics = compute_ir_metrics([d["chunk_id"] for d in naive_docs], rel_map)
    pre_metrics = compute_ir_metrics([d["chunk_id"] for d in pre_rerank_docs], rel_map)
    hybrid_metrics = compute_ir_metrics([d["chunk_id"] for d in hybrid_docs], rel_map)

    retrieval_records.append({"query_id": qid, "system": "Naive", "latency_ms": float(naive_ms), **naive_metrics})
    retrieval_records.append({"query_id": qid, "system": "Hybrid_PreRerank", "latency_ms": float(pre_rerank_ms), **pre_metrics})
    retrieval_records.append({"query_id": qid, "system": "Hybrid", "latency_ms": float(hybrid_ms), **hybrid_metrics})

    # 4. Qwen3.5 Generation: RAG-Token vs RAG-Sequence vs LLM-Only Baseline
    if top5_docs:
        t0_tok = time.perf_counter()
        tok_out = rag_token.generate(q, top5_docs, max_new_tokens=36)
        tok_ms = (time.perf_counter() - t0_tok) * 1000.0
        tok_ans = tok_out["answer"]
        tok_unique_sources = len({doc for _, doc in tok_out.get("token_attributions", [])})

        t0_seq = time.perf_counter()
        seq_out = rag_sequence.generate(q, top5_docs, max_new_tokens=36)
        seq_ms = (time.perf_counter() - t0_seq) * 1000.0
        seq_ans = seq_out["answer"]
        seq_top_lp = float(seq_out["candidates"][0]["log_prob"]) if seq_out.get("candidates") else -999.0
    else:
        tok_ans, tok_ms, tok_unique_sources = "", 0.0, 0
        seq_ans, seq_ms, seq_top_lp = "", 0.0, -999.0

    tok_rubric = score_answer_rubric_1_to_5(q, tok_ans, top5_docs, kws, has_retrieval=True)
    seq_rubric = score_answer_rubric_1_to_5(q, seq_ans, top5_docs, kws, has_retrieval=True)

    llm_ans, llm_ms = llm_only_generate(q, max_new_tokens=36)
    llm_rubric = score_answer_rubric_1_to_5(q, llm_ans, [], kws, has_retrieval=False)

    generation_records.extend([
        {"query_id": qid, "query": q, "system": "RAG-Token", "answer": tok_ans, "latency_ms": float(tok_ms), **tok_rubric},
        {"query_id": qid, "query": q, "system": "RAG-Sequence", "answer": seq_ans, "latency_ms": float(seq_ms), **seq_rubric},
        {"query_id": qid, "query": q, "system": "LLM-Only", "answer": llm_ans, "latency_ms": float(llm_ms), **llm_rubric},
    ])

    validation_logs.append(
        {
            "query_id": qid,
            "query": q,
            "naive_p10": round(naive_metrics["precision_at_10"], 4),
            "hybrid_p10": round(hybrid_metrics["precision_at_10"], 4),
            "naive_r10": round(naive_metrics["recall_at_10"], 4),
            "hybrid_r10": round(hybrid_metrics["recall_at_10"], 4),
            "naive_mrr10": round(naive_metrics["mrr_at_10"], 4),
            "hybrid_mrr10": round(hybrid_metrics["mrr_at_10"], 4),
            "naive_ndcg10": round(naive_metrics["ndcg_at_10"], 4),
            "hybrid_ndcg10": round(hybrid_metrics["ndcg_at_10"], 4),
            "rag_token_answer": tok_ans,
            "rag_token_passed": tok_rubric["passed"],
            "rag_token_corr": tok_rubric["correctness_1_5"],
            "rag_token_ground": tok_rubric["groundedness_1_5"],
            "rag_token_rel": tok_rubric["relevance_1_5"],
            "rag_token_sources": tok_unique_sources,
            "rag_token_ms": round(tok_ms, 1),
            "rag_sequence_answer": seq_ans,
            "rag_sequence_passed": seq_rubric["passed"],
            "rag_sequence_corr": seq_rubric["correctness_1_5"],
            "rag_sequence_ground": seq_rubric["groundedness_1_5"],
            "rag_sequence_rel": seq_rubric["relevance_1_5"],
            "rag_sequence_top_lp": round(seq_top_lp, 3),
            "rag_sequence_ms": round(seq_ms, 1),
            "llm_only_answer": llm_ans,
            "llm_only_corr": llm_rubric["correctness_1_5"],
            "llm_only_ground": llm_rubric["groundedness_1_5"],
            "llm_only_rel": llm_rubric["relevance_1_5"],
            "llm_only_ms": round(llm_ms, 1),
        }
    )

# Persist evaluation logs for Phase 4 Spark Analytics
ret_log_path = PHASE4_DIR / "retrieval_eval_logs.jsonl"
gen_log_path = PHASE4_DIR / "generation_eval_logs.jsonl"
val_log_path = PHASE4_DIR / "answer_validation_logs.jsonl"

ret_log_path.write_text("\n".join(json.dumps(r) for r in retrieval_records), encoding="utf-8")
gen_log_path.write_text("\n".join(json.dumps(r) for r in generation_records), encoding="utf-8")
val_log_path.write_text("\n".join(json.dumps(r) for r in validation_logs), encoding="utf-8")

print("\n--- Per-Query RAG-Token vs RAG-Sequence vs LLM-Only Preview (First 10 Shown) ---")
val_df_preview = pd.DataFrame(validation_logs)
for _, row in val_df_preview.head(10).iterrows():
    print(
        f"[Q{row['query_id']}] {row['query'][:58]}...\n"
        f"   RAG-Token    ({'PASS' if row['rag_token_passed'] else 'FAIL'} | C:{row['rag_token_corr']} G:{row['rag_token_ground']} R:{row['rag_token_rel']} | {row['rag_token_ms']}ms): {row['rag_token_answer'][:70]}\n"
        f"   RAG-Sequence ({'PASS' if row['rag_sequence_passed'] else 'FAIL'} | C:{row['rag_sequence_corr']} G:{row['rag_sequence_ground']} R:{row['rag_sequence_rel']} | {row['rag_sequence_ms']}ms): {row['rag_sequence_answer'][:70]}\n"
        f"   LLM-Only     (NoRet | C:{row['llm_only_corr']} G:{row['llm_only_ground']} R:{row['llm_only_rel']} | {row['llm_only_ms']}ms): {row['llm_only_answer'][:70]}"
    )

gc.collect()


# ==============================================================================
# PHASE 4: BIG DATA ANALYTICS & MANDATORY RAG EVALUATION (PYSPARK JOB)
# ==============================================================================
print("\n" + "=" * 75)
print(f"PHASE 4: SPARK BIG DATA ANALYTICS & EVALUATION (N = {len(eval_queries)} queries)")
print(f"Vector DB Backend: {VECTOR_BACKEND}")
print("=" * 75)

spark = (
    SparkSession.builder.master("local[*]")
    .appName("Phase4_RAG_Analytics_Evaluation")
    .config("spark.ui.showConsoleProgress", "false")
    .config("spark.driver.host", "127.0.0.1")           # [LOCAL] avoids Windows hostname/network issues
    .config("spark.driver.bindAddress", "127.0.0.1")    # [LOCAL]
    .config("spark.sql.shuffle.partitions", "4")        # [LOCAL] faster shuffle for evaluation logs
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# [LOCAL] file:///C:/... URIs are the reliable way to give Spark a local Windows path
spark_ret_df = spark.read.json(ret_log_path.resolve().as_uri())
spark_gen_df = spark.read.json(gen_log_path.resolve().as_uri())

# 1. Spark Aggregation: Precision@K, Recall@K, MRR@10, Hit@K, NDCG@10, Latency (P50/P95/P99), QPS
spark_summary_df = (
    spark_ret_df.groupBy("system")
    .agg(
        F.count("*").alias("num_queries"),
        F.round(F.avg("precision_at_5"), 4).alias("P@5"),
        F.round(F.avg("precision_at_10"), 4).alias("P@10"),
        F.round(F.avg("recall_at_5"), 4).alias("R@5"),
        F.round(F.avg("recall_at_10"), 4).alias("R@10"),
        F.round(F.avg("mrr_at_10"), 4).alias("MRR@10"),
        F.round(F.avg("hit_at_10"), 4).alias("Hit@10"),
        F.round(F.avg("ndcg_at_10"), 4).alias("NDCG@10"),
        F.round(F.expr("percentile_approx(latency_ms, 0.50)"), 2).alias("P50_ms"),
        F.round(F.expr("percentile_approx(latency_ms, 0.95)"), 2).alias("P95_ms"),
        F.round(F.expr("percentile_approx(latency_ms, 0.99)"), 2).alias("P99_ms"),
        F.round(F.count("*") / (F.sum("latency_ms") / 1000.0), 2).alias("QPS"),
    )
    .orderBy("system")
)

print("\n[Spark Job 1] Retrieval Quality & Latency Profiling (Naive vs. Hybrid_PreRerank vs. Hybrid):")
spark_summary_df.show(truncate=False)

ret_summary_pd = spark_summary_df.toPandas()
if {"Hybrid_PreRerank", "Hybrid"}.issubset(set(ret_summary_pd["system"].values)):
    pre_row = ret_summary_pd[ret_summary_pd["system"] == "Hybrid_PreRerank"].iloc[0]
    hyb_row = ret_summary_pd[ret_summary_pd["system"] == "Hybrid"].iloc[0]
    print(
        f"[Cross-Encoder Reranker Gain] "
        f"P@5: {pre_row['P@5']:.4f} -> {hyb_row['P@5']:.4f} ({hyb_row['P@5'] - pre_row['P@5']:+.4f}) | "
        f"P@10: {pre_row['P@10']:.4f} -> {hyb_row['P@10']:.4f} ({hyb_row['P@10'] - pre_row['P@10']:+.4f}) | "
        f"MRR@10: {pre_row['MRR@10']:.4f} -> {hyb_row['MRR@10']:.4f} ({hyb_row['MRR@10'] - pre_row['MRR@10']:+.4f})"
    )

# 2. Spark Aggregation: Generation Comparison (RAG-Token vs RAG-Sequence vs LLM-Only)
spark_gen_summary = (
    spark_gen_df.groupBy("system")
    .agg(
        F.count("*").alias("num_queries"),
        F.round(F.avg("correctness_1_5"), 3).alias("Correctness_1_5"),
        F.round(F.avg("groundedness_1_5"), 3).alias("Groundedness_1_5"),
        F.round(F.avg("relevance_1_5"), 3).alias("Relevance_1_5"),
        F.round(F.avg(F.col("passed").cast("double")), 4).alias("PassRate"),
        F.round(F.avg("latency_ms"), 1).alias("Avg_ms"),
        F.round(F.expr("percentile_approx(latency_ms, 0.50)"), 1).alias("P50_ms"),
        F.round(F.expr("percentile_approx(latency_ms, 0.95)"), 1).alias("P95_ms"),
        F.round(F.count("*") / (F.sum("latency_ms") / 1000.0), 2).alias("QPS"),
    )
    .orderBy("system")
)
print("\n[Spark Job 2] Qwen3.5 Generation Comparison (RAG-Token vs. RAG-Sequence vs. LLM-Only Baseline):")
spark_gen_summary.show(truncate=False)

# Head-to-head summary between RAG-Token and RAG-Sequence
tok_wins = int((val_df_preview["rag_token_corr"] > val_df_preview["rag_sequence_corr"]).sum())
seq_wins = int((val_df_preview["rag_sequence_corr"] > val_df_preview["rag_token_corr"]).sum())
ties = int((val_df_preview["rag_token_corr"] == val_df_preview["rag_sequence_corr"]).sum())
exact_agree = int((val_df_preview["rag_token_answer"].str.lower() == val_df_preview["rag_sequence_answer"].str.lower()).sum())
print(
    f"[RAG-Token vs. RAG-Sequence Head-to-Head (N={len(val_df_preview)})] "
    f"Correctness Wins -> RAG-Token: {tok_wins}, RAG-Sequence: {seq_wins}, Ties: {ties} | "
    f"Exact Answer Agreement: {exact_agree}/{len(val_df_preview)}"
)

# 3. Statistical Hypothesis Testing (Paired t-test & Wilcoxon Signed-Rank Test)
def _run_paired_tests(df_a: pd.DataFrame, df_b: pd.DataFrame, metrics: list[str], label_a: str, label_b: str) -> dict:
    out = {}
    for metric in metrics:
        xa = df_a[metric].to_numpy(dtype=np.float64)
        xb = df_b[metric].to_numpy(dtype=np.float64)
        diff = xb - xa
        if np.allclose(diff, 0.0):
            t_stat, t_p, w_stat, w_p = 0.0, 1.0, 0.0, 1.0
        else:
            t_stat, t_p = stats.ttest_rel(xb, xa)
            try:
                w_stat, w_p = stats.wilcoxon(xb, xa, zero_method="wilcox")
            except ValueError:
                w_stat, w_p = 0.0, 1.0
        sig_t = "SIGNIFICANT (p < 0.05)" if t_p < 0.05 else "not significant"
        sig_w = "SIGNIFICANT (p < 0.05)" if w_p < 0.05 else "not significant"
        out[metric] = {
            f"mean_{label_a}": round(float(xa.mean()), 4),
            f"mean_{label_b}": round(float(xb.mean()), 4),
            "mean_delta": round(float(diff.mean()), 4),
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_p_value": round(float(t_p), 6),
            "wilcoxon_stat": round(float(w_stat), 4),
            "wilcoxon_p_value": round(float(w_p), 6),
        }
        print(
            f"  [{label_a} vs {label_b}] {metric:16s} | {xa.mean():.4f} -> {xb.mean():.4f} (Delta={diff.mean():+.4f}) | "
            f"t={t_stat:.3f} (p={t_p:.5f}, {sig_t}) | W={w_stat:.3f} (p={w_p:.5f}, {sig_w})"
        )
    return out

naive_rows = spark_ret_df.filter(F.col("system") == "Naive").orderBy("query_id").toPandas()
pre_rows = spark_ret_df.filter(F.col("system") == "Hybrid_PreRerank").orderBy("query_id").toPandas()
hybrid_rows = spark_ret_df.filter(F.col("system") == "Hybrid").orderBy("query_id").toPandas()

rag_tok_rows = spark_gen_df.filter(F.col("system") == "RAG-Token").orderBy("query_id").toPandas()
rag_seq_rows = spark_gen_df.filter(F.col("system") == "RAG-Sequence").orderBy("query_id").toPandas()
llm_only_rows = spark_gen_df.filter(F.col("system") == "LLM-Only").orderBy("query_id").toPandas()

print("\n[Spark Job 3] Hypothesis Testing (Retrieval & Generation Comparisons):")
hypothesis_results = {
    "naive_vs_hybrid": _run_paired_tests(
        naive_rows, hybrid_rows,
        ["precision_at_5", "precision_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10", "hit_at_10"],
        "Naive", "Hybrid",
    ),
    "prerank_vs_reranked_hybrid": _run_paired_tests(
        pre_rows, hybrid_rows,
        ["precision_at_5", "precision_at_10", "mrr_at_10"],
        "Hybrid_PreRerank", "Hybrid",
    ),
    "rag_token_vs_rag_sequence": _run_paired_tests(
        rag_tok_rows, rag_seq_rows,
        ["correctness_1_5", "groundedness_1_5", "relevance_1_5", "latency_ms"],
        "RAG_Token", "RAG_Sequence",
    ),
    "llm_only_vs_rag_token": _run_paired_tests(
        llm_only_rows, rag_tok_rows,
        ["correctness_1_5", "groundedness_1_5", "relevance_1_5"],
        "LLM_Only", "RAG_Token",
    ),
    "llm_only_vs_rag_sequence": _run_paired_tests(
        llm_only_rows, rag_seq_rows,
        ["correctness_1_5", "groundedness_1_5", "relevance_1_5"],
        "LLM_Only", "RAG_Sequence",
    ),
}

# 4. Failure-Case Analysis & Reference Paper Comparison Report
failure_df = val_df_preview[
    (val_df_preview["hybrid_r10"] == 0)
    | (~val_df_preview["rag_token_passed"])
    | (~val_df_preview["rag_sequence_passed"])
    | (val_df_preview["rag_token_corr"] <= 2)
    | (val_df_preview["rag_sequence_corr"] <= 2)
].copy()

print(f"\n[Failure-Case Analysis] Flagged {len(failure_df)}/{len(val_df_preview)} queries with retrieval miss or RAG-Token/RAG-Sequence failure:")
for _, frow in failure_df.head(8).iterrows():
    print(
        f"  - Q{frow['query_id']}: {frow['query'][:55]} | Hybrid R@10={frow['hybrid_r10']} | "
        f"Tok(C:{frow['rag_token_corr']},G:{frow['rag_token_ground']}) vs Seq(C:{frow['rag_sequence_corr']},G:{frow['rag_sequence_ground']})"
    )

# Save Phase 4 analytics reports to disk
gen_summary_pd = spark_gen_summary.toPandas()
ret_summary_pd.to_csv(PHASE4_DIR / "phase4_retrieval_summary.csv", index=False)
gen_summary_pd.to_csv(PHASE4_DIR / "phase4_generation_summary.csv", index=False)
val_df_preview.to_csv(PHASE4_DIR / "phase4_per_query_validation.csv", index=False)
failure_df.to_csv(PHASE4_DIR / "phase4_failure_cases.csv", index=False)
(PHASE4_DIR / "phase4_hypothesis_tests.json").write_text(json.dumps(hypothesis_results, indent=2), encoding="utf-8")

report_lines = [
    "# Phase 4 Evaluation & Reference Paper Comparison Report",
    f"- **Evaluated Queries (N):** {len(eval_queries)}",
    f"- **Vector Database Backend:** {VECTOR_BACKEND}",
    f"- **LLM Generator:** {globals().get('QWEN_MODEL_ID', 'Qwen3.5')} (RAG-Token vs. RAG-Sequence vs. LLM-Only)",
    "",
    "## 1. Retrieval Summary (Spark Job 1)",
    ret_summary_pd.to_string(index=False),
    "",
    "## 2. Generation Comparison: RAG-Token vs. RAG-Sequence vs. LLM-Only (Spark Job 2)",
    gen_summary_pd.to_string(index=False),
    "",
    f"- **Head-to-Head Correctness (N={len(val_df_preview)}):** RAG-Token wins={tok_wins}, RAG-Sequence wins={seq_wins}, Ties={ties}, Exact Agreement={exact_agree}/{len(val_df_preview)}",
    "",
    "## 3. Reference Paper Comparison (Lewis et al., 2020 - RAG)",
    "| Dimension | Reference Paper (Lewis et al., 2020) | Our System (Measured) | Notes / Differences |",
    "| :--- | :--- | :--- | :--- |",
    f"| Vector Index | FAISS HNSW / MIPS over Wikipedia | {VECTOR_BACKEND} | Dense + BM25S + HyDE + RRF + Cross-Encoder |",
    "| Generator | BART-Large (400M seq2seq) | Qwen3.5 Causal LM | Adapted RAG-Token & RAG-Sequence thorough decoding |",
    "| Retrieval (P@10 / R@10 / MRR) | *(enter paper baseline)* | See Spark Job 1 above | Cross-Encoder reranking + query rewriting |",
    "| RAG-Token vs. RAG-Sequence | Evaluated on TriviaQA / NQ | See Spark Job 2 & 3 above | Paired t-test & Wilcoxon significance included |",
    "",
    "## 4. Limitations & Failure Cases",
    f"- Total flagged failure cases: **{len(failure_df)}** (saved in `phase4_failure_cases.csv`).",
    "- Review whether failures arise from corpus chunk coverage gaps, HyDE topic drift, or RAG-Token vs. RAG-Sequence decoding differences.",
]
(PHASE4_DIR / "phase4_reference_comparison_report.md").write_text("\n".join(report_lines), encoding="utf-8")

print(f"\nPhase 4 reports saved to: {PHASE4_DIR.resolve()}")