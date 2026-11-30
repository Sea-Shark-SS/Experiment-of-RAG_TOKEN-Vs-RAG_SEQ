# ==============================================================================
# PHASE 3: HYBRID RETRIEVAL + PARAMETER OPTIMIZATION + QWEN3.5-9B (NO OPENAI/GEMINI)
# Implements BOTH: Approach 1 (RAG-Token) & Approach 2 (RAG-Sequence)
# Uses: triviaqa_vectors_bundle.zip + triviaqa_phase2_complete.zip + Qdrant Cloud
#
# LOCAL CPU VERSION: Windows / VS Code / PowerShell / HP EliteBook 845 G8
# (Ryzen 7 PRO, 16 GB RAM, integrated Radeon -> no CUDA, so everything runs on CPU)
# Lines changed vs. the Colab version are marked with "# [LOCAL]".
# The retrieval / RAG-Token / RAG-Sequence pipeline itself is untouched.
# ==============================================================================
# [LOCAL] The Colab line  !pip install ...  was removed. Install packages from PowerShell instead.

import os
import sys

# [LOCAL] Make console printing safe on Windows and silence a harmless HF symlink warning
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import gc
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

# [LOCAL] Always run relative to this script's folder (so ./triviaqa_phase3_qwen is created next to it)
try:
    os.chdir(Path(__file__).resolve().parent)
except NameError:
    pass

import bm25s
import numpy as np
import pandas as pd
import Stemmer
import torch
from qdrant_client import QdrantClient
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# ==============================================================================
# 1. CONFIGURATION & LOAD EXISTING PHASE 2 ZIP ARTIFACTS
# ==============================================================================
QDRANT_URL = "https://477529a4-e00e-4a51-a864-eef957c14505.australia-southeast1-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6YzZlYTc1ZDctM2QzYS00ZjQ2LWE4NDktNzJlYWU0OThjMGQ2In0.Mzy97m-JbGFTSs1CgZw0L4OuYSh8ll9SPN7aSiju0Zc"

# [LOCAL] Your exact zip locations
P2_ZIP_PATH = Path(r"C:\Users\FAHAB\Downloads\triviaqa_phase2_complete.zip")
VEC_ZIP_PATH = Path(r"C:\Users\FAHAB\Downloads\triviaqa_vectors_bundle.zip")

# [LOCAL] All Hugging Face models (Qwen, BGE embedder, reranker) are downloaded ONCE into this folder
MODEL_CACHE_DIR = Path(r"C:\Users\FAHAB\Downloads\hf_models")
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE = str(MODEL_CACHE_DIR)

# [LOCAL] Integrated Radeon is not usable by PyTorch on Windows -> force CPU
DEVICE = "cpu"
torch.set_num_threads(8)  # [LOCAL] Ryzen 7 PRO = 8 physical cores
# Official Qwen3.5 sizes: 0.8B, 2B, 4B, 9B
# [LOCAL] 2B (~8 GB in fp32) fits your 16 GB RAM. Change to "Qwen/Qwen3.5-0.8B" if it feels too slow / runs out of RAM.
QWEN_MODEL_ID = "Qwen/Qwen3.5-0.8B"

PHASE3_DIR = Path("./triviaqa_phase3_qwen")
P2_EXTRACT = PHASE3_DIR / "phase2_complete"
VEC_EXTRACT = PHASE3_DIR / "vectors_bundle"
P2_EXTRACT.mkdir(parents=True, exist_ok=True)
VEC_EXTRACT.mkdir(parents=True, exist_ok=True)


def locate_or_upload_zip(filename: str, extra_dirs: list[Path]) -> Path:
    for d in extra_dirs + [Path("."), Path.home() / "Downloads"]:
        candidate = d / filename
        if candidate.exists():
            print(f"Found {filename} -> {candidate}")
            return candidate
    try:
        from google.colab import files
        print(f"Please upload '{filename}' from your Downloads folder:")
        uploaded = files.upload()
        return Path(next(iter(uploaded.keys())))
    except ImportError:
        raise FileNotFoundError(f"Could not find {filename}. Place it in ./ or ~/Downloads/.")


# [LOCAL] Look in your explicit Downloads paths first (falls back to the original search logic)
p2_zip = locate_or_upload_zip("triviaqa_phase2_complete.zip", [P2_ZIP_PATH.parent, Path("./triviaqa_phase2_complete")])
vec_zip = locate_or_upload_zip("triviaqa_vectors_bundle.zip", [VEC_ZIP_PATH.parent, Path("./triviaqa_export")])

with zipfile.ZipFile(p2_zip, "r") as zf:
    zf.extractall(P2_EXTRACT)
with zipfile.ZipFile(vec_zip, "r") as zf:
    zf.extractall(VEC_EXTRACT)

manifest = json.loads((P2_EXTRACT / "version_manifest.json").read_text(encoding="utf-8"))  # [LOCAL] explicit utf-8 (Windows default is cp1252)
aliases = json.loads((P2_EXTRACT / "active_aliases.json").read_text(encoding="utf-8"))      # [LOCAL] explicit utf-8
chunks_df = pd.read_parquet(P2_EXTRACT / manifest["parquet_file"])
chunks_by_id = {row["chunk_id"]: row for row in chunks_df.to_dict(orient="records")}

EMBED_DIM = int(manifest["embedding_dim"])
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5" if EMBED_DIM == 1024 else "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "BAAI/bge-reranker-base" if DEVICE == "cuda" else "cross-encoder/ms-marco-MiniLM-L-6-v2"

print(f"\nLoaded {len(chunks_df)} chunks | Dim={EMBED_DIM} | Device={DEVICE}")
print(f"Retriever: {EMBED_MODEL_NAME} | Reranker: {RERANK_MODEL_NAME} | LLM: {QWEN_MODEL_ID}")
print(f"Model cache folder: {MODEL_CACHE_DIR}")


# ==============================================================================
# 2. CONNECT RETRIEVAL ENGINES (BM25 + QDRANT CLOUD + .NPY FALLBACK)
# ==============================================================================
sparse_dir = P2_EXTRACT / manifest["sparse_index"]
bm25_retriever = bm25s.BM25.load(str(sparse_dir), load_corpus=True, mmap=True)
stemmer = Stemmer.Stemmer("english")

qdrant_client = None
use_qdrant_cloud = False
try:
    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)
    q_count = qdrant_client.count(collection_name=aliases["active_dense"], exact=False).count
    print(f"Connected to Qdrant Cloud '{aliases['active_dense']}' ({q_count} vectors).")
    use_qdrant_cloud = True
except Exception as e:
    print(f"Qdrant Cloud unavailable ({e}); using local .npy MIPS fallback from zip.")

local_emb_matrix, local_meta_rows = None, None
if not use_qdrant_cloud:
    local_emb_matrix = np.load(VEC_EXTRACT / "triviaqa_embeddings_fp16.npy").astype(np.float32)
    local_meta_rows = [
        json.loads(line)
        for line in (VEC_EXTRACT / "triviaqa_metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ==============================================================================
# 3. LOAD BI-ENCODER, CROSS-ENCODER & QWEN3.5-9B (4-BIT LOCAL LLM)
# ==============================================================================
dtype = torch.float16 if DEVICE == "cuda" else torch.float32

embed_tok = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME, cache_dir=CACHE)  # [LOCAL] cache_dir
embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME, torch_dtype=dtype, cache_dir=CACHE).to(DEVICE).eval()  # [LOCAL] cache_dir

rerank_tok = AutoTokenizer.from_pretrained(RERANK_MODEL_NAME, cache_dir=CACHE)  # [LOCAL] cache_dir
rerank_model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL_NAME, torch_dtype=dtype, cache_dir=CACHE).to(DEVICE).eval()  # [LOCAL] cache_dir

print(f"\nLoading {QWEN_MODEL_ID} locally (no Gemini/OpenAI)...")
print(f"(First run downloads it into {MODEL_CACHE_DIR}; later runs reuse it.)")
qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, trust_remote_code=True, cache_dir=CACHE)  # [LOCAL] cache_dir
qwen_tok.padding_side = "left"  # Required for batched causal LM decoding
if qwen_tok.pad_token_id is None:
    qwen_tok.pad_token_id = qwen_tok.eos_token_id

if DEVICE == "cuda":
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    qwen_model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        cache_dir=CACHE,  # [LOCAL]
    ).eval()
else:
    qwen_model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        cache_dir=CACHE,  # [LOCAL]
    ).to(DEVICE).eval()


@torch.inference_mode()
def encode_texts(texts: list[str], is_query: bool = True) -> np.ndarray:
    if is_query:
        texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
    inp = embed_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
    emb = embed_model(**inp).last_hidden_state[:, 0]
    emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
    return emb.cpu().float().numpy()


def format_qwen_prompt(user_prompt: str, system_msg: str = "You are a concise factual QA assistant.") -> str:
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return qwen_tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Disable <think>...</think> reasoning for direct answers
        )
    except TypeError:
        return qwen_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def forward_keep_last(model, keep: int, **kw):
    """[LOCAL] Same forward pass, but only materialises the last `keep` positions' logits
    (saves ~1.5 GB RAM on CPU). Falls back to a normal forward if unsupported."""
    try:
        return model(logits_to_keep=keep, **kw)
    except TypeError:
        return model(**kw)


@torch.inference_mode()
def qwen_generate_text(user_prompt: str, max_new_tokens: int = 64) -> str:
    prompt_str = format_qwen_prompt(user_prompt)
    inp = qwen_tok([prompt_str], return_tensors="pt", truncation=True, max_length=1024).to(qwen_model.device)
    out = qwen_model.generate(
        **inp,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=qwen_tok.pad_token_id,
    )
    gen_ids = out[0, inp["input_ids"].shape[1] :]
    return qwen_tok.decode(gen_ids, skip_special_tokens=True).strip()


# ==============================================================================
# 4. PHASE 3 HYBRID RETRIEVER (REWRITE/HYDE -> PARALLEL -> RRF -> RERANK)
# ==============================================================================
class Phase3HybridRetriever:
    def __init__(self):
        self.params = {
            "k_rrf": 60,
            "w_sparse": 1.0,
            "w_dense": 1.0,
            "w_hyde": 0.7,
            "top_k_each": 15,
            "rerank_pool": 20,
            "final_k": 5,
            "prior_temp": 1.0,
        }

    # --- Step 3.1: Query Rewriting & HyDE using Qwen3.5 ---
    def rewrite_and_hyde(self, query: str) -> tuple[str, str]:
        rewritten = qwen_generate_text(
            f"Rewrite this question into a short keyword-rich Wikipedia search query (output ONLY the query): {query}",
            max_new_tokens=32,
        ) or query
        hyde_doc = qwen_generate_text(
            f"Write a short 2-sentence factual Wikipedia paragraph that answers: {query}",
            max_new_tokens=80,
        ) or query
        return rewritten, hyde_doc

    def _sparse_search(self, query_text: str, top_k: int) -> list[dict]:
        q_tok = bm25s.tokenize([query_text], stopwords="en", stemmer=stemmer)
        docs, scores = bm25_retriever.retrieve(q_tok, k=min(top_k, len(bm25_retriever.corpus)))
        return [{"chunk_id": docs[0, i]["chunk_id"], "score": float(scores[0, i])} for i in range(docs.shape[1])]

    def _dense_search(self, vec: list[float], top_k: int) -> list[dict]:
        if use_qdrant_cloud:
            res = qdrant_client.query_points(
                collection_name=aliases["active_dense"],
                query=vec,
                limit=top_k,
                with_payload=["chunk_id"],
            ).points
            return [{"chunk_id": pt.payload["chunk_id"], "score": float(pt.score)} for pt in res]
        q_arr = np.array(vec, dtype=np.float32)
        sims = local_emb_matrix @ q_arr
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [{"chunk_id": local_meta_rows[i]["chunk_id"], "score": float(sims[i])} for i in top_idx]

    # --- Steps 3.2 & 3.3: Parallel Sparse + Dense Retrieval + RRF ---
    def parallel_retrieve_and_rrf(
        self, query: str, rewritten: str, q_vec: list[float], hyde_vec: list[float], params: dict | None = None
    ) -> list[dict]:
        p = params or self.params
        k_each, k_rrf = p["top_k_each"], p["k_rrf"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_sp1 = pool.submit(self._sparse_search, query, k_each)
            f_sp2 = pool.submit(self._sparse_search, rewritten, k_each)
            f_dn1 = pool.submit(self._dense_search, q_vec, k_each)
            f_dn2 = pool.submit(self._dense_search, hyde_vec, k_each)
            sp_orig, sp_rew, dn_orig, dn_hyde = f_sp1.result(), f_sp2.result(), f_dn1.result(), f_dn2.result()

        fused = {}
        for label, hits, weight in [
            ("BM25_orig", sp_orig, p["w_sparse"]),
            ("BM25_rewrite", sp_rew, p["w_sparse"] * 0.6),
            ("Dense_query", dn_orig, p["w_dense"]),
            ("Dense_HyDE", dn_hyde, p["w_hyde"]),
        ]:
            if weight <= 0:
                continue
            for rank, h in enumerate(hits, start=1):
                cid = h["chunk_id"]
                if cid not in chunks_by_id:
                    continue
                entry = fused.setdefault(cid, {**chunks_by_id[cid], "rrf_score": 0.0, "sources": []})
                entry["rrf_score"] += weight / (k_rrf + rank)
                entry["sources"].append(f"{label}#{rank}")

        return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[: p["rerank_pool"]]

    # --- Step 3.4: Cross-Encoder Reranking + Prior p_eta(z|x) ---
    @torch.inference_mode()
    def cross_encoder_rerank(self, query: str, candidates: list[dict], top_k: int, temp: float = 1.0) -> list[dict]:
        if not candidates:
            return []
        pairs = [[query, f"{c['title']} | {c['text']}"] for c in candidates]
        inp = rerank_tok(pairs, padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEVICE)
        logits = rerank_model(**inp).logits.view(-1).float().cpu().numpy()

        for c, logit in zip(candidates, logits):
            c["rerank_score"] = float(logit)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
        scores = np.array([c["rerank_score"] / max(temp, 1e-4) for c in reranked], dtype=np.float64)
        exp_s = np.exp(scores - np.max(scores))
        priors = exp_s / exp_s.sum()
        for c, prior in zip(reranked, priors):
            c["p_eta"] = float(prior)
        return reranked

    def retrieve(self, query: str, use_hyde: bool = True, top_k: int | None = None) -> dict:
        t0 = time.perf_counter()
        rewritten, hyde_doc = self.rewrite_and_hyde(query) if use_hyde else (query, query)
        q_vec = encode_texts([query], is_query=True)[0].tolist()
        hyde_vec = encode_texts([hyde_doc], is_query=False)[0].tolist() if use_hyde else q_vec
        rrf_cands = self.parallel_retrieve_and_rrf(query, rewritten, q_vec, hyde_vec)
        reranked = self.cross_encoder_rerank(
            query, rrf_cands, top_k=top_k or self.params["final_k"], temp=self.params["prior_temp"]
        )
        return {
            "query": query,
            "rewritten_query": rewritten,
            "hyde_passage": hyde_doc,
            "docs": reranked,
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }


# ==============================================================================
# 5. STEP 3.5: RETRIEVAL PARAMETER OPTIMIZATION
# ==============================================================================
def optimize_retrieval_parameters(retriever: Phase3HybridRetriever, num_eval: int = 6) -> dict:
    print("\n--- Step 3.5: Optimizing Retrieval Parameters (Grid Search) ---")
    long_chunks = chunks_df[chunks_df["text"].str.split().str.len() >= 50]
    sampled = long_chunks.sample(n=min(num_eval, len(long_chunks)), random_state=42).to_dict(orient="records")

    eval_items = []
    for row in sampled:
        q_text = qwen_generate_text(
            f"Write ONE specific factual question answered by this text (output ONLY the question):\n{row['title']} | {row['text']}",
            max_new_tokens=32,
        )
        if q_text:
            rew, hyde = retriever.rewrite_and_hyde(q_text)
            eval_items.append(
                {
                    "query": q_text,
                    "rew": rew,
                    "q_vec": encode_texts([q_text], is_query=True)[0].tolist(),
                    "h_vec": encode_texts([hyde], is_query=False)[0].tolist(),
                    "gt_doc": row["doc_id"],
                }
            )

    grid = list(product([20, 60], [0.6, 1.0, 1.4], [1.0, 1.4], [0.0, 0.7]))
    best_score, best_cfg, best_metrics = -1.0, None, None

    for k_rrf, w_sp, w_dn, w_hy in grid:
        trial_p = {**retriever.params, "k_rrf": k_rrf, "w_sparse": w_sp, "w_dense": w_dn, "w_hyde": w_hy}
        mrr_sum, recall_sum = 0.0, 0.0
        for item in eval_items:
            hits = retriever.parallel_retrieve_and_rrf(
                item["query"], item["rew"], item["q_vec"], item["h_vec"], params=trial_p
            )[:5]
            doc_ids = [h["doc_id"] for h in hits]
            if item["gt_doc"] in doc_ids:
                recall_sum += 1.0
                mrr_sum += 1.0 / (doc_ids.index(item["gt_doc"]) + 1)

        mrr5, rec5 = mrr_sum / len(eval_items), recall_sum / len(eval_items)
        comp = 0.7 * mrr5 + 0.3 * rec5
        if comp > best_score:
            best_score, best_cfg = comp, {"k_rrf": k_rrf, "w_sparse": w_sp, "w_dense": w_dn, "w_hyde": w_hy}
            best_metrics = {"MRR@5": mrr5, "Recall@5": rec5}

    retriever.params.update(best_cfg)
    print(f"Evaluated {len(grid)} configs on {len(eval_items)} Qwen-generated corpus QA probes.")
    print(f"Best Config: {best_cfg} -> MRR@5={best_metrics['MRR@5']:.3f}, Recall@5={best_metrics['Recall@5']:.3f}")
    return best_cfg


# ==============================================================================
# 6. APPROACH 1: RAG-TOKEN WITH QWEN3.5 (Lewis et al., 2020 - Eq. 3)
# ==============================================================================
class QwenRAGTokenGenerator:
    """
    Causal-LM RAG-Token:
      p_RAG-Token(y|x) = prod_t sum_{z in top-K} p_eta(z|x) * p_theta(y_t | x, z, y_{<t})
    Marginalizes Qwen's next-token distribution across all K retrieved documents at EVERY token step.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    @torch.inference_mode()
    def generate(self, query: str, retrieved_docs: list[dict], max_new_tokens: int = 40) -> dict:
        K = len(retrieved_docs)
        dev = self.model.device
        prompts = [
            format_qwen_prompt(
                f"Context ({d['title']}): {d['text']}\n\nQuestion: {query}\nAnswer concisely in 1-2 sentences:"
            )
            for d in retrieved_docs
        ]
        self.tok.padding_side = "left"
        enc = self.tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        cur_ids = enc["input_ids"]
        cur_mask = enc["attention_mask"]

        p_eta = torch.tensor([d["p_eta"] for d in retrieved_docs], device=dev, dtype=torch.float32)
        generated_ids = []
        token_attributions = []
        past_kv = None
        use_kv_cache = True

        for step in range(max_new_tokens):
            if use_kv_cache and past_kv is not None:
                try:
                    out = self.model(
                        input_ids=cur_ids[:, -1:],
                        attention_mask=cur_mask,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values
                except Exception:
                    use_kv_cache = False
                    past_kv = None
                    out = forward_keep_last(self.model, 1, input_ids=cur_ids, attention_mask=cur_mask, use_cache=False)  # [LOCAL]
            else:
                out = forward_keep_last(self.model, 1, input_ids=cur_ids, attention_mask=cur_mask, use_cache=use_kv_cache)  # [LOCAL]
                if use_kv_cache:
                    past_kv = out.past_key_values

            step_logits = out.logits[:, -1, :].float()           # (K, V)
            step_probs = torch.softmax(step_logits, dim=-1)      # p_theta(y_t | x, z_i, y_{<t})
            weighted_probs = p_eta.unsqueeze(1) * step_probs     # (K, V)
            marginal_probs = weighted_probs.sum(dim=0)           # (V,)

            marginal_probs[self.tok.pad_token_id] = 0.0
            if step == 0 and self.tok.eos_token_id is not None:
                marginal_probs[self.tok.eos_token_id] = 0.0

            next_id = int(torch.argmax(marginal_probs).item())
            if next_id == self.tok.eos_token_id:
                break

            top_doc_idx = int(torch.argmax(weighted_probs[:, next_id]).item())
            token_attributions.append((self.tok.decode([next_id]), retrieved_docs[top_doc_idx]["title"]))

            generated_ids.append(next_id)
            next_col = torch.full((K, 1), next_id, dtype=torch.long, device=dev)
            cur_ids = torch.cat([cur_ids, next_col], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((K, 1), dtype=cur_mask.dtype, device=dev)], dim=1)

        answer = self.tok.decode(generated_ids, skip_special_tokens=True).strip()
        return {"answer": answer, "token_attributions": token_attributions}


# ==============================================================================
# 7. APPROACH 2: RAG-SEQUENCE WITH QWEN3.5 (Lewis et al., 2020 - Eq. 2 & Sec 2.5)
# ==============================================================================
class QwenRAGSequenceGenerator:
    """
    Causal-LM RAG-Sequence (Thorough Decoding):
      1) Generate candidate sequences Y = union_i Generate(x, z_i)
      2) Teacher-force every candidate y in Y across all K documents z_1..z_K
      3) Marginalize in log-space: logsumexp_i(log p_eta(z_i|x) + log p_theta(y | x, z_i))
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer

    @torch.inference_mode()
    def generate(self, query: str, retrieved_docs: list[dict], max_new_tokens: int = 40) -> dict:
        K = len(retrieved_docs)
        dev = self.model.device
        prompts = [
            format_qwen_prompt(
                f"Context ({d['title']}): {d['text']}\n\nQuestion: {query}\nAnswer concisely in 1-2 sentences:"
            )
            for d in retrieved_docs
        ]
        self.tok.padding_side = "left"
        enc = self.tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        P = enc["input_ids"].shape[1]

        # Step 1: Collect unique candidate sequences per document (greedy + diverse sampling)
        candidates, seen = [], set()
        for do_sample, temp in [(False, 1.0), (True, 0.7)]:
            gen_kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tok.pad_token_id, "do_sample": do_sample}
            if do_sample:
                gen_kwargs.update({"temperature": temp, "top_p": 0.9})
            gen_out = self.model.generate(**enc, **gen_kwargs)
            for row in gen_out:
                txt = self.tok.decode(row[P:], skip_special_tokens=True).strip()
                if txt and txt not in seen:
                    seen.add(txt)
                    candidates.append(txt)

        if not candidates:
            return {"answer": "", "candidates": []}

        # Step 2: Thorough Decoding - score every candidate y against ALL K documents
        log_p_eta = torch.log(torch.tensor([d["p_eta"] for d in retrieved_docs], device=dev, dtype=torch.float32) + 1e-12)
        scored = []

        for cand in candidates:
            cand_ids = self.tok(
                cand + (self.tok.eos_token or ""), add_special_tokens=False, return_tensors="pt", truncation=True, max_length=max_new_tokens + 4
            ).input_ids.to(dev)
            L = cand_ids.shape[1]
            cand_k = cand_ids.repeat(K, 1)  # (K, L)

            full_ids = torch.cat([enc["input_ids"], cand_k], dim=1)
            full_mask = torch.cat([enc["attention_mask"], torch.ones((K, L), dtype=enc["attention_mask"].dtype, device=dev)], dim=1)

            out = forward_keep_last(self.model, L + 1, input_ids=full_ids, attention_mask=full_mask, use_cache=False)  # [LOCAL]
            # Logits at positions P-1 .. P+L-2 predict candidate tokens 0 .. L-1
            if out.logits.shape[1] == L + 1:  # [LOCAL] only the last L+1 positions were kept -> same slice
                pred_logits = out.logits[:, :L, :].float()
            else:
                pred_logits = out.logits[:, P - 1 : P + L - 1, :].float()
            log_probs = torch.log_softmax(pred_logits, dim=-1)
            tok_lp = torch.gather(log_probs, dim=-1, index=cand_k.unsqueeze(-1)).squeeze(-1)  # (K, L)
            seq_lp_per_doc = tok_lp.sum(dim=-1)  # (K,)

            marginal_lp = float(torch.logsumexp(log_p_eta + seq_lp_per_doc, dim=0).item())
            scored.append({"text": cand, "log_prob": marginal_lp})

        scored.sort(key=lambda x: x["log_prob"], reverse=True)
        return {"answer": scored[0]["text"], "candidates": scored}


# ==============================================================================
# 8. RUN COMPLETE PHASE 3 WITH QWEN3.5 (OPTIMIZE + APPROACH 1 + APPROACH 2)
# ==============================================================================
retriever = Phase3HybridRetriever()
optimize_retrieval_parameters(retriever, num_eval=6)

rag_token = QwenRAGTokenGenerator(qwen_model, qwen_tok)
rag_sequence = QwenRAGSequenceGenerator(qwen_model, qwen_tok)

sample_titles = chunks_df["title"].drop_duplicates().head(2).tolist()
test_queries = [
    "Which country won the first FIFA World Cup?",
    f"What is {sample_titles[0]}?" if sample_titles else "What is TriviaQA?",
]

for q in test_queries:
    print("\n" + "=" * 80)
    print(f"QUERY: {q}")
    ret = retriever.retrieve(q, use_hyde=True, top_k=5)
    print(f"Rewritten Query : {ret['rewritten_query']}")
    print(f"HyDE Passage    : {ret['hyde_passage'][:120]}...")
    print(f"Retrieval Time  : {ret['latency_ms']:.1f} ms")
    print("Top-5 Reranked Passages & Priors p_eta(z|x):")
    for i, d in enumerate(ret["docs"], 1):
        print(f"  [{i}] p_eta={d['p_eta']:.3f} | rerank={d['rerank_score']:+.2f} | {d['title']} ({', '.join(d['sources'][:2])})")

    # Approach 1: RAG-Token
    t_tok = rag_token.generate(q, ret["docs"])
    print(f"\n[Approach 1: Qwen3.5 RAG-Token]    -> {t_tok['answer']}")
    print("  Token attributions (first 8 tokens):", [(tok, doc[:22]) for tok, doc in t_tok["token_attributions"][:8]])

    # Approach 2: RAG-Sequence
    t_seq = rag_sequence.generate(q, ret["docs"])
    print(f"\n[Approach 2: Qwen3.5 RAG-Sequence] -> {t_seq['answer']}")
    print("  Top marginalized sequences:", [(c["text"][:60], round(c["log_prob"], 2)) for c in t_seq["candidates"][:3]])

gc.collect()
if DEVICE == "cuda":
    torch.cuda.empty_cache()
