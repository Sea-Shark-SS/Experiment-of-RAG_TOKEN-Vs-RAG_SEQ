---
title: RAG Seq & Token Studio
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# RAG Experiment: RAG-Sequence vs. RAG-Token Approach

Public full-stack Hybrid RAG web application based on **Lewis et al. (2020), *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"***—connecting directly to **Qdrant Cloud** without uploading local vector `.zip` files.

## Architecture
- **Frontend (`src/`):** React + Tailwind CSS chat interface, Strategy Toggle (`Dense` | `BM25` | `Hybrid RRF` | `Hybrid + Rerank`), Approach Toggle (`RAG-Token` | `RAG-Sequence` | `Qwen 3.5 Flash`), Retrieval Inspector Drawer, and Qdrant connection modal.
- **Gateway (`server.ts`):** Express server serving `dist/` on port `7860` and proxying `/api/*` SSE streams to FastAPI.
- **Backend (`backend/`):** FastAPI engine that scrolls Qdrant payloads on startup, builds an in-memory `bm25s` sparse index, runs HyDE + Parallel Search + RRF + Cross-Encoder Reranking, and streams grounded `[Source N]` responses.
- **Experiments (`experiments/`):** Offline Phase 3 (`phase3_local_cpu.py`) and Phase 4 PySpark evaluation (`phase4_local.py`).

## Public Deployment Setup (Option 2: GitHub -> HF Space)
1. Create a free **Docker Space** at `https://huggingface.co/new-space` (Hardware: **CPU basic - 16 GB RAM Free**).
2. In your **Hugging Face Space -> Settings -> Variables and secrets**, add:
   - Secret `QDRANT_URL`: `https://477529a4-e00e-4a51-a864-eef957c14505.australia-southeast1-0.gcp.cloud.qdrant.io`
   - Secret `QDRANT_API_KEY`: *(your Qdrant Cloud API key)*
   - *(Optional)* Secret `DASHSCOPE_API_KEY`: *(for hosted `qwen3.5-flash`)*
3. In your **GitHub Repo -> Settings -> Secrets and variables -> Actions -> Secrets**, add:
   - `HF_TOKEN`: Your Hugging Face access token (`write` role)
   - `HF_SPACE_ID`: `<your-hf-username>/<your-space-name>`
4. Push to `main`. GitHub Actions builds and deploys your public web page automatically.