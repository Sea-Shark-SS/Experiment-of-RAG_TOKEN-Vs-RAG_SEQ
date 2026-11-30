export type RetrievalStrategy = "dense" | "bm25" | "hybrid" | "rerank";
export type RagApproach = "rag_token" | "rag_sequence" | "qwen_flash";

export interface RetrievedChunk {
  source_label: string;
  chunk_id: string;
  doc_id: string;
  title: string;
  text: string;
  bm25_score: number | null;
  bm25_rank: number | null;
  dense_score: number | null;
  dense_rank: number | null;
  hyde_rank: number | null;
  rrf_score: number;
  rrf_rank: number | null;
  cross_encoder_score: number | null;
  p_eta: number | null;
}

export interface RetrievalTelemetry {
  query: string;
  rewritten_query: string;
  hyde_passage: string | null;
  strategy: RetrievalStrategy;
  approach: RagApproach;
  retrieval_ms: number;
  total_candidates: number;
  chunks: RetrievedChunk[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  telemetry?: RetrievalTelemetry;
  totalMs?: number;
  modelUsed?: string;
}