import React from "react";
import { X, Sparkles, Database, Layers } from "lucide-react";
import type { RetrievalTelemetry } from "../types";

interface Props {
  open: boolean;
  telemetry: RetrievalTelemetry | null;
  highlightedSource: number | null;
  onClose: () => void;
}

export const RetrievalInspector: React.FC<Props> = ({
  open,
  telemetry,
  highlightedSource,
  onClose,
}) => {
  if (!open) return null;

  return (
    <aside className="flex h-full w-full flex-col border-l border-slate-800 bg-slate-900/95 md:w-[440px]">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-indigo-400" />
          <h2 className="text-sm font-semibold text-slate-100">Retrieval Inspector</h2>
        </div>
        <button onClick={onClose} className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100">
          <X className="h-4 w-4" />
        </button>
      </div>

      {!telemetry ? (
        <div className="flex flex-1 items-center justify-center p-6 text-center text-sm text-slate-400">
          Ask a question to inspect BM25 scores, Qdrant Cosine/Dot similarity, RRF ranks, and Cross-Encoder priors.
        </div>
      ) : (
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs">
            <div className="flex items-center justify-between text-slate-400">
              <span className="flex items-center gap-1.5 font-medium text-indigo-300">
                <Sparkles className="h-3.5 w-3.5" /> Query Expansion & HyDE
              </span>
              <span>{telemetry.retrieval_ms} ms ({telemetry.total_candidates} pooled)</span>
            </div>
            <div>
              <span className="text-slate-500">Rewritten: </span>
              <span className="text-slate-200">{telemetry.rewritten_query}</span>
            </div>
            {telemetry.hyde_passage && (
              <div>
                <span className="text-slate-500">HyDE Hypothetical Doc: </span>
                <p className="mt-1 italic text-slate-300">{telemetry.hyde_passage}</p>
              </div>
            )}
          </div>

          <div className="space-y-3">
            {telemetry.chunks.map((chunk, idx) => {
              const sourceNum = idx + 1;
              const isHighlighted = highlightedSource === sourceNum;
              return (
                <div
                  key={chunk.chunk_id}
                  className={`rounded-lg border p-3 transition ${
                    isHighlighted
                      ? "border-indigo-400 bg-indigo-950/40 ring-1 ring-indigo-400/50"
                      : "border-slate-800 bg-slate-950/50"
                  }`}
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-300">
                      <Database className="h-3.5 w-3.5" />
                      [{chunk.source_label}] {chunk.title}
                    </span>
                    {chunk.p_eta !== null && (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[11px] font-mono text-emerald-300">
                        p_η = {chunk.p_eta.toFixed(3)}
                      </span>
                    )}
                  </div>

                  <div className="mb-2 flex flex-wrap gap-1.5 text-[11px] font-mono">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-amber-300">
                      BM25: {chunk.bm25_score !== null ? `${chunk.bm25_score.toFixed(2)} (#${chunk.bm25_rank})` : "—"}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-sky-300">
                      Cosine/Dot: {chunk.dense_score !== null ? `${chunk.dense_score.toFixed(3)} (#${chunk.dense_rank})` : "—"}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-purple-300">
                      RRF: #{chunk.rrf_rank ?? "—"} ({chunk.rrf_score.toFixed(4)})
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-rose-300">
                      Cross-Enc: {chunk.cross_encoder_score !== null ? chunk.cross_encoder_score.toFixed(2) : "—"}
                    </span>
                  </div>

                  <p className="text-xs leading-relaxed text-slate-300">{chunk.text}</p>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
};