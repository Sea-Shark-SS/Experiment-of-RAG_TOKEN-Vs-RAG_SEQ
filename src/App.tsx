import React, { useEffect, useRef, useState } from "react";
import { Send, PanelRightOpen, Cpu, ShieldCheck, KeyRound } from "lucide-react";
import { MarkdownAnswer } from "./components/MarkdownAnswer";
import { RetrievalInspector } from "./components/RetrievalInspector";
import type { ChatMessage, RagApproach, RetrievalStrategy, RetrievalTelemetry } from "./types";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

const STRATEGIES: { value: RetrievalStrategy; label: string }[] = [
  { value: "dense", label: "Dense (Qdrant)" },
  { value: "bm25", label: "BM25 (Sparse)" },
  { value: "hybrid", label: "Hybrid (RRF)" },
  { value: "rerank", label: "Hybrid + Rerank" },
];

const APPROACHES: { value: RagApproach; label: string }[] = [
  { value: "rag_token", label: "RAG-Token" },
  { value: "rag_sequence", label: "RAG-Sequence" },
  { value: "qwen_flash", label: "Qwen 3.5 Flash" },
];

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("rerank");
  const [approach, setApproach] = useState<RagApproach>("rag_token");
  const [useHyde, setUseHyde] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [activeTelemetry, setActiveTelemetry] = useState<RetrievalTelemetry | null>(null);
  const [highlightedSource, setHighlightedSource] = useState<number | null>(null);
  const [healthText, setHealthText] = useState("Connecting to backend...");
  const [isConnected, setIsConnected] = useState(false);
  const [busy, setBusy] = useState(false);

  // Qdrant runtime connection modal (used if HF Space Secrets are not configured)
  const [connectOpen, setConnectOpen] = useState(false);
  const [qUrl, setQUrl] = useState("https://477529a4-e00e-4a51-a864-eef957c14505.australia-southeast1-0.gcp.cloud.qdrant.io");
  const [qKey, setQKey] = useState("");
  const [qColl, setQColl] = useState("active_dense");
  const [connectMsg, setConnectMsg] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  async function refreshHealth() {
    try {
      const r = await fetch(`${API_BASE}/api/health`);
      const d = await r.json();
      if (d.connected) {
        setIsConnected(true);
        setHealthText(`Connected: ${d.collection} (${d.chunks_loaded} chunks) • ${d.sparse_backend}`);
      } else if (d.status === "warming_up") {
        setHealthText("Backend warming up models... retrying");
        setTimeout(refreshHealth, 3000);
      } else {
        setIsConnected(false);
        setHealthText("Qdrant not configured — click 'Connect Qdrant'");
      }
    } catch {
      setHealthText("Waiting for FastAPI backend...");
      setTimeout(refreshHealth, 3000);
    }
  }

  useEffect(() => {
    refreshHealth();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleConnectQdrant(e: React.FormEvent) {
    e.preventDefault();
    setConnectMsg("Scrolling Qdrant Cloud & building live BM25 index...");
    try {
      const r = await fetch(`${API_BASE}/api/connect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ qdrant_url: qUrl, qdrant_api_key: qKey, collection_name: qColl }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Connection failed");
      setIsConnected(true);
      setConnectMsg(`Connected to '${d.collection}' (${d.chunks_loaded} chunks, ${d.embed_model}).`);
      setConnectOpen(false);
      refreshHealth();
    } catch (err) {
      setConnectMsg(`Error: ${String(err)}`);
    }
  }

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    const q = input.trim();
    if (!q || busy) return;

    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", content: q };
    const assistantId = crypto.randomUUID();
    setMessages((prev) => [...prev, userMsg, { id: assistantId, role: "assistant", content: "", streaming: true }]);
    setInput("");
    setBusy(true);
    setHighlightedSource(null);

    try {
      const resp = await fetch(`${API_BASE}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, strategy, approach, use_hyde: useHyde, top_k: 5 }),
      });

      if (!resp.ok || !resp.body) {
        const errBody = await resp.text();
        throw new Error(errBody || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          const eventLine = lines.find((l) => l.startsWith("event:"));
          const dataLine = lines.find((l) => l.startsWith("data:"));
          if (!eventLine || !dataLine) continue;

          const eventName = eventLine.replace("event:", "").trim();
          const payload = JSON.parse(dataLine.replace("data:", "").trim());

          if (eventName === "retrieval") {
            setActiveTelemetry(payload);
            setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, telemetry: payload } : m)));
          } else if (eventName === "token") {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + payload.text } : m))
            );
          } else if (eventName === "done") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, streaming: false, totalMs: payload.total_ms, modelUsed: payload.model }
                  : m
              )
            );
          }
        }
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId ? { ...m, streaming: false, content: `Error: ${String(err)}` } : m
        )
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-950 text-slate-100">
      <div className="flex flex-1 flex-col overflow-hidden">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/70 px-4 py-3">
          <div>
            <h1 className="flex items-center gap-2 text-base font-bold text-white">
              <Cpu className="h-4 w-4 text-indigo-400" />
              RAG-Sequence & RAG-Token Studio
            </h1>
            <p className="text-xs text-slate-400">{healthText}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
              {STRATEGIES.map((s) => (
                <button
                  key={s.value}
                  onClick={() => setStrategy(s.value)}
                  className={`rounded-md px-2.5 py-1 font-medium transition ${
                    strategy === s.value ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {s.label}
                </button>
              ))}
            </div>

            <select
              value={approach}
              onChange={(e) => setApproach(e.target.value as RagApproach)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200"
            >
              {APPROACHES.map((a) => (
                <option key={a.value} value={a.value}>
                  {a.label}
                </option>
              ))}
            </select>

            <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300">
              <input type="checkbox" checked={useHyde} onChange={(e) => setUseHyde(e.target.checked)} className="accent-indigo-500" />
              HyDE
            </label>

            <button
              onClick={() => setConnectOpen((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                isConnected
                  ? "border-emerald-700/60 bg-emerald-950/40 text-emerald-300"
                  : "border-amber-600 bg-amber-950/50 text-amber-200"
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" />
              {isConnected ? "Qdrant Connected" : "Connect Qdrant"}
            </button>

            <button
              onClick={() => setInspectorOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <PanelRightOpen className="h-3.5 w-3.5 text-indigo-400" />
              Inspector {activeTelemetry ? `(${activeTelemetry.chunks.length})` : ""}
            </button>
          </div>
        </header>

        {connectOpen && (
          <form onSubmit={handleConnectQdrant} className="border-b border-slate-800 bg-slate-900 px-4 py-3 text-xs">
            <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-2">
              <input
                value={qUrl}
                onChange={(e) => setQUrl(e.target.value)}
                placeholder="Qdrant URL"
                className="min-w-[260px] flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                required
              />
              <input
                type="password"
                value={qKey}
                onChange={(e) => setQKey(e.target.value)}
                placeholder="Paste Qdrant API Key"
                className="min-w-[220px] flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                required
              />
              <input
                value={qColl}
                onChange={(e) => setQColl(e.target.value)}
                placeholder="Collection / Alias"
                className="w-36 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
              <button type="submit" className="rounded bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500">
                Connect & Index
              </button>
            </div>
            {connectMsg && <p className="mx-auto mt-1.5 max-w-5xl text-slate-300">{connectMsg}</p>}
          </form>
        )}

        <main className="flex-1 space-y-4 overflow-y-auto p-4 md:p-6">
          {messages.length === 0 && (
            <div className="mx-auto mt-16 max-w-xl rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center">
              <ShieldCheck className="mx-auto mb-2 h-8 w-8 text-emerald-400" />
              <h2 className="text-sm font-semibold text-white">Qdrant Cloud Live Hybrid RAG (No Zip Files Needed)</h2>
              <p className="mt-1 text-xs text-slate-400">
                Passages and BM25 sparse indices are built live from your Qdrant Cloud cluster. Toggle{" "}
                <strong className="text-slate-200">RAG-Token</strong>, <strong className="text-slate-200">RAG-Sequence</strong>,
                or <strong className="text-slate-200">Qwen 3.5 Flash</strong> and inspect every retrieval score.
              </p>
            </div>
          )}

          {messages.map((m) => (
            <div key={m.id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-3xl rounded-xl px-4 py-3 text-sm ${
                  m.role === "user" ? "bg-indigo-600 text-white" : "border border-slate-800 bg-slate-900 text-slate-100"
                }`}
              >
                {m.role === "user" ? (
                  <p>{m.content}</p>
                ) : (
                  <>
                    <MarkdownAnswer
                      content={m.content || (m.streaming ? "Retrieving & marginalizing..." : "")}
                      onCitationClick={(num) => {
                        if (m.telemetry) setActiveTelemetry(m.telemetry);
                        setHighlightedSource(num);
                        setInspectorOpen(true);
                      }}
                    />
                    {!m.streaming && m.modelUsed && (
                      <div className="mt-2 flex flex-wrap items-center gap-3 border-t border-slate-800 pt-2 text-[11px] text-slate-400">
                        <span>Model: {m.modelUsed}</span>
                        <span>Total: {m.totalMs} ms</span>
                        {m.telemetry && (
                          <button
                            onClick={() => {
                              setActiveTelemetry(m.telemetry!);
                              setInspectorOpen(true);
                            }}
                            className="text-indigo-400 hover:underline"
                          >
                            Inspect {m.telemetry.chunks.length} sources
                          </button>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          ))}
          <div ref={endRef} />
        </main>

        <form onSubmit={handleSend} className="border-t border-slate-800 bg-slate-900/70 p-4">
          <div className="mx-auto flex max-w-4xl gap-2">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={isConnected ? "Ask a question over your Qdrant Cloud corpus..." : "Connect Qdrant first, then ask..."}
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !input.trim() || !isConnected}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
              Send
            </button>
          </div>
        </form>
      </div>

      <RetrievalInspector
        open={inspectorOpen}
        telemetry={activeTelemetry}
        highlightedSource={highlightedSource}
        onClose={() => setInspectorOpen(false)}
      />
    </div>
  );
}