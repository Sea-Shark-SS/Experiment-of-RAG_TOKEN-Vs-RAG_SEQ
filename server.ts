import "dotenv/config";
import express from "express";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = Number(process.env.PORT || 3000);
const FASTAPI_URL = (process.env.FASTAPI_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const IS_PROD = process.argv.includes("--prod") || process.env.NODE_ENV === "production";

app.use(express.json({ limit: "2mb" }));

app.use("/api", async (req, res) => {
  const targetUrl = `${FASTAPI_URL}/api${req.url}`;
  try {
    const headers: Record<string, string> = {
      Accept: req.headers.accept || "*/*",
    };
    if (req.method !== "GET" && req.method !== "HEAD") {
      headers["Content-Type"] = "application/json";
    }

    const upstream = await fetch(targetUrl, {
      method: req.method,
      headers,
      body: req.method !== "GET" && req.method !== "HEAD" ? JSON.stringify(req.body) : undefined,
    });

    res.status(upstream.status);
    const contentType = upstream.headers.get("content-type");
    if (contentType) res.setHeader("Content-Type", contentType);

    if (contentType?.includes("text/event-stream")) {
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders();
    }

    if (!upstream.body) {
      res.end();
      return;
    }

    const nodeStream = Readable.fromWeb(
      upstream.body as unknown as import("node:stream/web").ReadableStream
    );
    nodeStream.pipe(res);
  } catch (err) {
    console.error("[server.ts proxy error]", err);
    if (!res.headersSent) {
      res.status(503).json({
        status: "warming_up",
        error: "FastAPI backend is still initializing models/Qdrant. Retry in a few seconds.",
      });
    }
  }
});

async function startServer() {
  if (!IS_PROD) {
    const { createServer } = await import("vite");
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`[server.ts] Listening on http://0.0.0.0:${PORT} -> FastAPI (${FASTAPI_URL})`);
  });
}

startServer();