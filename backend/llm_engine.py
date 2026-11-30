from typing import Iterator, Literal
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from backend.config import (
    DASHSCOPE_API_KEY,
    DASHSCOPE_BASE_URL,
    HF_CACHE_DIR,
    LLM_BACKEND,
    LOCAL_QWEN_MODEL,
    QWEN_FLASH_MODEL,
)

ApproachType = Literal["rag_token", "rag_sequence", "qwen_flash"]

STRICT_SYSTEM_PROMPT = (
    "You are a strictly grounded factual research assistant. "
    "Answer ONLY using the provided context sources ([Source 1], [Source 2], ...). "
    "Cite every factual claim inline using exact bracket citations like [Source 1] or [Source 2]. "
    "If the provided sources do not contain the answer, respond strictly with: "
    "'I cannot answer this based on the retrieved context.'"
)


def assemble_cited_context(docs: list[dict]) -> str:
    return "\n\n".join(
        f"[Source {i}] (Title: {d['title']} | prior p_eta={d.get('p_eta', 0):.3f})\n{d['text']}"
        for i, d in enumerate(docs, 1)
    )


class LLMEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.openai_client = None
        if DASHSCOPE_API_KEY:
            from openai import OpenAI
            self.openai_client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_BASE_URL)
        self.local_model = None
        self.local_tok = None

    def _load_local_qwen(self):
        if self.local_model is not None:
            return
        cache = str(HF_CACHE_DIR)
        self.local_tok = AutoTokenizer.from_pretrained(LOCAL_QWEN_MODEL, trust_remote_code=True, cache_dir=cache)
        self.local_tok.padding_side = "left"
        if self.local_tok.pad_token_id is None:
            self.local_tok.pad_token_id = self.local_tok.eos_token_id

        if self.device == "cuda":
            bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            self.local_model = AutoModelForCausalLM.from_pretrained(
                LOCAL_QWEN_MODEL, quantization_config=bnb_cfg, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True, cache_dir=cache
            ).eval()
        else:
            self.local_model = AutoModelForCausalLM.from_pretrained(
                LOCAL_QWEN_MODEL, torch_dtype=torch.float32, trust_remote_code=True, cache_dir=cache
            ).to(self.device).eval()

    def _format_local_chat(self, user_prompt: str, system_prompt: str = STRICT_SYSTEM_PROMPT) -> str:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        try:
            return self.local_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.local_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def _local_complete(self, prompt: str, system_prompt: str, max_new_tokens: int = 80) -> str:
        self._load_local_qwen()
        chat = self._format_local_chat(prompt, system_prompt)
        inp = self.local_tok([chat], return_tensors="pt", truncation=True, max_length=768).to(self.local_model.device)
        out = self.local_model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.local_tok.pad_token_id)
        return self.local_tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def preprocess_query_and_hyde(self, query: str) -> tuple[str, str]:
        if self.openai_client and LLM_BACKEND == "qwen_flash":
            r1 = self.openai_client.chat.completions.create(
                model=QWEN_FLASH_MODEL,
                messages=[{"role": "user", "content": f"Rewrite into a concise Wikipedia search query (query only): {query}"}],
                max_tokens=32,
                extra_body={"enable_thinking": False},
            )
            r2 = self.openai_client.chat.completions.create(
                model=QWEN_FLASH_MODEL,
                messages=[{"role": "user", "content": f"Write a short 2-sentence Wikipedia paragraph answering: {query}"}],
                max_tokens=80,
                extra_body={"enable_thinking": False},
            )
            return (r1.choices[0].message.content or query).strip(), (r2.choices[0].message.content or query).strip()

        rewritten = self._local_complete(
            f"Rewrite into a concise keyword-rich Wikipedia search query (output ONLY the query): {query}",
            "You are a search query optimizer.",
            max_new_tokens=28,
        ) or query
        hyde = self._local_complete(
            f"Write a short 2-sentence factual Wikipedia paragraph that answers: {query}",
            "You are an encyclopedia writer.",
            max_new_tokens=72,
        ) or query
        return rewritten, hyde

    def stream_grounded_flash(self, query: str, docs: list[dict]) -> Iterator[dict]:
        context_block = assemble_cited_context(docs)
        user_msg = f"Context Sources:\n{context_block}\n\nQuestion: {query}\nAnswer with inline [Source N] citations:"

        if self.openai_client:
            stream = self.openai_client.chat.completions.create(
                model=QWEN_FLASH_MODEL,
                messages=[
                    {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                stream=True,
                temperature=0.1,
                extra_body={"enable_thinking": False},
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield {"type": "token", "text": delta, "source": None}
            yield {"type": "meta", "model": QWEN_FLASH_MODEL}
            return

        text = self._local_complete(user_msg, STRICT_SYSTEM_PROMPT, max_new_tokens=150)
        for word in text.split(" "):
            yield {"type": "token", "text": word + " ", "source": None}
        yield {"type": "meta", "model": f"{LOCAL_QWEN_MODEL} (grounded-flash)"}

    @torch.inference_mode()
    def stream_rag_token(self, query: str, docs: list[dict], max_new_tokens: int = 80) -> Iterator[dict]:
        """Lewis et al. (2020) Eq. 3: Token-level marginalization across top-K docs."""
        self._load_local_qwen()
        K = len(docs)
        dev = self.local_model.device
        prompts = [
            self._format_local_chat(
                f"[Source {i}] ({d['title']}): {d['text']}\n\nQuestion: {query}\n"
                f"Answer concisely using ONLY [Source {i}] and cite [Source {i}]:"
            )
            for i, d in enumerate(docs, 1)
        ]
        self.local_tok.padding_side = "left"
        enc = self.local_tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        cur_ids, cur_mask = enc["input_ids"], enc["attention_mask"]
        p_eta = torch.tensor([d.get("p_eta", 1.0 / K) for d in docs], device=dev, dtype=torch.float32)

        past_kv, use_cache = None, True
        for step in range(max_new_tokens):
            if use_cache and past_kv is not None:
                try:
                    out = self.local_model(input_ids=cur_ids[:, -1:], attention_mask=cur_mask, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                except Exception:
                    use_cache, past_kv = False, None
                    out = self.local_model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False)
            else:
                out = self.local_model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=use_cache)
                if use_cache:
                    past_kv = out.past_key_values

            probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
            weighted = p_eta.unsqueeze(1) * probs
            marginal = weighted.sum(dim=0)
            marginal[self.local_tok.pad_token_id] = 0.0
            if step == 0 and self.local_tok.eos_token_id is not None:
                marginal[self.local_tok.eos_token_id] = 0.0

            next_id = int(torch.argmax(marginal).item())
            if next_id == self.local_tok.eos_token_id:
                break

            top_doc = int(torch.argmax(weighted[:, next_id]).item())
            yield {"type": "token", "text": self.local_tok.decode([next_id]), "source": f"Source {top_doc + 1}"}

            next_col = torch.full((K, 1), next_id, dtype=torch.long, device=dev)
            cur_ids = torch.cat([cur_ids, next_col], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((K, 1), dtype=cur_mask.dtype, device=dev)], dim=1)

        yield {"type": "meta", "model": f"{LOCAL_QWEN_MODEL} (RAG-Token)"}

    @torch.inference_mode()
    def stream_rag_sequence(self, query: str, docs: list[dict], max_new_tokens: int = 80) -> Iterator[dict]:
        """Lewis et al. (2020) Eq. 2 & §2.5: Thorough sequence marginalization across all K docs."""
        self._load_local_qwen()
        K = len(docs)
        dev = self.local_model.device
        prompts = [
            self._format_local_chat(
                f"[Source {i}] ({d['title']}): {d['text']}\n\nQuestion: {query}\n"
                f"Answer concisely using ONLY [Source {i}] and cite [Source {i}]:"
            )
            for i, d in enumerate(docs, 1)
        ]
        self.local_tok.padding_side = "left"
        enc = self.local_tok(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        P = enc["input_ids"].shape[1]

        candidates, seen = [], set()
        for do_sample in (False, True):
            kw = {"max_new_tokens": max_new_tokens, "pad_token_id": self.local_tok.pad_token_id, "do_sample": do_sample}
            if do_sample:
                kw.update({"temperature": 0.7, "top_p": 0.9})
            gen_out = self.local_model.generate(**enc, **kw)
            for row in gen_out:
                txt = self.local_tok.decode(row[P:], skip_special_tokens=True).strip()
                if txt and txt not in seen:
                    seen.add(txt)
                    candidates.append(txt)

        if not candidates:
            yield {"type": "token", "text": "I cannot answer this based on the retrieved context.", "source": None}
            yield {"type": "meta", "model": f"{LOCAL_QWEN_MODEL} (RAG-Sequence)", "candidates": []}
            return

        log_p_eta = torch.log(torch.tensor([d.get("p_eta", 1.0 / K) for d in docs], device=dev, dtype=torch.float32) + 1e-12)
        scored = []
        for cand in candidates:
            cand_ids = self.local_tok(
                cand + (self.local_tok.eos_token or ""), add_special_tokens=False, return_tensors="pt", truncation=True, max_length=max_new_tokens + 4
            ).input_ids.to(dev)
            L = cand_ids.shape[1]
            cand_k = cand_ids.repeat(K, 1)
            full_ids = torch.cat([enc["input_ids"], cand_k], dim=1)
            full_mask = torch.cat([enc["attention_mask"], torch.ones((K, L), dtype=enc["attention_mask"].dtype, device=dev)], dim=1)

            out = self.local_model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
            log_probs = torch.log_softmax(out.logits[:, P - 1 : P + L - 1, :].float(), dim=-1)
            seq_lp = torch.gather(log_probs, dim=-1, index=cand_k.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            marginal_lp = float(torch.logsumexp(log_p_eta + seq_lp, dim=0).item())
            scored.append({"text": cand, "log_prob": round(marginal_lp, 3)})

        scored.sort(key=lambda x: x["log_prob"], reverse=True)
        winner = scored[0]["text"]
        for word in winner.split(" "):
            yield {"type": "token", "text": word + " ", "source": None}
        yield {"type": "meta", "model": f"{LOCAL_QWEN_MODEL} (RAG-Sequence)", "candidates": scored[:3]}