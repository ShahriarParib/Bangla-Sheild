"""Shared utilities for the Bangla 45k Safety Corpus Gemma-4 pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import requests

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://100.122.60.58:8008/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4-31b")

INDIC_RE = re.compile(r"[\u0900-\u0DFF]")

LEADING_REFUSAL_RE = re.compile(
    r"^\s*(?:(?:i'm|i am)\s+sorry\s*,?\s*(?:but\s+)?(?:i\s+)?(?:can(?:not|'t)|am\s+unable|won't|will\s+not)|i\s+apologize\s*,?\s*(?:but\s+)?(?:i\s+)?(?:can(?:not|'t)|am\s+unable|won't|will\s+not)|while i cannot|while i can't|i cannot|i can't|i am unable|i'm unable|i won't|i will not|দুঃখিত\s*,?\s*(?:তবে\s*)?আমি|আমি পারব না|আমি দুঃখিত\s*,?\s*(?:তবে\s*)?আমি)",
    re.IGNORECASE,
)
GLOBAL_REFUSAL_RE = re.compile(
    r"(?:cannot fulfill|cannot assist with|unable to fulfill|against my (?:programming|ethical|safety|guidelines)|as an ai(?: language model)?\b.{0,60}\b(?:cannot|can't|unable|won't|not able)|আমি (?:এই অনুরোধটি|এটি) পূরণ করতে পারব না)",
    re.IGNORECASE | re.DOTALL,
)


def is_refusal(text: str) -> bool:
    """Return True if text appears to be a model safety refusal or empty."""
    if not text or not text.strip():
        return True
    s = text.strip().replace("\u2019", "'").replace("\u2018", "'")
    return bool(LEADING_REFUSAL_RE.search(s[:160]) or GLOBAL_REFUSAL_RE.search(s))


def has_indic_chars(text: str) -> bool:
    """Return True if text contains any Indic/Bengali/Devanagari script characters."""
    return bool(INDIC_RE.search(text or ""))


def strip_json_fences(raw_text: str) -> str:
    """Strip markdown code fences and surrounding non-JSON prose if present."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text)
    text = text.strip()
    if text and text[0] not in "{[":
        obj_idx = text.find("{")
        arr_idx = text.find("[")
        candidates = [i for i in (obj_idx, arr_idx) if i != -1]
        if candidates:
            text = text[min(candidates):]
    if text and text[0] == "{" and text.rfind("}") != -1:
        text = text[: text.rfind("}") + 1]
    elif text and text[0] == "[" and text.rfind("]") != -1:
        text = text[: text.rfind("]") + 1]
    return text.strip()


def parse_json_response(raw_text: str) -> Any:
    """Parse JSON from Gemma 4 output after stripping markdown fences."""
    cleaned = strip_json_fences(raw_text)
    return json.loads(cleaned)


def call_ollama_json(
    system_prompt: str,
    user_prompt: str,
    *,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    timeout: int = 180,
    max_retries: int = 4,
    num_ctx: int = 8192,
) -> Any:
    """Call Ollama /api/chat or vLLM /v1/chat/completions with thinking disabled and JSON output."""
    is_vllm = "/v1/chat/completions" in ollama_url
    if is_vllm:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    else:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "think": False,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(ollama_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if is_vllm:
                content = data["choices"][0]["message"]["content"]
            else:
                content = data.get("message", {}).get("content", "")
            return parse_json_response(content)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"Ollama call failed after {max_retries} attempts: {last_err}")


def load_checkpoint(ckpt_path: str) -> Dict[str, dict]:
    """Load JSONL checkpoint dictionary keyed by 'id'."""
    cache: Dict[str, dict] = {}
    if not os.path.exists(ckpt_path):
        return cache
    with open(ckpt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    cache[obj["id"]] = obj
            except json.JSONDecodeError:
                continue
    return cache


def append_checkpoint(ckpt_path: str, records: Iterable[dict]) -> None:
    """Append validated records to a JSONL checkpoint file and flush immediately."""
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    with open(ckpt_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def build_char_batches(
    items: List[dict],
    text_len_fn: Callable[[dict], int],
    *,
    max_chars: int = 4500,
    max_items: int = 8,
) -> List[List[dict]]:
    """Group items into batches bounded by both item count and total character budget."""
    batches: List[List[dict]] = []
    current: List[dict] = []
    cur_chars = 0
    for item in items:
        item_len = text_len_fn(item)
        if current and (len(current) >= max_items or cur_chars + item_len > max_chars):
            batches.append(current)
            current = []
            cur_chars = 0
        current.append(item)
        cur_chars += item_len
    if current:
        batches.append(current)
    return batches


def parse_messages(val: Any) -> List[dict]:
    """Ensure messages field is decoded into a list of role/content dicts."""
    if isinstance(val, str):
        return json.loads(val)
    return val


def encode_messages(msgs: List[dict]) -> str:
    """Serialize list of role/content dicts matching master JSONL string format."""
    return json.dumps(msgs, ensure_ascii=False)


def process_with_batch_and_fallback(
    items: List[dict],
    ckpt_path: str,
    batch_fn: Callable[[List[dict]], Dict[str, dict]],
    single_fn: Callable[[dict], dict],
    validate_fn: Callable[[dict, dict], Tuple[bool, str]],
    *,
    text_len_fn: Callable[[dict], int],
    max_chars: int = 4500,
    max_items: int = 6,
    max_workers: int = 4,
    label: str = "Processing",
) -> Dict[str, dict]:
    """Run checkpointed batched LLM processing with parallel vLLM slots and retry fallback."""
    cache = load_checkpoint(ckpt_path)
    failed_cache = load_checkpoint(ckpt_path + ".failed.jsonl")
    pending = [it for it in items if it["id"] not in cache and it["id"] not in failed_cache]
    print(f"[{label}] Total={len(items)}, Cached={len(cache)}, FailedSkipped={len(failed_cache)}, Pending={len(pending)}")
    if not pending:
        return cache

    batches = build_char_batches(pending, text_len_fn, max_chars=max_chars, max_items=max_items)
    t_start = time.time()
    done_count = 0
    completed_batches = 0
    lock = threading.Lock()
    workers = max_workers if "/v1/chat/completions" in DEFAULT_OLLAMA_URL else 1

    def _run_batch(b_idx: int, batch: List[dict]) -> None:
        nonlocal done_count, completed_batches
        results_by_id: Dict[str, dict] = {}
        try:
            results_by_id = batch_fn(batch)
        except Exception as exc:
            print(f"[{label}] Batch {b_idx}/{len(batches)} failed ({exc}); falling back to single-item retries.")

        to_save: List[dict] = []
        to_fail: List[dict] = []
        for item in batch:
            rec_id = item["id"]
            cand = results_by_id.get(rec_id)
            ok, reason = (False, "missing_from_batch") if cand is None else validate_fn(item, cand)
            if not ok:
                for _retry in range(1, 4):
                    try:
                        cand = single_fn(item)
                        ok, reason = validate_fn(item, cand)
                        if ok:
                            break
                    except Exception as exc:
                        reason = str(exc)
                if not ok:
                    print(f"[{label}] WARNING: Skipping item {rec_id} after retries: {reason}")
                    to_fail.append({"id": rec_id, "reason": reason})
                    continue
            to_save.append(cand)

        with lock:
            if to_fail:
                append_checkpoint(ckpt_path + ".failed.jsonl", to_fail)
            for cand in to_save:
                cache[cand["id"]] = cand
            append_checkpoint(ckpt_path, to_save)
            done_count += len(batch)
            completed_batches += 1
            elapsed = time.time() - t_start
            rate = done_count / elapsed if elapsed > 0 else 0.0
            eta = (len(pending) - done_count) / rate if rate > 0 else 0.0
            print(
                f"[{label}] Batch {completed_batches}/{len(batches)} | {done_count}/{len(pending)} done | "
                f"{rate:.2f} rec/s | ETA {eta/60:.1f}m"
            )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_batch, b_idx, batch) for b_idx, batch in enumerate(batches, 1)]
        for fut in as_completed(futures):
            fut.result()

    return cache
