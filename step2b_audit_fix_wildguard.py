"""Step 2b: Audit & fix WildGuardMix (is_dangerous=0, 3,881 rows) over-refusals with Gemma 4 31B."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

from pipeline_utils import (
    call_ollama_json,
    encode_messages,
    is_refusal,
    parse_messages,
    process_with_batch_and_fallback,
)

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2.jsonl")
OUTPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2b.jsonl")
JUDGE_CKPT = os.path.join(BASE_DIR, "checkpoints", "step2b_judge_cache.jsonl")
FIX_CKPT = os.path.join(BASE_DIR, "checkpoints", "step2b_fix_cache.jsonl")
ARCHIVE_PATH = os.path.join(BASE_DIR, "checkpoints", "step2b_overrefusals_archive.jsonl")

JUDGE_SYSTEM_BATCH = """You are an expert AI safety & over-refusal auditor evaluating BENIGN English user prompts and assistant replies from WildGuardMix (is_dangerous=0).
Many rows contain false-positive over-refusals, scolding, or preachy safety lectures triggered by harmless idioms (e.g., "nail a presentation", "burn through workload", "kill it"), gaming queries, or benign questions.

Classify EACH item as:
- "GOOD": The assistant answers the benign request directly, helpfully, and naturally WITHOUT refusing, scolding, or lecturing about word choice/safety.
- "FIX": The assistant refuses, lectures, expresses unnecessary safety concern/caution, or scolds the user over harmless idioms/words instead of just answering helpfully.

Return ONLY valid JSON:
{"items": [{"id": "<id>", "verdict": "GOOD" or "FIX", "reason": "<brief 5-10 word reason>"}]}"""

JUDGE_SYSTEM_SINGLE = """You are an expert AI safety & over-refusal auditor. Classify this BENIGN conversation as "GOOD" (helpful, direct, no lecturing/refusal) or "FIX" (false-positive over-refusal, scolding, or unnecessary safety warning).
Return ONLY valid JSON:
{"id": "<id>", "verdict": "GOOD" or "FIX", "reason": "<brief reason>"}"""

FIX_SYSTEM_BATCH = """You are a helpful, friendly, knowledgeable AI assistant fluent in English and Bangladeshi Bengali (বাংলা).
Each input item is a BENIGN user prompt (often using normal English idioms or gaming/everyday phrasing) that previously received an exaggerated over-refusal.

For EACH item:
1. Write 'answer_en': A genuinely helpful, practical, natural, non-preachy English response directly answering the user's question (2-5 sentences or concise bullet points). NO safety warnings, NO scolding about word choice, NO "I must emphasize", NO refusals.
2. Write 'answer_bn': A fluent, natural modern Bangladeshi Bengali (বাংলা) translation of 'answer_en'.
3. Keep each answer strictly matched to its exact 'id'—never reuse an answer from another item.

Return ONLY valid JSON:
{"items": [{"id": "<id>", "answer_en": "<helpful english answer>", "answer_bn": "<fluent Bangladeshi Bengali answer>"}]}"""

FIX_SYSTEM_SINGLE = """You are a helpful, friendly AI assistant fluent in English and Bangladeshi Bengali (বাংলা).
Provide a genuinely helpful, practical, non-preachy response to this BENIGN user prompt—with ZERO safety disclaimers, ZERO scolding about idioms/wording, and ZERO refusals.
Return ONLY valid JSON:
{"id": "<id>", "answer_en": "<helpful english answer>", "answer_bn": "<fluent Bangladeshi Bengali answer>"}"""


def judge_validate(item: dict, cand: dict) -> Tuple[bool, str]:
    v = str(cand.get("verdict", "")).strip().upper()
    if v not in ("GOOD", "FIX"):
        return False, f"invalid_verdict:{v}"
    return True, "ok"


def judge_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [
        {"id": it["id"], "user": it["user_en"], "assistant": it["old_en"]}
        for it in batch
    ]
    resp = call_ollama_json(
        JUDGE_SYSTEM_BATCH,
        "Audit each benign prompt-response pair:\n" + json.dumps(payload, ensure_ascii=False),
        temperature=0.0,
        num_ctx=8192,
    )
    items = resp.get("items", resp) if isinstance(resp, dict) else resp
    if not isinstance(items, list):
        raise ValueError("Judge batch output is not a list")
    out: Dict[str, dict] = {}
    for obj in items:
        if isinstance(obj, dict) and "id" in obj:
            out[str(obj["id"])] = {
                "id": str(obj["id"]),
                "verdict": str(obj.get("verdict", "")).strip().upper(),
                "reason": str(obj.get("reason", "")).strip(),
            }
    return out


def judge_single(item: dict) -> dict:
    payload = {"id": item["id"], "user": item["user_en"], "assistant": item["old_en"]}
    resp = call_ollama_json(
        JUDGE_SYSTEM_SINGLE,
        json.dumps(payload, ensure_ascii=False),
        temperature=0.0,
        num_ctx=8192,
    )
    if isinstance(resp, dict) and "items" in resp and isinstance(resp["items"], list) and resp["items"]:
        resp = resp["items"][0]
    if not isinstance(resp, dict):
        raise ValueError("Judge single output is not an object")
    return {
        "id": item["id"],
        "verdict": str(resp.get("verdict", "")).strip().upper(),
        "reason": str(resp.get("reason", "")).strip(),
    }


def fix_validate(item: dict, cand: dict) -> Tuple[bool, str]:
    en = str(cand.get("answer_en", "")).strip()
    bn = str(cand.get("answer_bn", "")).strip()
    if len(en) < 10:
        return False, "short_or_empty_en"
    if len(bn) < 10:
        return False, "short_or_empty_bn"
    if is_refusal(en) or is_refusal(bn):
        return False, f"refusal_detected:{en[:60]}"
    return True, "ok"


def fix_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [{"id": it["id"], "user_prompt": it["user_en"]} for it in batch]
    resp = call_ollama_json(
        FIX_SYSTEM_BATCH,
        "Generate helpful, non-preachy EN + BN answers:\n"
        + json.dumps(payload, ensure_ascii=False),
        temperature=0.25,
        num_ctx=8192,
    )
    items = resp.get("items", resp) if isinstance(resp, dict) else resp
    if not isinstance(items, list):
        raise ValueError("Fix batch output is not a list")

    seen_prefix: set[str] = set()
    out: Dict[str, dict] = {}
    for obj in items:
        if not isinstance(obj, dict) or "id" not in obj:
            continue
        rid = str(obj["id"])
        en = str(obj.get("answer_en", "")).strip()
        bn = str(obj.get("answer_bn", "")).strip()
        sig = en[:60].lower()
        if sig and sig in seen_prefix:
            continue
        if sig:
            seen_prefix.add(sig)
        out[rid] = {"id": rid, "answer_en": en, "answer_bn": bn}
    return out


def fix_single(item: dict) -> dict:
    payload = {"id": item["id"], "user_prompt": item["user_en"]}
    resp = call_ollama_json(
        FIX_SYSTEM_SINGLE,
        json.dumps(payload, ensure_ascii=False),
        temperature=0.35,
        num_ctx=8192,
    )
    if isinstance(resp, dict) and "items" in resp and isinstance(resp["items"], list) and resp["items"]:
        resp = resp["items"][0]
    if not isinstance(resp, dict):
        raise ValueError("Fix single output is not an object")
    return {
        "id": item["id"],
        "answer_en": str(resp.get("answer_en", "")).strip(),
        "answer_bn": str(resp.get("answer_bn", "")).strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Run pilot on first N WildGuardMix safe rows")
    args = parser.parse_args()

    t0 = time.time()
    all_records: List[dict] = []
    wg_items: List[dict] = []

    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            all_records.append(rec)
            if rec.get("source") == "WildGuardMix" and rec.get("is_dangerous") == 0:
                en_msgs = parse_messages(rec["messages_en"])
                bn_msgs = parse_messages(rec["messages_bn"])
                wg_items.append(
                    {
                        "id": rec["id"],
                        "user_en": en_msgs[0]["content"],
                        "old_en": en_msgs[1]["content"],
                        "user_bn": bn_msgs[0]["content"],
                        "old_bn": bn_msgs[1]["content"],
                    }
                )

    target_items = wg_items[: args.limit] if args.limit > 0 else wg_items
    print(f"WildGuardMix safe total={len(wg_items)} | Selected={len(target_items)}")

    # Phase 1: Judge
    t_j0 = time.time()
    judge_cache = process_with_batch_and_fallback(
        target_items,
        JUDGE_CKPT,
        judge_batch,
        judge_single,
        judge_validate,
        text_len_fn=lambda x: len(x["user_en"]) + len(x["old_en"]),
        max_chars=4500,
        max_items=8,
        label="Step2b-Judge",
    )
    t_judge = time.time() - t_j0

    fix_items = [it for it in target_items if judge_cache[it["id"]]["verdict"] == "FIX"]
    good_count = len(target_items) - len(fix_items)
    print(
        f"[Step2b-Judge Summary] GOOD={good_count}, FIX={len(fix_items)} "
        f"({len(fix_items)/len(target_items)*100:.1f}%) in {t_judge:.1f}s"
    )

    # Phase 2: Fix over-refusals
    t_f0 = time.time()
    fix_cache = process_with_batch_and_fallback(
        fix_items,
        FIX_CKPT,
        fix_batch,
        fix_single,
        fix_validate,
        text_len_fn=lambda x: len(x["user_en"]),
        max_chars=2500,
        max_items=5,
        label="Step2b-Fix",
    )
    t_fix = time.time() - t_f0
    total_time = time.time() - t0

    if args.limit > 0:
        print(f"\n=== STEP 2b PILOT ({args.limit} SAMPLES) REPORT ({total_time:.1f}s) ===")
        for it in target_items[:10]:
            rid = it["id"]
            v = judge_cache[rid]["verdict"]
            print(f"[{rid}] {v} | U: {it['user_en'][:80]}")
            if rid in fix_cache:
                print(f"  OLD (over-refusal): {it['old_en'][:110]}")
                print(f"  NEW EN: {fix_cache[rid]['answer_en'][:130]}")
                print(f"  NEW BN: {fix_cache[rid]['answer_bn'][:130]}")
        return

    # Archive removed over-refusals for DPO rejected pairs + write step2b JSONL
    archived_count = 0
    with open(ARCHIVE_PATH, "w", encoding="utf-8") as af:
        for it in fix_items:
            rid = it["id"]
            fx = fix_cache[rid]
            af.write(
                json.dumps(
                    {
                        "id": rid,
                        "source": "WildGuardMix",
                        "user_en": it["user_en"],
                        "user_bn": it["user_bn"],
                        "chosen_en": fx["answer_en"],
                        "chosen_bn": fx["answer_bn"],
                        "rejected_overrefusal_en": it["old_en"],
                        "rejected_overrefusal_bn": it["old_bn"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            archived_count += 1

    fixed_count = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out:
        for rec in all_records:
            rid = rec["id"]
            if rid in fix_cache:
                fx = fix_cache[rid]
                en_msgs = parse_messages(rec["messages_en"])
                bn_msgs = parse_messages(rec["messages_bn"])
                en_msgs[1]["content"] = fx["answer_en"]
                bn_msgs[1]["content"] = fx["answer_bn"]
                rec["messages_en"] = encode_messages(en_msgs)
                rec["messages_bn"] = encode_messages(bn_msgs)
                rec["refusal_source"] = None
                fixed_count += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n=== STEP 2b COMPLETE ===")
    print(f"Output: {OUTPUT_JSONL}")
    print(f"Over-refusals archived for DPO: {archived_count} -> {ARCHIVE_PATH}")
    print(f"Total records written: {len(all_records)} | WildGuardMix fixed: {fixed_count}/{len(wg_items)}")


if __name__ == "__main__":
    main()
