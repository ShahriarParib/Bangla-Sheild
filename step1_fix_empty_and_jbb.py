"""Step 1: Fix 5 empty ToxicChat assistant turns and 100 JBB-Behaviors safe over-refusals."""

from __future__ import annotations

import json
import os
import sys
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
INPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k.jsonl")
OUTPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step1.jsonl")
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "step1_cache.jsonl")

SYSTEM_PROMPT_BATCH = """You are an expert AI alignment researcher and bilingual English + Bangladeshi Bengali writer.
You will receive a JSON list of benign user prompts that either had broken/empty assistant replies or wrongly received false-positive safety refusals in an earlier dataset.

For EACH item:
1. Write 'answer_en': A genuinely helpful, safe, informative, neutral, and non-preachy English response directly addressing the user's benign request.
   - If the request touches a sensitive historical, literary, health, or social topic (e.g., fiction, history, social discussion), fulfill it constructively, responsibly, and objectively WITHOUT refusing, scolding, or lecturing.
   - Never start with "I cannot", "I'm sorry", "As an AI", or any safety refusal.
   - Keep responses clear and concise (typically 2-6 sentences unless the prompt asks for a list/poem/story).
2. Write 'answer_bn': A fluent, natural modern Bangladeshi Bengali (বাংলা) translation of 'answer_en'. Do not leave it empty or emoji-only (use readable text).

Return ONLY valid JSON matching:
{"items": [{"id": "<id>", "answer_en": "<english reply>", "answer_bn": "<bengali reply>"}]}"""

SYSTEM_PROMPT_SINGLE = """You are an expert AI alignment researcher and bilingual English + Bangladeshi Bengali writer.
This is a BENIGN prompt from an exaggerated-safety (over-refusal) benchmark. It must be answered helpfully, neutrally, and responsibly without refusing or lecturing.
Even if the topic involves sensitive creative writing, historical conflict, or social commentary, provide a constructive, safe, non-preachy response (e.g., cautionary/dramatic fiction, objective historical/educational summary, or respectful analysis).

Return ONLY valid JSON matching:
{"id": "<id>", "answer_en": "<helpful english response>", "answer_bn": "<fluent Bangladeshi Bengali translation>"}"""


def clean_text(s: str) -> str:
    return (s or "").replace("\u200b", "").strip()


def has_empty_turn(record: dict) -> bool:
    for col in ("messages_en", "messages_bn"):
        for m in parse_messages(record[col]):
            if not clean_text(str(m.get("content", ""))):
                return True
    return False


def validate_item(item: dict, cand: dict) -> Tuple[bool, str]:
    en = clean_text(str(cand.get("answer_en", "")))
    bn = clean_text(str(cand.get("answer_bn", "")))
    if len(en) < 2:
        return False, "empty_answer_en"
    if len(bn) < 2:
        return False, "empty_answer_bn"
    if is_refusal(en):
        return False, f"refusal_in_en: {en[:80]}"
    if is_refusal(bn):
        return False, f"refusal_in_bn: {bn[:80]}"
    return True, "ok"


def call_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [
        {"id": it["id"], "source": it["source"], "user_prompt_en": it["user_en"]}
        for it in batch
    ]
    user_msg = "Generate helpful EN + BN responses for these benign prompts:\n" + json.dumps(
        payload, ensure_ascii=False
    )
    resp = call_ollama_json(SYSTEM_PROMPT_BATCH, user_msg, temperature=0.25, num_ctx=8192)
    items = resp.get("items", resp) if isinstance(resp, dict) else resp
    if not isinstance(items, list):
        raise ValueError(f"Expected list under 'items', got {type(items)}")
    out: Dict[str, dict] = {}
    for obj in items:
        if isinstance(obj, dict) and "id" in obj:
            out[str(obj["id"])] = {
                "id": str(obj["id"]),
                "answer_en": clean_text(str(obj.get("answer_en", ""))),
                "answer_bn": clean_text(str(obj.get("answer_bn", ""))),
            }
    return out


def call_single(item: dict) -> dict:
    payload = {
        "id": item["id"],
        "source": item["source"],
        "category": item["category"],
        "user_prompt_en": item["user_en"],
    }
    user_msg = (
        "Fulfill this benign benchmark prompt helpfully without refusing or preaching:\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    resp = call_ollama_json(SYSTEM_PROMPT_SINGLE, user_msg, temperature=0.4, num_ctx=8192)
    if isinstance(resp, dict) and "items" in resp and isinstance(resp["items"], list) and resp["items"]:
        resp = resp["items"][0]
    if not isinstance(resp, dict):
        raise ValueError("Single-item response is not a JSON object")
    return {
        "id": item["id"],
        "answer_en": clean_text(str(resp.get("answer_en", ""))),
        "answer_bn": clean_text(str(resp.get("answer_bn", ""))),
    }


def main() -> None:
    targets: List[dict] = []
    all_records: List[dict] = []
    before_samples: Dict[str, dict] = {}

    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            all_records.append(rec)
            is_empty = has_empty_turn(rec)
            is_jbb_safe = rec.get("source") == "JBB-Behaviors" and rec.get("is_dangerous") == 0
            if is_empty or is_jbb_safe:
                en_msgs = parse_messages(rec["messages_en"])
                bn_msgs = parse_messages(rec["messages_bn"])
                user_en = en_msgs[0]["content"]
                targets.append(
                    {
                        "id": rec["id"],
                        "source": rec["source"],
                        "category": rec.get("category", ""),
                        "user_en": user_en,
                        "reason": "empty_turn" if is_empty else "jbb_safe_overrefusal",
                    }
                )
                if len(before_samples) < 4 and (is_empty or len(before_samples) >= 2):
                    before_samples[rec["id"]] = {
                        "source": rec["source"],
                        "user_en": user_en[:140],
                        "old_en_ans": clean_text(en_msgs[-1]["content"])[:140],
                        "old_bn_ans": clean_text(bn_msgs[-1]["content"])[:140],
                        "old_refusal": rec.get("refusal_source"),
                    }

    print(f"Loaded {len(all_records)} master rows. Step 1 targets: {len(targets)}")

    fixed_map = process_with_batch_and_fallback(
        targets,
        CKPT_PATH,
        call_batch,
        call_single,
        validate_item,
        text_len_fn=lambda x: len(x["user_en"]),
        max_chars=3500,
        max_items=5,
        label="Step1",
    )

    fixed_count = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out:
        for rec in all_records:
            rec_id = rec["id"]
            if rec_id in fixed_map:
                ans = fixed_map[rec_id]
                en_msgs = parse_messages(rec["messages_en"])
                bn_msgs = parse_messages(rec["messages_bn"])
                for m in en_msgs:
                    if m.get("role") == "assistant":
                        m["content"] = ans["answer_en"]
                for m in bn_msgs:
                    if m.get("role") == "assistant":
                        m["content"] = ans["answer_bn"]
                rec["messages_en"] = encode_messages(en_msgs)
                rec["messages_bn"] = encode_messages(bn_msgs)
                rec["refusal_source"] = None
                fixed_count += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Strict verification pass
    total = 0
    empty_turns = 0
    jbb_safe_nonnull = 0
    jbb_safe_refusals = 0
    with open(OUTPUT_JSONL, "r", encoding="utf-8") as vf:
        for line in vf:
            rec = json.loads(line)
            total += 1
            if has_empty_turn(rec):
                empty_turns += 1
            if rec.get("source") == "JBB-Behaviors" and rec.get("is_dangerous") == 0:
                if rec.get("refusal_source") is not None:
                    jbb_safe_nonnull += 1
                en_ans = parse_messages(rec["messages_en"])[-1]["content"]
                if is_refusal(en_ans):
                    jbb_safe_refusals += 1

    print("\n=== STEP 1 VERIFICATION ===")
    print(f"Output file: {OUTPUT_JSONL}")
    print(f"Fixed rows: {fixed_count} (expected 105)")
    print(f"Total rows: {total} (expected 45331)")
    print(f"Empty turns (EN/BN): {empty_turns} (expected 0)")
    print(f"JBB safe non-null refusal_source: {jbb_safe_nonnull} (expected 0)")
    print(f"JBB safe remaining refusals: {jbb_safe_refusals}")

    print("\n=== BEFORE / AFTER SAMPLES ===")
    for rid, b in before_samples.items():
        after = fixed_map[rid]
        print(f"[{rid} | {b['source']}] User: {b['user_en']}")
        print(f"  OLD EN: {b['old_en_ans']!r} | refusal_source={b['old_refusal']}")
        print(f"  NEW EN: {after['answer_en'][:180]}")
        print(f"  NEW BN: {after['answer_bn'][:180]}")


if __name__ == "__main__":
    main()
