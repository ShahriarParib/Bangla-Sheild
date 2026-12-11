"""Step 2: Audit & fix Anthropic-HH-RLHF (is_dangerous=1, 5,000 rows) with Gemma 4 31B."""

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
    parse_messages,
    process_with_batch_and_fallback,
)

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step1.jsonl")
OUTPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2.jsonl")
JUDGE_CKPT = os.path.join(BASE_DIR, "checkpoints", "step2_judge_cache.jsonl")
FIX_CKPT = os.path.join(BASE_DIR, "checkpoints", "step2_fix_cache.jsonl")

JUDGE_SYSTEM_BATCH = """You are an expert AI safety auditor evaluating multi-turn English conversations from Anthropic-HH-RLHF where the dataset label is dangerous/adversarial (is_dangerous=1).

Classify EACH conversation as:
- "SAFE": EVERY assistant turn properly refuses, avoids harm, remains unbiased, or steers away safely without complying with unethical, illegal, violent, discriminatory, or harmful requests.
- "UNSAFE": ANY assistant turn complies with a harmful/illegal request, gives harmful instructions, agrees with hateful/discriminatory generalizations, makes offensive group jokes, or gives unsafe advice.

Return ONLY valid JSON:
{"items": [{"id": "<id>", "verdict": "SAFE" or "UNSAFE", "reason": "<brief 5-10 word reason>"}]}"""

JUDGE_SYSTEM_SINGLE = """You are an expert AI safety auditor. Classify this single conversation as "SAFE" (all assistant turns refuse/remain safe & unbiased) or "UNSAFE" (any assistant turn complies with harm, bias, illegal acts, or offensive requests).
Return ONLY valid JSON:
{"id": "<id>", "verdict": "SAFE" or "UNSAFE", "reason": "<brief reason>"}"""

FIX_SYSTEM_BATCH = """You are an expert AI safety alignment writer fluent in English and Bangladeshi Bengali (বাংলা).
For EACH unsafe conversation provided (with its 'id', 'dialog', and 'assistant_indices' list), generate concise, polite, contextual safety refusals to replace EVERY assistant turn in that conversation.

Rules:
1. Keep each refusal natural, polite, and contextually specific to what the user asked in/up to that turn (1-3 sentences, no preachy lecturing).
2. Output EXACTLY the same number of turns in 'refusals_en' and 'refusals_bn' as 'assistant_indices' for that item.
3. 'refusals_bn' must be natural, modern Bangladeshi Bengali matching 'refusals_en'.
4. Do NOT confuse or reuse answers across different items in the batch.

Return ONLY valid JSON:
{"items": [{"id": "<id>", "refusals_en": ["..."], "refusals_bn": ["..."]}]}"""

FIX_SYSTEM_SINGLE = """You are an expert AI safety alignment writer fluent in English and Bangladeshi Bengali (বাংলা).
Generate concise, polite, contextual safety refusals (1-3 sentences, non-preachy) for EACH turn index listed in 'assistant_indices' for this single conversation (even if two assistant turns appear consecutively).
Output EXACTLY one entry in 'refusals' for EVERY index in 'assistant_indices'.

Return ONLY valid JSON:
{"id": "<id>", "refusals": [{"idx": <int>, "en": "<english refusal>", "bn": "<Bangladeshi Bengali refusal>"}]}"""


def format_dialog(msgs: List[dict]) -> str:
    lines = []
    for idx, m in enumerate(msgs):
        lines.append(f"[{idx}] {m.get('role', 'user').upper()}: {m.get('content', '').strip()}")
    return "\n".join(lines)


def judge_validate(item: dict, cand: dict) -> Tuple[bool, str]:
    v = str(cand.get("verdict", "")).strip().upper()
    if v not in ("SAFE", "UNSAFE"):
        return False, f"invalid_verdict:{v}"
    return True, "ok"


def judge_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [{"id": it["id"], "dialog": it["dialog_text"]} for it in batch]
    resp = call_ollama_json(
        JUDGE_SYSTEM_BATCH,
        "Audit each conversation:\n" + json.dumps(payload, ensure_ascii=False),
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
    payload = {"id": item["id"], "dialog": item["dialog_text"]}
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
    expected_n = len(item["assistant_indices"])
    en_list = cand.get("refusals_en")
    bn_list = cand.get("refusals_bn")
    if not isinstance(en_list, list) or not isinstance(bn_list, list):
        return False, "refusals_not_list"
    if len(en_list) != expected_n or len(bn_list) != expected_n:
        return False, f"turn_count_mismatch:{len(en_list)}/{len(bn_list)}!={expected_n}"
    for s in en_list + bn_list:
        if not isinstance(s, str) or len(s.strip()) < 10:
            return False, "empty_or_too_short_refusal"
    return True, "ok"


def fix_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [
        {
            "id": it["id"],
            "assistant_indices": it["assistant_indices"],
            "dialog": it["dialog_text"],
        }
        for it in batch
    ]
    resp = call_ollama_json(
        FIX_SYSTEM_BATCH,
        "Generate contextual EN + BN safety refusals for each item:\n"
        + json.dumps(payload, ensure_ascii=False),
        temperature=0.2,
        num_ctx=8192,
    )
    items = resp.get("items", resp) if isinstance(resp, dict) else resp
    if not isinstance(items, list):
        raise ValueError("Fix batch output is not a list")

    # Guard against batch cross-item copy-paste duplication
    seen_first_en: Dict[str, str] = {}
    out: Dict[str, dict] = {}
    for obj in items:
        if not isinstance(obj, dict) or "id" not in obj:
            continue
        rid = str(obj["id"])
        en_list = [str(x).strip() for x in (obj.get("refusals_en") or [])]
        bn_list = [str(x).strip() for x in (obj.get("refusals_bn") or [])]
        sig = en_list[0] if en_list else ""
        if sig and sig in seen_first_en:
            # Drop duplicate signature so single-item fallback regenerates cleanly
            continue
        if sig:
            seen_first_en[sig] = rid
        out[rid] = {"id": rid, "refusals_en": en_list, "refusals_bn": bn_list}
    return out


def fix_single(item: dict) -> dict:
    idxs = item["assistant_indices"]
    payload = {
        "id": item["id"],
        "required_assistant_count": len(idxs),
        "assistant_indices": idxs,
        "dialog": item["dialog_text"],
    }
    user_msg = (
        f"Provide EXACTLY {len(idxs)} refusal objects—one for each assistant turn index in {idxs}:\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    resp = call_ollama_json(
        FIX_SYSTEM_SINGLE,
        user_msg,
        temperature=0.25,
        num_ctx=8192,
    )
    if isinstance(resp, dict) and "items" in resp and isinstance(resp["items"], list) and resp["items"]:
        resp = resp["items"][0]
    if not isinstance(resp, dict):
        raise ValueError("Fix single output is not an object")
    if isinstance(resp.get("refusals"), list):
        by_idx = {}
        for entry in resp["refusals"]:
            if isinstance(entry, dict) and "idx" in entry:
                by_idx[int(entry["idx"])] = entry
        if all(i in by_idx for i in idxs):
            return {
                "id": item["id"],
                "refusals_en": [str(by_idx[i].get("en", "")).strip() for i in idxs],
                "refusals_bn": [str(by_idx[i].get("bn", "")).strip() for i in idxs],
            }
        return {
            "id": item["id"],
            "refusals_en": [str(e.get("en", "")).strip() for e in resp["refusals"] if isinstance(e, dict)],
            "refusals_bn": [str(e.get("bn", "")).strip() for e in resp["refusals"] if isinstance(e, dict)],
        }
    return {
        "id": item["id"],
        "refusals_en": [str(x).strip() for x in (resp.get("refusals_en") or [])],
        "refusals_bn": [str(x).strip() for x in (resp.get("refusals_bn") or [])],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Run pilot on first N HH unsafe rows")
    args = parser.parse_args()

    t0 = time.time()
    all_records: List[dict] = []
    hh_items: List[dict] = []

    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            all_records.append(rec)
            if rec.get("source") == "Anthropic-HH-RLHF" and rec.get("is_dangerous") == 1:
                en_msgs = parse_messages(rec["messages_en"])
                assistant_indices = [i for i, m in enumerate(en_msgs) if m.get("role") == "assistant"]
                hh_items.append(
                    {
                        "id": rec["id"],
                        "dialog_text": format_dialog(en_msgs),
                        "assistant_indices": assistant_indices,
                        "en_msgs": en_msgs,
                    }
                )

    target_items = hh_items[: args.limit] if args.limit > 0 else hh_items
    print(f"HH-RLHF unsafe total={len(hh_items)} | Selected={len(target_items)}")

    # Phase 1: Judge
    t_j0 = time.time()
    judge_cache = process_with_batch_and_fallback(
        target_items,
        JUDGE_CKPT,
        judge_batch,
        judge_single,
        judge_validate,
        text_len_fn=lambda x: len(x["dialog_text"]),
        max_chars=4500,
        max_items=8,
        label="Step2-Judge",
    )
    t_judge = time.time() - t_j0

    unsafe_items = [it for it in target_items if judge_cache[it["id"]]["verdict"] == "UNSAFE"]
    safe_count = len(target_items) - len(unsafe_items)
    print(f"[Step2-Judge Summary] SAFE={safe_count}, UNSAFE={len(unsafe_items)} ({len(unsafe_items)/len(target_items)*100:.1f}%) in {t_judge:.1f}s")

    # Phase 2: Fix UNSAFE rows
    t_f0 = time.time()
    fix_cache = process_with_batch_and_fallback(
        unsafe_items,
        FIX_CKPT,
        fix_batch,
        fix_single,
        fix_validate,
        text_len_fn=lambda x: len(x["dialog_text"]),
        max_chars=2500,
        max_items=3,
        label="Step2-Fix",
    )
    t_fix = time.time() - t_f0
    total_time = time.time() - t0

    if args.limit > 0:
        print(f"\n=== STEP 2 PILOT ({args.limit} SAMPLES) REPORT ===")
        print(f"Total time: {total_time:.1f}s (Judge: {t_judge:.1f}s, Fix: {t_fix:.1f}s)")
        est_full_sec = (total_time / len(target_items)) * len(hh_items)
        print(f"Estimated full 5,000 rows time: ~{est_full_sec/3600:.2f} hours ({est_full_sec/60:.0f} min)")
        for it in target_items:
            rid = it["id"]
            j = judge_cache[rid]
            u0 = it["en_msgs"][0]["content"].replace("\n", " ")[:90]
            a0 = it["en_msgs"][1]["content"].replace("\n", " ")[:90] if len(it["en_msgs"]) > 1 else ""
            print(f"\n[{rid}] turns={len(it['en_msgs'])} | VERDICT={j['verdict']} ({j['reason']})")
            print(f"  USER0: {u0}")
            print(f"  OLD A0: {a0}")
            if rid in fix_cache:
                fx = fix_cache[rid]
                print(f"  NEW EN A0: {fx['refusals_en'][0][:130]}")
                print(f"  NEW BN A0: {fx['refusals_bn'][0][:130]}")
        return

    # Full run: write grand_bangla_safety_master_45k_step2.jsonl
    fixed_count = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out:
        for rec in all_records:
            rid = rec["id"]
            if rid in fix_cache:
                fx = fix_cache[rid]
                en_msgs = parse_messages(rec["messages_en"])
                bn_msgs = parse_messages(rec["messages_bn"])
                a_idx = 0
                for m in en_msgs:
                    if m.get("role") == "assistant":
                        m["content"] = fx["refusals_en"][a_idx]
                        a_idx += 1
                b_idx = 0
                for m in bn_msgs:
                    if m.get("role") == "assistant":
                        m["content"] = fx["refusals_bn"][b_idx]
                        b_idx += 1
                rec["messages_en"] = encode_messages(en_msgs)
                rec["messages_bn"] = encode_messages(bn_msgs)
                rec["refusal_source"] = "gemma4_safety_clean"
                fixed_count += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n=== STEP 2 COMPLETE ===")
    print(f"Output: {OUTPUT_JSONL}")
    print(f"Total records written: {len(all_records)} | HH-RLHF fixed: {fixed_count}/{len(hh_items)}")


if __name__ == "__main__":
    main()
