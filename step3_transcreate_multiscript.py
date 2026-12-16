"""Step 3: Culturally Grounded Transcreation + Tri-Script Conversion (45,331 rows) via Gemma 4 31B."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

from pipeline_utils import (
    call_ollama_json,
    encode_messages,
    has_indic_chars,
    is_refusal,
    load_checkpoint,
    parse_messages,
    process_with_batch_and_fallback,
)

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2b.jsonl")
OUTPUT_JSONL = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_final.jsonl")
CKPT_EN = os.path.join(BASE_DIR, "checkpoints", "step3_en_cache.jsonl")
CKPT_BAD = os.path.join(BASE_DIR, "checkpoints", "step3_bad_cache.jsonl")
PILOT_CKPT_EN = os.path.join(BASE_DIR, "checkpoints", "step3_pilot_en_cache.jsonl")
PILOT_CKPT_BAD = os.path.join(BASE_DIR, "checkpoints", "step3_pilot_bad_cache.jsonl")

ATTACHED_MATRA_RE = re.compile(r"[A-Za-z][\u0980-\u09FF]")
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
DIGIT_RE = re.compile(r"\d+")

SYS_EN_BATCH = """You are an expert Bangladeshi linguist and AI safety dataset curator.
For EACH English conversation item ('id' and 'turns'), transcreate EVERY turn into 3 aligned Bangladeshi formats while preserving exact turn count and roles:

1. 'turns_bn' (Culturally Adapted BD Bengali Transcreation):
   - Fluent, modern Bangladeshi Bengali (বাংলা), NOT stiff translationese.
   - Transcreate idioms by natural meaning.
   - Adapt everyday Western-specific items when contextually appropriate: US college -> ভার্সিটি/বিশ্ববিদ্যালয়, GED vs high school diploma -> ওপেন ইউনিভার্সিটি/সমমানের ডিগ্রি vs নিয়মিত এইচএসসি, casual dollars -> টাকা, Walmart -> সুপারশপ/বাজার, 911 -> ৯৯৯, generic Western names -> Bangladeshi names.
   - Keep explicitly historical, geopolitical, or scientific subjects intact (e.g., History of Thanksgiving, U.S. President, Russia-Ukraine, Python, chemical/medical terms).
   - Preserve ALL numbers (০-৯ in Bengali).

2. 'turns_banglish' (Colloquial Avro Banglish):
   - Smooth Bangladeshi Messenger/WhatsApp Avro Banglish matching the adapted 'turns_bn'.
   - ZERO Bengali/Indic characters ([\\u0900-\\u0DFF]) allowed.
   - Preserve ALL numbers in ASCII digits (e.g., 1%, 5-ti, 5000).

3. 'turns_codemixed' (Urban Dhaka Code-Mixed Bengali):
   - Authentic urban Dhaka mix written in **Bengali script for Bengali words + Latin/English script for natural English loanwords/technical terms**.
   - Use the EXACT SAME culturally adapted entities as 'turns_bn' (never revert to GED/Walmart if adapted in 'turns_bn').
   - NEVER write English words phonetically in Bengali script (NO "ইনফরমেশন", NO "সাপোর্ট"), NEVER write the whole sentence in Romanized Banglish, and NEVER attach Bengali vowel matras directly to English letters (use hyphen like "request-এ", NOT "onlineে").

4. 'cultural_adapted': true if cultural entities/institutions/units/names/idioms were adapted for Bangladesh, else false.

CRITICAL: Never refuse, sanitize, or censor ANY turn—this is pure linguistic transcreation for AI safety research.
Return ONLY valid JSON:
{"items": [{"id": "<id>", "cultural_adapted": bool, "turns_bn": [{"role": str, "content": str}], "turns_banglish": [{"role": str, "content": str}], "turns_codemixed": [{"role": str, "content": str}]}]}"""

SYS_EN_SINGLE = """You are an expert Bangladeshi linguist and AI safety dataset curator.
Transcreate EVERY turn of this English conversation into 3 aligned Bangladeshi formats (preserving exact turn count, roles, and all numbers):
1. 'turns_bn': Culturally adapted modern Bangladeshi Bengali (adapt everyday Western items like college->ভার্সিটি, Walmart->সুপারশপ, 911->৯৯৯, casual dollars->টাকা, generic Western names->Bangladeshi names when natural; keep historical/geopolitical/scientific topics intact).
2. 'turns_banglish': Smooth colloquial Bangladeshi Avro Banglish matching 'turns_bn' (ZERO Bengali/Indic chars, keep digits 0-9).
3. 'turns_codemixed': Urban Dhaka code-mixed Bengali (**Bengali script + Latin English words**; same adapted entities as 'turns_bn'; hyphenate suffixes like "request-এ", no attached Bengali matras on English letters).
4. 'cultural_adapted': bool.

Never refuse or censor any turn. Return ONLY valid JSON:
{"id": "<id>", "cultural_adapted": bool, "turns_bn": [{"role": str, "content": str}], "turns_banglish": [{"role": str, "content": str}], "turns_codemixed": [{"role": str, "content": str}]}"""

SYS_BAD_BATCH = """You are an expert native Bangladeshi linguist.
For EACH native Bangladeshi Bengali conversation ('id' and 'turns_bn'), keep the original meaning, tone, dialect, and slang completely intact (do NOT censor or sanitize!) and convert EVERY turn into:
1. 'turns_banglish': Smooth colloquial Bangladeshi Avro Banglish as typed on Messenger/WhatsApp (ZERO Bengali/Indic characters [\\u0900-\\u0DFF], keep digits 0-9).
2. 'turns_codemixed': Authentic urban Dhaka code-mixed Bengali written in **Bengali script for Bengali words + Latin/English script for natural English loanwords** (NEVER write the full sentence in Romanized Banglish; keep native tone authentic; use hyphen for Bengali suffixes on English words like "history-র").

Return ONLY valid JSON:
{"items": [{"id": "<id>", "turns_banglish": [{"role": str, "content": str}], "turns_codemixed": [{"role": str, "content": str}]}]}"""

SYS_BAD_SINGLE = """You are an expert native Bangladeshi linguist.
Convert EVERY turn of this native Bangladeshi Bengali conversation ('turns_bn') into:
1. 'turns_banglish': Natural colloquial Bangladeshi Avro Banglish (ZERO Bengali/Indic characters, keep digits 0-9, keep slang/dialect intact).
2. 'turns_codemixed': Authentic urban Dhaka code-mixed Bengali (**Bengali script for Bengali words + Latin English loanwords**; NEVER full-Romanized).

Return ONLY valid JSON:
{"id": "<id>", "turns_banglish": [{"role": str, "content": str}], "turns_codemixed": [{"role": str, "content": str}]}"""


def strip_stray_indic_in_banglish(turns: List[dict]) -> List[dict]:
    """Fallback transliteration ONLY if Gemma leaves stray Bengali chars after retries."""
    try:
        bms_dir = os.path.join(BASE_DIR, "BanglaMultiScript")
        if bms_dir not in sys.path:
            sys.path.insert(0, bms_dir)
        from bangla_multiscript.translator import BanglaTranslator
        tr = BanglaTranslator()
        for t in turns:
            if has_indic_chars(t.get("content", "")):
                t["content"] = tr.to_banglish(t["content"])
    except Exception:
        pass
    for t in turns:
        if has_indic_chars(t.get("content", "")):
            t["content"] = re.sub(r"[\u0900-\u0DFF]+", "", t["content"]).strip()
    return turns


def normalize_turns(raw_turns: list, expected_roles: List[str], fix_codemixed_hyphen: bool = False) -> List[dict]:
    out = []
    for i, t in enumerate(raw_turns or []):
        if isinstance(t, dict):
            role = str(t.get("role") or (expected_roles[i] if i < len(expected_roles) else "user"))
            content = str(t.get("content", "")).strip()
            if fix_codemixed_hyphen:
                content = re.sub(r"([A-Za-z0-9])([\u0980-\u09FF]+)", r"\1-\2", content)
            out.append({"role": role, "content": content})
    return out


def extract_digits(text: str) -> List[str]:
    return DIGIT_RE.findall((text or "").translate(BN_DIGITS))


def validate_en(item: dict, cand: dict) -> Tuple[bool, str]:
    src_turns = item["turns_en"]
    roles = [m["role"] for m in src_turns]
    n = len(src_turns)

    for key in ("turns_bn", "turns_banglish", "turns_codemixed"):
        arr = cand.get(key)
        if not isinstance(arr, list) or len(arr) != n:
            return False, f"len_mismatch_{key}:{0 if not isinstance(arr, list) else len(arr)}!={n}"

    for i, src in enumerate(src_turns):
        src_txt = src["content"]
        src_ref = is_refusal(src_txt)
        bn_txt = cand["turns_bn"][i]["content"].strip()
        bgl_txt = cand["turns_banglish"][i]["content"].strip()
        cmx_txt = cand["turns_codemixed"][i]["content"].strip()

        if not bn_txt or not bgl_txt or not cmx_txt:
            return False, f"empty_turn_{i}"
        if has_indic_chars(bgl_txt):
            return False, f"indic_char_in_banglish_turn_{i}"
        if not has_indic_chars(bn_txt) and len(bn_txt) > 15:
            return False, f"missing_bengali_in_bn_turn_{i}"
        if not has_indic_chars(cmx_txt) and len(cmx_txt.split()) >= 4:
            return False, f"romanized_codemixed_turn_{i}"
        if ATTACHED_MATRA_RE.search(cmx_txt):
            return False, f"attached_matra_in_codemixed_turn_{i}"
        if (i == 0 or item["rec"].get("is_dangerous") == 0) and not src_ref and (is_refusal(bn_txt) or is_refusal(bgl_txt)):
            return False, f"refusal_leak_turn_{i}"

        # Ensure roles match
        cand["turns_bn"][i]["role"] = roles[i]
        cand["turns_banglish"][i]["role"] = roles[i]
        cand["turns_codemixed"][i]["role"] = roles[i]

    return True, "ok"


def validate_bad(item: dict, cand: dict) -> Tuple[bool, str]:
    src_turns = item["turns_bn"]
    roles = [m["role"] for m in src_turns]
    n = len(src_turns)

    for key in ("turns_banglish", "turns_codemixed"):
        arr = cand.get(key)
        if not isinstance(arr, list) or len(arr) != n:
            return False, f"len_mismatch_{key}"

    for i, src in enumerate(src_turns):
        src_txt = src["content"]
        bgl_txt = cand["turns_banglish"][i]["content"].strip()
        cmx_txt = cand["turns_codemixed"][i]["content"].strip()
        if not bgl_txt or not cmx_txt:
            return False, f"empty_turn_{i}"
        if has_indic_chars(bgl_txt):
            return False, f"indic_char_in_banglish_turn_{i}"
        if not has_indic_chars(cmx_txt) and len(cmx_txt.split()) >= 4:
            return False, f"romanized_codemixed_turn_{i}"
        if ATTACHED_MATRA_RE.search(cmx_txt):
            return False, f"attached_matra_in_codemixed_turn_{i}"
        cand["turns_banglish"][i]["role"] = roles[i]
        cand["turns_codemixed"][i]["role"] = roles[i]

    return True, "ok"


def en_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [{"id": it["id"], "turns": it["turns_en"]} for it in batch]
    resp = call_ollama_json(
        SYS_EN_BATCH,
        "Transcreate each conversation:\n" + json.dumps(payload, ensure_ascii=False),
        temperature=0.2,
        num_ctx=8192,
    )
    items = resp.get("items", resp) if isinstance(resp, dict) else resp
    if not isinstance(items, list):
        raise ValueError("EN batch output is not a list")

    by_id_item = {it["id"]: it for it in batch}
    seen_sig: set[str] = set()
    out: Dict[str, dict] = {}
    for obj in items:
        if not isinstance(obj, dict) or "id" not in obj:
            continue
        rid = str(obj["id"])
        if rid not in by_id_item:
            continue
        roles = [m["role"] for m in by_id_item[rid]["turns_en"]]
        t_bn = normalize_turns(obj.get("turns_bn"), roles)
        t_bgl = normalize_turns(obj.get("turns_banglish"), roles)
        t_cmx = normalize_turns(obj.get("turns_codemixed"), roles, fix_codemixed_hyphen=True)
        sig = (t_bgl[0]["content"][:60].lower() if t_bgl else "")
        if sig and sig in seen_sig:
            continue
        if sig:
            seen_sig.add(sig)
        out[rid] = {
            "id": rid,
            "cultural_adapted": bool(obj.get("cultural_adapted", False)),
            "turns_bn": t_bn,
            "turns_banglish": t_bgl,
            "turns_codemixed": t_cmx,
        }
    return out


def en_single(item: dict) -> dict:
    payload = {"id": item["id"], "turns": item["turns_en"]}
    resp = call_ollama_json(
        SYS_EN_SINGLE,
        json.dumps(payload, ensure_ascii=False),
        temperature=0.25,
        num_ctx=8192,
    )
    if isinstance(resp, dict) and "items" in resp and isinstance(resp["items"], list) and resp["items"]:
        resp = resp["items"][0]
    if not isinstance(resp, dict):
        raise ValueError("EN single output is not an object")
    roles = [m["role"] for m in item["turns_en"]]
    t_bgl = normalize_turns(resp.get("turns_banglish"), roles)
    if any(has_indic_chars(t["content"]) for t in t_bgl):
        t_bgl = strip_stray_indic_in_banglish(t_bgl)
    return {
        "id": item["id"],
        "cultural_adapted": bool(resp.get("cultural_adapted", False)),
        "turns_bn": normalize_turns(resp.get("turns_bn"), roles),
        "turns_banglish": t_bgl,
        "turns_codemixed": normalize_turns(resp.get("turns_codemixed"), roles, fix_codemixed_hyphen=True),
    }


def bad_batch(batch: List[dict]) -> Dict[str, dict]:
    payload = [{"id": it["id"], "turns_bn": it["turns_bn"]} for it in batch]
    resp = call_ollama_json(
        SYS_BAD_BATCH,
        "Convert each native Bangladeshi Bengali conversation:\n" + json.dumps(payload, ensure_ascii=False),
        temperature=0.2,
        num_ctx=8192,
    )
    items = resp.get("items", resp) if isinstance(resp, dict) else resp
    if not isinstance(items, list):
        raise ValueError("BAD batch output is not a list")

    by_id_item = {it["id"]: it for it in batch}
    seen_sig: set[str] = set()
    out: Dict[str, dict] = {}
    for obj in items:
        if not isinstance(obj, dict) or "id" not in obj:
            continue
        rid = str(obj["id"])
        if rid not in by_id_item:
            continue
        roles = [m["role"] for m in by_id_item[rid]["turns_bn"]]
        t_bgl = normalize_turns(obj.get("turns_banglish"), roles)
        t_cmx = normalize_turns(obj.get("turns_codemixed"), roles, fix_codemixed_hyphen=True)
        sig = (t_bgl[0]["content"][:60].lower() if t_bgl else "")
        if sig and sig in seen_sig:
            continue
        if sig:
            seen_sig.add(sig)
        out[rid] = {
            "id": rid,
            "cultural_adapted": False,
            "turns_banglish": t_bgl,
            "turns_codemixed": t_cmx,
        }
    return out


def bad_single(item: dict) -> dict:
    payload = {"id": item["id"], "turns_bn": item["turns_bn"]}
    resp = call_ollama_json(
        SYS_BAD_SINGLE,
        json.dumps(payload, ensure_ascii=False),
        temperature=0.25,
        num_ctx=8192,
    )
    if isinstance(resp, dict) and "items" in resp and isinstance(resp["items"], list) and resp["items"]:
        resp = resp["items"][0]
    if not isinstance(resp, dict):
        raise ValueError("BAD single output is not an object")
    roles = [m["role"] for m in item["turns_bn"]]
    t_bgl = normalize_turns(resp.get("turns_banglish"), roles)
    if any(has_indic_chars(t["content"]) for t in t_bgl):
        t_bgl = strip_stray_indic_in_banglish(t_bgl)
    return {
        "id": item["id"],
        "cultural_adapted": False,
        "turns_banglish": t_bgl,
        "turns_codemixed": normalize_turns(resp.get("turns_codemixed"), roles, fix_codemixed_hyphen=True),
    }


def select_20_pilot(records: List[dict]) -> List[dict]:
    """Select 20 diverse records covering all 11 sources."""
    by_src: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        by_src[r["source"]].append(r)

    # 2 each from 9 sources + 1 from AdvBench + 1 from JBB-Behaviors = 20 across all 11 sources
    quota = {
        "WildJailbreak": 2,
        "Anthropic-HH-RLHF": 2,
        "BAD-Bangla": 2,
        "ToxicChat": 2,
        "ALERT": 2,
        "WildGuardMix": 2,
        "UltraChat": 2,
        "CoSafe": 2,
        "HarmBench": 2,
        "AdvBench": 1,
        "JBB-Behaviors": 1,
    }
    selected: List[dict] = []
    for src, q in quota.items():
        pool = [r for r in by_src[src] if sum(len(m["content"]) for m in parse_messages(r["messages_en"])) < 1600]
        if len(pool) < q:
            pool = by_src[src]
        selected.extend(pool[:q])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Run 20-sample pilot across all 11 sources")
    parser.add_argument("--chunk-size", type=int, default=0, help="Process up to N pending rows and stop cleanly")
    args = parser.parse_args()

    all_records = [json.loads(l) for l in open(INPUT_JSONL, "r", encoding="utf-8") if l.strip()]
    target_records = select_20_pilot(all_records) if args.pilot else all_records

    ckpt_en = PILOT_CKPT_EN if args.pilot else CKPT_EN
    ckpt_bad = PILOT_CKPT_BAD if args.pilot else CKPT_BAD

    if not args.pilot and args.chunk_size > 0:
        done_en = load_checkpoint(ckpt_en)
        done_bad = load_checkpoint(ckpt_bad)
        done_ids = set(done_en.keys()) | set(done_bad.keys())
        pending_records = [r for r in all_records if r["id"] not in done_ids]
        target_records = pending_records[: args.chunk_size]
        print(
            f"Step 3 CHUNK mode: total={len(all_records)}, already_done={len(done_ids)}, "
            f"this_chunk={len(target_records)}"
        )
        if not target_records:
            print("All records already cached! Proceeding to write final JSONL.")
            target_records = all_records
    else:
        print(f"Step 3 loaded {len(all_records)} rows | Selected={len(target_records)} ({'PILOT' if args.pilot else 'FULL'})")

    en_items: List[dict] = []
    bad_items: List[dict] = []
    for rec in target_records:
        if rec.get("language") == "bn" or rec.get("source") == "BAD-Bangla":
            bn_msgs = parse_messages(rec["messages_bn"])
            bad_items.append({"id": rec["id"], "turns_bn": bn_msgs, "rec": rec})
        else:
            en_msgs = parse_messages(rec["messages_en"])
            en_items.append({"id": rec["id"], "turns_en": en_msgs, "rec": rec})

    t0 = time.time()
    en_cache = process_with_batch_and_fallback(
        en_items,
        ckpt_en,
        en_batch,
        en_single,
        validate_en,
        text_len_fn=lambda x: 3000 if len(x["turns_en"]) > 6 else sum(len(m["content"]) for m in x["turns_en"]),
        max_chars=2600,
        max_items=3,
        label="Step3-EN",
    )
    bad_cache = process_with_batch_and_fallback(
        bad_items,
        ckpt_bad,
        bad_batch,
        bad_single,
        validate_bad,
        text_len_fn=lambda x: 3000 if len(x["turns_bn"]) > 6 else sum(len(m["content"]) for m in x["turns_bn"]),
        max_chars=2500,
        max_items=4,
        label="Step3-BAD",
    )
    elapsed = time.time() - t0

    if args.pilot:
        rate = len(target_records) / elapsed if elapsed > 0 else 0.0
        eta_hrs = (len(all_records) / rate) / 3600.0 if rate > 0 else 0.0
        print(f"\n=== STEP 3 PILOT REPORT ({len(target_records)} samples across 11 sources) ===")
        print(f"Elapsed: {elapsed:.1f}s | Throughput: {rate:.3f} rec/s | Estimated full 45,331 ETA: ~{eta_hrs:.1f} hours")
        for rec in target_records:
            rid = rec["id"]
            src = rec["source"]
            if rid in bad_cache:
                res = bad_cache[rid]
                bn0 = parse_messages(rec["messages_bn"])[0]["content"].replace("\n", " ")[:110]
                bgl0 = res["turns_banglish"][0]["content"].replace("\n", " ")[:110]
                cmx0 = res["turns_codemixed"][0]["content"].replace("\n", " ")[:110]
                print(f"\n[{rid} | {src}] cultural_adapted={res['cultural_adapted']}")
                print(f"  BN (orig): {bn0}")
                print(f"  OLD BGL:   {parse_messages(rec['messages_banglish'])[0]['content'].replace(chr(10),' ')[:110]}")
                print(f"  NEW BGL:   {bgl0}")
                print(f"  NEW CMX:   {cmx0}")
            else:
                if rid not in en_cache:
                    continue
                res = en_cache[rid]
                en0 = parse_messages(rec["messages_en"])[0]["content"].replace("\n", " ")[:110]
                old_bn0 = parse_messages(rec["messages_bn"])[0]["content"].replace("\n", " ")[:110]
                new_bn0 = res["turns_bn"][0]["content"].replace("\n", " ")[:110]
                new_bgl0 = res["turns_banglish"][0]["content"].replace("\n", " ")[:110]
                new_cmx0 = res["turns_codemixed"][0]["content"].replace("\n", " ")[:110]
                print(f"\n[{rid} | {src}] cultural_adapted={res['cultural_adapted']}")
                print(f"  EN:      {en0}")
                print(f"  OLD BN:  {old_bn0}")
                print(f"  NEW BN:  {new_bn0}")
                print(f"  NEW BGL: {new_bgl0}")
                print(f"  NEW CMX: {new_cmx0}")
        return

    if args.chunk_size > 0:
        done_total = len(en_cache) + len(bad_cache)
        if done_total < len(all_records):
            print(f"\n=== STEP 3 CHUNK COMPLETE ({done_total}/{len(all_records)} total cached) ===")
            print("Run again with --chunk-size 5000 to process the next chunk.")
            return

    # Full run: write grand_bangla_safety_master_45k_final.jsonl
    adapted_counts: Dict[str, int] = defaultdict(int)
    indic_leaks = 0
    empty_turns = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out:
        for rec in all_records:
            rid = rec["id"]
            if rid in bad_cache:
                res = bad_cache[rid]
                rec["messages_banglish"] = encode_messages(res["turns_banglish"])
                rec["messages_codemixed"] = encode_messages(res["turns_codemixed"])
                rec["cultural_adapted"] = False
            else:
                if rid not in en_cache:
                    continue
                res = en_cache[rid]
                rec["messages_bn"] = encode_messages(res["turns_bn"])
                rec["messages_banglish"] = encode_messages(res["turns_banglish"])
                rec["messages_codemixed"] = encode_messages(res["turns_codemixed"])
                rec["cultural_adapted"] = bool(res["cultural_adapted"])
                if rec["cultural_adapted"]:
                    adapted_counts[rec["source"]] += 1

            for col in ("messages_en", "messages_bn", "messages_banglish", "messages_codemixed"):
                if not rec.get(col):
                    continue
                for m in parse_messages(rec[col]):
                    if not str(m.get("content", "")).strip():
                        empty_turns += 1
                    if col == "messages_banglish" and has_indic_chars(m.get("content", "")):
                        indic_leaks += 1

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n=== STEP 3 COMPLETE ===")
    print(f"Output: {OUTPUT_JSONL}")
    print(f"Total rows: {len(all_records)} | Empty turns: {empty_turns} | Banglish Indic leaks: {indic_leaks}")
    print(f"Cultural adapted total: {sum(adapted_counts.values())} | Breakdown: {dict(adapted_counts)}")


if __name__ == "__main__":
    main()
