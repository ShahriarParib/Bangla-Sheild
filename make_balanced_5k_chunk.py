import argparse
import json
import os
from collections import Counter, defaultdict

BASE_DIR = r"d:\Dataset Creation"
STEP2B_PATH = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2b.jsonl")
BANGLA_INSTRUCT_PATH = os.path.join(BASE_DIR, "checkpoints", "bangla_instruct_safe_13k.jsonl")
OUT_PATH = os.path.join(BASE_DIR, "checkpoints", "step3_balanced_5k.jsonl")
CACHE_FILES = [
    os.path.join(BASE_DIR, "checkpoints", "step3_en_cache.jsonl"),
    os.path.join(BASE_DIR, "checkpoints", "step3_bad_cache.jsonl"),
]
FAILED_FILES = [
    os.path.join(BASE_DIR, "checkpoints", "step3_en_cache.jsonl.failed.jsonl"),
    os.path.join(BASE_DIR, "checkpoints", "step3_bad_cache.jsonl.failed.jsonl"),
]


def main(chunk_size: int = 5000, cumulative_balance: bool = True):
    done_ids = set()
    for path in CACHE_FILES:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done_ids.add(json.loads(line)["id"])

    failed_ids = set()
    for path in FAILED_FILES:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        failed_ids.add(json.loads(line)["id"])

    cur_safe = 0
    cur_unsafe = 0
    safe_buckets = defaultdict(list)
    unsafe_buckets = defaultdict(list)

    for in_path in (STEP2B_PATH, BANGLA_INSTRUCT_PATH):
        if not os.path.exists(in_path):
            continue
        with open(in_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                rid = obj["id"]
                is_d = obj.get("is_dangerous", 0)
                if rid in done_ids:
                    if is_d == 0:
                        cur_safe += 1
                    else:
                        cur_unsafe += 1
                    continue
                if rid in failed_ids:
                    continue
                src = obj.get("source", "unknown")
                if is_d == 0:
                    safe_buckets[src].append(line)
                else:
                    unsafe_buckets[src].append(line)

    total_safe = sum(len(v) for v in safe_buckets.values())
    total_unsafe = sum(len(v) for v in unsafe_buckets.values())

    if cumulative_balance:
        desired_total = cur_safe + cur_unsafe + chunk_size
        desired_safe_total = desired_total // 2
        target_safe = max(0, min(chunk_size, total_safe, desired_safe_total - cur_safe))
    else:
        target_safe = min(chunk_size // 2, total_safe)
    target_unsafe = min(chunk_size - target_safe, total_unsafe)

    def pick_proportional(buckets, target):
        picked = []
        avail = sum(len(v) for v in buckets.values())
        if avail == 0 or target == 0:
            return picked
        for src in sorted(buckets.keys()):
            rows = buckets[src]
            quota = round(target * len(rows) / avail)
            picked.extend(rows[:quota])
        if len(picked) < target:
            used = set(picked)
            for src in sorted(buckets.keys()):
                for r in buckets[src]:
                    if r not in used:
                        picked.append(r)
                        used.add(r)
                        if len(picked) == target:
                            return picked
        elif len(picked) > target:
            picked = picked[:target]
        return picked

    chosen = pick_proportional(safe_buckets, target_safe) + pick_proportional(unsafe_buckets, target_unsafe)

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        out.writelines(chosen)

    summary = Counter()
    for line in chosen:
        o = json.loads(line)
        summary[(o.get("source", ""), o.get("is_dangerous", -1))] += 1

    print(f"Current cumulative: Safe={cur_safe}, Unsafe={cur_unsafe} (Total={cur_safe + cur_unsafe})")
    print(f"Saved {len(chosen)} rows to {OUT_PATH} -> Safe={target_safe}, Unsafe={target_unsafe}")
    print(f"After this chunk cumulative: Safe={cur_safe + target_safe}, Unsafe={cur_unsafe + target_unsafe} (Total={cur_safe + cur_unsafe + len(chosen)})")
    for k, v in sorted(summary.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--per-chunk-5050", action="store_true", help="Use 50:50 within chunk instead of cumulative balance")
    args = parser.parse_args()
    main(chunk_size=args.chunk_size, cumulative_balance=not args.per_chunk_5050)
