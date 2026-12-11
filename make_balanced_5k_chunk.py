import json
import os
from collections import Counter, defaultdict

BASE_DIR = r"d:\Dataset Creation"
STEP2B_PATH = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2b.jsonl")
OUT_PATH = os.path.join(BASE_DIR, "checkpoints", "step3_balanced_5k.jsonl")
CACHE_FILES = [
    os.path.join(BASE_DIR, "checkpoints", "step3_en_cache.jsonl"),
    os.path.join(BASE_DIR, "checkpoints", "step3_bad_cache.jsonl"),
    os.path.join(BASE_DIR, "checkpoints", "step3_en_cache.jsonl.failed.jsonl"),
    os.path.join(BASE_DIR, "checkpoints", "step3_bad_cache.jsonl.failed.jsonl"),
]


def main(chunk_size: int = 5000):
    done_ids = set()
    for path in CACHE_FILES:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done_ids.add(json.loads(line)["id"])

    safe_buckets = defaultdict(list)
    unsafe_buckets = defaultdict(list)

    with open(STEP2B_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj["id"] in done_ids:
                continue
            src = obj.get("source", "unknown")
            if obj.get("is_dangerous", 0) == 0:
                safe_buckets[src].append(line)
            else:
                unsafe_buckets[src].append(line)

    total_safe = sum(len(v) for v in safe_buckets.values())
    total_unsafe = sum(len(v) for v in unsafe_buckets.values())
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
        # Adjust exact count if rounding differed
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

    print(f"Saved {len(chosen)} balanced rows to {OUT_PATH}")
    print(f"Safe={target_safe}, Unsafe={target_unsafe}")
    for k, v in sorted(summary.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
