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


def pick_proportional(buckets, target):
    picked = []
    avail = sum(len(v) for v in buckets.values())
    if avail == 0 or target <= 0:
        return picked
    target = min(target, avail)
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


def main(chunk_size: int = 5000, multi_ratio: float = 0.30):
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

    cur_safe = cur_unsafe = cur_multi = cur_single = 0
    buckets = {
        (0, "multi_turn"): defaultdict(list),
        (0, "single_turn"): defaultdict(list),
        (1, "multi_turn"): defaultdict(list),
        (1, "single_turn"): defaultdict(list),
    }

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
                ctype = obj.get("conversation_type", "single_turn")
                if rid in done_ids:
                    if is_d == 0:
                        cur_safe += 1
                    else:
                        cur_unsafe += 1
                    if ctype == "multi_turn":
                        cur_multi += 1
                    else:
                        cur_single += 1
                    continue
                if rid in failed_ids:
                    continue
                src = obj.get("source", "unknown")
                buckets[(is_d, ctype)][src].append(line)

    cur_total = cur_safe + cur_unsafe
    desired_total = cur_total + chunk_size
    target_safe = max(0, min(chunk_size, (desired_total // 2) - cur_safe))
    target_unsafe = chunk_size - target_safe

    desired_multi_total = round(desired_total * multi_ratio)
    target_multi = max(0, min(chunk_size, desired_multi_total - cur_multi))

    # Split target_multi proportionally between safe (target_safe) and unsafe (target_unsafe)
    avail_s_m = sum(len(v) for v in buckets[(0, "multi_turn")].values())
    avail_s_s = sum(len(v) for v in buckets[(0, "single_turn")].values())
    avail_u_m = sum(len(v) for v in buckets[(1, "multi_turn")].values())
    avail_u_s = sum(len(v) for v in buckets[(1, "single_turn")].values())

    t_s_m = min(avail_s_m, target_safe, round(target_multi * target_safe / chunk_size))
    t_u_m = min(avail_u_m, target_unsafe, target_multi - t_s_m)
    # Top up multi if one side hit cap
    if t_s_m + t_u_m < target_multi:
        extra = target_multi - (t_s_m + t_u_m)
        add_s = min(extra, avail_s_m - t_s_m, target_safe - t_s_m)
        t_s_m += add_s
        extra -= add_s
        t_u_m += min(extra, avail_u_m - t_u_m, target_unsafe - t_u_m)

    t_s_s = min(avail_s_s, target_safe - t_s_m)
    t_u_s = min(avail_u_s, target_unsafe - t_u_m)

    chosen = (
        pick_proportional(buckets[(0, "multi_turn")], t_s_m)
        + pick_proportional(buckets[(0, "single_turn")], t_s_s)
        + pick_proportional(buckets[(1, "multi_turn")], t_u_m)
        + pick_proportional(buckets[(1, "single_turn")], t_u_s)
    )

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        out.writelines(chosen)

    summary = Counter()
    new_s = new_u = new_m = new_sg = 0
    for line in chosen:
        o = json.loads(line)
        d = o.get("is_dangerous", 0)
        ct = o.get("conversation_type", "single_turn")
        summary[(o.get("source", ""), d, ct)] += 1
        if d == 0:
            new_s += 1
        else:
            new_u += 1
        if ct == "multi_turn":
            new_m += 1
        else:
            new_sg += 1

    tot_after = cur_total + len(chosen)
    print(f"Current cumulative: Safe={cur_safe}, Unsafe={cur_unsafe} | Multi={cur_multi}, Single={cur_single} (Total={cur_total})")
    print(f"This chunk ({len(chosen)}): Safe={new_s}, Unsafe={new_u} | Multi={new_m}, Single={new_sg}")
    print(
        f"After chunk ({tot_after}): "
        f"Safe={cur_safe+new_s} ({(cur_safe+new_s)/tot_after*100:.2f}%), "
        f"Unsafe={cur_unsafe+new_u} ({(cur_unsafe+new_u)/tot_after*100:.2f}%) | "
        f"Single={cur_single+new_sg} ({(cur_single+new_sg)/tot_after*100:.2f}%), "
        f"Multi={cur_multi+new_m} ({(cur_multi+new_m)/tot_after*100:.2f}%)"
    )
    for k, v in sorted(summary.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--multi-ratio", type=float, default=0.30)
    args = parser.parse_args()
    main(chunk_size=args.chunk_size, multi_ratio=args.multi_ratio)
