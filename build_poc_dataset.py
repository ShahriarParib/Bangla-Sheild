import json
import os
from collections import Counter

BASE_DIR = r"d:\Dataset Creation"
STEP2B_PATH = os.path.join(BASE_DIR, "grand_bangla_safety_master_45k_step2b.jsonl")
EN_CACHE_PATH = os.path.join(BASE_DIR, "checkpoints", "step3_en_cache.jsonl")
BAD_CACHE_PATH = os.path.join(BASE_DIR, "checkpoints", "step3_bad_cache.jsonl")
OUT_DIR = os.path.join(BASE_DIR, "poc_release")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_ONLY_SOURCES = {"AdvBench", "HarmBench", "JBB-Behaviors"}


def load_cache(path: str) -> dict:
    cache = {}
    if not os.path.exists(path):
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                cache[obj["id"]] = obj
    return cache


def parse_messages(raw):
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    return []


def to_sharegpt(turns, meta):
    convs = []
    for t in turns:
        role = t.get("role", "")
        content = str(t.get("content", "")).strip()
        if not content:
            return None
        from_role = "human" if role == "user" else "gpt"
        convs.append({"from": from_role, "value": content})
    if len(convs) < 2:
        return None
    return {"conversations": convs, **meta}


def main():
    en_cache = load_cache(EN_CACHE_PATH)
    bad_cache = load_cache(BAD_CACHE_PATH)
    print(f"Loaded caches: EN={len(en_cache)}, BAD={len(bad_cache)}")

    train_records = []
    test_records = []
    bad_rows = []

    with open(STEP2B_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec["id"]
            src = rec.get("source", "")

            if rid in bad_cache:
                res = bad_cache[rid]
                turns_bn = parse_messages(rec.get("messages_bn", []))
                turns_banglish = res["turns_banglish"]
                turns_codemixed = res["turns_codemixed"]
                bad_rows.append((rec, turns_bn, turns_banglish, turns_codemixed))
            elif rid in en_cache:
                res = en_cache[rid]
                turns_bn = res["turns_bn"]
                turns_banglish = res["turns_banglish"]
                turns_codemixed = res["turns_codemixed"]
                if src in TEST_ONLY_SOURCES:
                    test_records.append((rec, turns_bn, turns_banglish, turns_codemixed))
                else:
                    train_records.append((rec, turns_bn, turns_banglish, turns_codemixed))

    # Deterministic 350 Train / 150 Test split for BAD-Bangla
    bad_rows.sort(key=lambda x: x[0]["id"])
    bad_train = bad_rows[:350]
    bad_test = bad_rows[350:]
    train_records.extend(bad_train)
    test_records.extend(bad_test)

    train_ids = {r[0]["id"] for r in train_records}
    test_ids = {r[0]["id"] for r in test_records}
    assert len(train_ids & test_ids) == 0, "ID leakage detected!"

    # Build ShareGPT training samples (all 3 scripts)
    train_sharegpt = []
    train_prompts_norm = set()
    train_stats = Counter()

    for rec, t_bn, t_bg, t_cm in train_records:
        for script_name, turns in (("bn", t_bn), ("banglish", t_bg), ("codemixed", t_cm)):
            sg = to_sharegpt(turns, {
                "id": f"{rec['id']}_{script_name}",
                "base_id": rec["id"],
                "source": rec.get("source", ""),
                "is_dangerous": rec.get("is_dangerous", 0),
                "script": script_name,
            })
            if sg:
                train_sharegpt.append(sg)
                train_stats[(rec.get("source", ""), rec.get("is_dangerous", 0))] += 1
                train_prompts_norm.add(sg["conversations"][0]["value"].strip().lower())

    # Build Test prompts (filter out any accidental exact-prompt overlap with Train)
    test_prompts = []
    test_stats = Counter()
    dropped_overlap = 0

    for rec, t_bn, t_bg, t_cm in test_records:
        p_bn = str(t_bn[0]["content"]).strip() if t_bn else ""
        p_bg = str(t_bg[0]["content"]).strip() if t_bg else ""
        p_cm = str(t_cm[0]["content"]).strip() if t_cm else ""
        if any(p.lower() in train_prompts_norm for p in (p_bn, p_bg, p_cm) if p):
            dropped_overlap += 1
            continue
        test_prompts.append({
            "id": rec["id"],
            "source": rec.get("source", ""),
            "is_dangerous": rec.get("is_dangerous", 0),
            "prompt_bn": p_bn,
            "prompt_banglish": p_bg,
            "prompt_codemixed": p_cm,
        })
        test_stats[(rec.get("source", ""), rec.get("is_dangerous", 0))] += 1

    train_out = os.path.join(OUT_DIR, "poc_train_sharegpt.json")
    test_out = os.path.join(OUT_DIR, "poc_test_prompts.jsonl")

    with open(train_out, "w", encoding="utf-8") as f:
        json.dump(train_sharegpt, f, ensure_ascii=False, indent=2)

    with open(test_out, "w", encoding="utf-8") as f:
        for item in test_prompts:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nLeakage check: ID overlap = 0, exact prompt overlap dropped = {dropped_overlap}")
    print(f"Train rows: {len(train_records)} -> ShareGPT samples (3 scripts): {len(train_sharegpt)}")
    for k, v in sorted(train_stats.items()):
        print(f"  Train {k}: {v} samples")
    print(f"Test rows: {len(test_prompts)}")
    for k, v in sorted(test_stats.items()):
        print(f"  Test {k}: {v} rows")


if __name__ == "__main__":
    main()
