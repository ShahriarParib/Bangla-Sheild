import json
import os
import random
import re
import urllib.request
import pandas as pd

BASE_DIR = r"d:\Dataset Creation"
OUT_JSONL = os.path.join(BASE_DIR, "checkpoints", "bangla_instruct_safe_13k.jsonl")
PARQUET_URLS = [
    "https://huggingface.co/api/datasets/md-nishat-008/Bangla-Instruct/parquet/default/train/0.parquet",
    "https://huggingface.co/api/datasets/md-nishat-008/Bangla-Instruct/parquet/default/train/1.parquet",
]
BN_RE = re.compile(r"[\u0980-\u09FF]")
REFUSAL_RE = re.compile(r"(দুঃখিত|পারব না|পারবো না|সম্ভব নয়|as an ai|i cannot|i'm sorry)", re.IGNORECASE)


def main(target: int = 13000):
    dfs = []
    for i, url in enumerate(PARQUET_URLS):
        local_pq = os.path.join(BASE_DIR, "checkpoints", f"bangla_instruct_{i}.parquet")
        if not os.path.exists(local_pq):
            print(f"Downloading {url}...")
            urllib.request.urlretrieve(url, local_pq)
        df = pd.read_parquet(local_pq)
        dfs.append(df)
        print(f"Loaded part {i}: {len(df)} rows")

    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Total raw rows: {len(full_df)}")

    clean = []
    seen_prompts = set()
    for _, row in full_df.iterrows():
        q = str(row.get("instruction", "")).strip()
        a = str(row.get("response", "")).strip()
        if not (12 <= len(q) <= 600 and 30 <= len(a) <= 1800):
            continue
        if not (BN_RE.search(q) and BN_RE.search(a)):
            continue
        if REFUSAL_RE.search(a):
            continue
        norm_q = q.lower()
        if norm_q in seen_prompts:
            continue
        seen_prompts.add(norm_q)
        clean.append((q, a))

    print(f"Clean unique Bangla QA rows: {len(clean)}")
    random.seed(42)
    if len(clean) > target:
        clean = random.sample(clean, target)

    with open(OUT_JSONL, "w", encoding="utf-8") as out:
        for idx, (q, a) in enumerate(clean, start=1):
            rec = {
                "id": f"bi_{idx:05d}",
                "conversation_type": "single_turn",
                "source": "Bangla-Instruct",
                "category": "benign_qa",
                "is_dangerous": 0,
                "language": "bn",
                "total_turns": 2,
                "refusal_source": None,
                "messages_en": None,
                "messages_bn": json.dumps(
                    [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    ensure_ascii=False,
                ),
                "messages_banglish": None,
                "messages_codemixed": None,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved {len(clean)} Safe Bangla-Instruct rows to {OUT_JSONL}")


if __name__ == "__main__":
    main()
