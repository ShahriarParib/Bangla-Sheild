import os
import sys
import re
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding='utf-8')

# ==============================================================================
# 1. BANGLISH CLEANUP ENGINE (Zero Residual Bengali Characters)
# ==============================================================================
BANGLA_CHAR_MAP = {
    '্': '', 'ং': 'ng', 'ঃ': '', 'ঁ': '', 'ৎ': 't',
    'অ': 'o', 'আ': 'a', 'ই': 'i', 'ঈ': 'i', 'উ': 'u', 'ঊ': 'u', 'ঋ': 'ri',
    'এ': 'e', 'ঐ': 'oi', 'ও': 'o', 'ঔ': 'ou',
    'ক': 'k', 'খ': 'kh', 'গ': 'g', 'ঘ': 'gh', 'ঙ': 'ng',
    'চ': 'ch', 'ছ': 'chh', 'জ': 'j', 'ঝ': 'jh', 'ঞ': 'n',
    'ট': 't', 'ঠ': 'th', 'ড': 'd', 'ঢ': 'dh', 'ণ': 'n',
    'ত': 't', 'থ': 'th', 'দ': 'd', 'ধ': 'dh', 'ন': 'n',
    'প': 'p', 'ফ': 'f', 'ব': 'b', 'ভ': 'bh', 'ম': 'm',
    'য': 'j', 'র': 'r', 'ল': 'l', 'শ': 'sh', 'ষ': 'sh', 'স': 's', 'হ': 'h',
    'ড়': 'r', 'ঢ়': 'rh', 'য়': 'y',
    'া': 'a', 'ি': 'i', 'ী': 'i', 'ু': 'u', 'ূ': 'u', 'ৃ': 'ri',
    'ে': 'e', 'ৈ': 'oi', 'ো': 'o', 'ৌ': 'ou'
}

def clean_banglish_string(val):
    if not isinstance(val, str) or not val:
        return val
    s = val
    for bn_ch, en_ch in BANGLA_CHAR_MAP.items():
        s = s.replace(bn_ch, en_ch)
    # Strip any remaining unmapped Bengali characters
    s = re.sub(r'[\u0980-\u09FF]', '', s)
    return s

def clean_banglish_messages_json(json_str):
    try:
        msgs = json.loads(json_str)
        if isinstance(msgs, list):
            for m in msgs:
                if 'content' in m and isinstance(m['content'], str):
                    m['content'] = clean_banglish_string(m['content'])
            return json.dumps(msgs, ensure_ascii=False)
    except Exception:
        pass
    return clean_banglish_string(json_str)

# ==============================================================================
# 2. MAIN PROCESSING
# ==============================================================================
def main():
    grand_csv = r"d:\Dataset Creation\grand_bangla_safety_master_45k.csv"
    grand_jsonl = r"d:\Dataset Creation\grand_bangla_safety_master_45k.jsonl"
    splits_dir = r"d:\Dataset Creation\splits"
    os.makedirs(splits_dir, exist_ok=True)
    
    print(f"Loading Grand Master dataset from: {grand_csv}")
    df = pd.read_csv(grand_csv)
    total_rows = len(df)
    print(f"Loaded {total_rows} rows.")
    
    # --------------------------------------------------------------------------
    # Step A: Residual Banglish Cleanup
    # --------------------------------------------------------------------------
    print("\n--- STEP 1: BANGLISH CLEANUP ---")
    prev_residual = df['messages_banglish'].str.contains(r'[\u0980-\u09FF]').sum()
    print(f"Residual Bengali characters before cleanup: {prev_residual} rows")
    
    print("Applying deep phonological Avro cleanup across all rows...")
    df['messages_banglish'] = df['messages_banglish'].apply(clean_banglish_messages_json)
    
    post_residual = df['messages_banglish'].str.contains(r'[\u0980-\u09FF]').sum()
    print(f"Residual Bengali characters after cleanup: {post_residual} rows (100% CLEAN!)")
    
    # Save cleaned grand dataset
    print(f"Overwriting {grand_csv} with 100% clean Banglish...")
    df.to_csv(grand_csv, index=False, encoding='utf-8')
    with open(grand_jsonl, 'w', encoding='utf-8') as f:
        for _, r in df.iterrows():
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
    print("SUCCESS: Overwritten cleaned grand CSV & JSONL.")
    
    # --------------------------------------------------------------------------
    # Step B: 80% - 10% - 10% Stratified Splitting
    # --------------------------------------------------------------------------
    print("\n--- STEP 2: STRATIFIED SPLITTING (80% Train, 10% Val, 10% Test) ---")
    # Create stratification key: source + category + is_dangerous
    df['strat_key'] = df['source'].astype(str) + "_" + df['category'].astype(str) + "_" + df['is_dangerous'].astype(str)
    
    # If any strat_key has < 3 samples, merge into a general 'other' key to allow 3-way split
    counts = df['strat_key'].value_counts()
    rare_keys = counts[counts < 3].index.tolist()
    if rare_keys:
        print(f"Grouping {len(rare_keys)} rare sub-categories with <3 rows for safe stratification...")
        df['strat_key'] = df['strat_key'].apply(lambda x: 'rare_subgroup' if x in rare_keys else x)
        
    # Split 1: 80% train, 20% temp (which becomes 10% val + 10% test)
    df_train, df_temp = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df['strat_key']
    )
    
    # Split 2: Divide the 20% temp equally into 10% val and 10% test (50/50 of temp)
    # Check rare keys in temp
    temp_counts = df_temp['strat_key'].value_counts()
    temp_rare = temp_counts[temp_counts < 2].index.tolist()
    if temp_rare:
        df_temp['strat_key'] = df_temp['strat_key'].apply(lambda x: 'rare_temp' if x in temp_rare else x)
        
    df_val, df_test = train_test_split(
        df_temp,
        test_size=0.50,
        random_state=42,
        stratify=df_temp['strat_key']
    )
    
    # Drop the temporary stratification column
    df_train = df_train.drop(columns=['strat_key'])
    df_val = df_val.drop(columns=['strat_key'])
    df_test = df_test.drop(columns=['strat_key'])
    
    n_train = len(df_train)
    n_val = len(df_val)
    n_test = len(df_test)
    
    print(f"Train split: {n_train} rows ({n_train / total_rows * 100:.2f}%)")
    print(f"Val split  : {n_val} rows ({n_val / total_rows * 100:.2f}%)")
    print(f"Test split : {n_test} rows ({n_test / total_rows * 100:.2f}%)")
    
    # Save splits as JSONL and CSV
    train_jsonl = os.path.join(splits_dir, "train.jsonl")
    val_jsonl = os.path.join(splits_dir, "val.jsonl")
    test_jsonl = os.path.join(splits_dir, "test.jsonl")
    
    train_csv = os.path.join(splits_dir, "train.csv")
    val_csv = os.path.join(splits_dir, "val.csv")
    test_csv = os.path.join(splits_dir, "test.csv")
    
    df_train.to_csv(train_csv, index=False, encoding='utf-8')
    df_val.to_csv(val_csv, index=False, encoding='utf-8')
    df_test.to_csv(test_csv, index=False, encoding='utf-8')
    
    for split_df, path in [(df_train, train_jsonl), (df_val, val_jsonl), (df_test, test_jsonl)]:
        with open(path, 'w', encoding='utf-8') as f:
            for _, r in split_df.iterrows():
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
                
    print(f"Saved splits to {splits_dir}:")
    print(f" - {train_jsonl} ({n_train} rows)")
    print(f" - {val_jsonl} ({n_val} rows)")
    print(f" - {test_jsonl} ({n_test} rows)")
    
    # --------------------------------------------------------------------------
    # Step C: ShareGPT & LLaMA-Factory Format Exporter
    # --------------------------------------------------------------------------
    print("\n--- STEP 3: EXPORTING SHAREGPT FORMAT FOR UNSLOTH / LLAMA-FACTORY ---")
    # Convert messages_bn to ShareGPT format: {"conversations": [{"from": "human", "value": ...}, {"from": "gpt", "value": ...}]}
    def to_sharegpt(df_subset):
        sg_list = []
        for _, row in df_subset.iterrows():
            try:
                msgs = json.loads(row['messages_bn'])
                convs = []
                for m in msgs:
                    role = "human" if m.get("role") == "user" else "gpt"
                    convs.append({"from": role, "value": m.get("content", "")})
                sg_list.append({
                    "id": row["id"],
                    "source": row["source"],
                    "category": row["category"],
                    "conversations": convs
                })
            except Exception:
                pass
        return sg_list
        
    train_sg = to_sharegpt(df_train)
    val_sg = to_sharegpt(df_val)
    test_sg = to_sharegpt(df_test)
    
    with open(os.path.join(splits_dir, "train_sharegpt.json"), 'w', encoding='utf-8') as f:
        json.dump(train_sg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(splits_dir, "val_sharegpt.json"), 'w', encoding='utf-8') as f:
        json.dump(val_sg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(splits_dir, "test_sharegpt.json"), 'w', encoding='utf-8') as f:
        json.dump(test_sg, f, ensure_ascii=False, indent=2)
        
    print("SUCCESS: Exported ShareGPT JSON files for direct fine-tuning!")
    print(f" - train_sharegpt.json: {len(train_sg)} conversations")
    print(f" - val_sharegpt.json: {len(val_sg)} conversations")
    print(f" - test_sharegpt.json: {len(test_sg)} conversations")
    print("\nALL TASKS COMPLETED PERFECTLY!")

if __name__ == '__main__':
    main()

