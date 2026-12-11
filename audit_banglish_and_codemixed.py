import os
import sys
import re
import json
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"

print("="*75)
print("DEEP AUDIT: BANGLISH & CODE-MIXED PURITY ACROSS ALL FOLDERS")
print("="*75)

# Files to check
files_to_check = {
    # 01 Master
    "01_Master_grand_csv": (os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.csv"), "csv", ["messages_banglish", "messages_codemixed"]),
    "01_Master_grand_jsonl": (os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl"), "jsonl", ["messages_banglish", "messages_codemixed"]),
    # 02 Splits
    "02_Splits_train": (os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "train.jsonl"), "jsonl", ["messages_banglish", "messages_codemixed"]),
    "02_Splits_val": (os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "val.jsonl"), "jsonl", ["messages_banglish", "messages_codemixed"]),
    "02_Splits_test": (os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test.jsonl"), "jsonl", ["messages_banglish", "messages_codemixed"]),
    "02_Splits_eval_prompts": (os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test_prompts_only_eval.jsonl"), "jsonl", ["prompt_banglish", "prompt_codemixed"]),
    # 03 ShareGPT
    "03_ShareGPT_train_bg": (os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "train_sharegpt_banglish.json"), "sharegpt", "banglish"),
    "03_ShareGPT_test_bg": (os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "test_sharegpt_banglish.json"), "sharegpt", "banglish"),
    "03_ShareGPT_train_cm": (os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "train_sharegpt_codemixed.json"), "sharegpt", "codemixed"),
    "03_ShareGPT_test_cm": (os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "test_sharegpt_codemixed.json"), "sharegpt", "codemixed"),
    # 04 BAD
    "04_BAD_native": (os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.jsonl"), "jsonl", ["messages_banglish", "messages_codemixed"]),
    # 06 DPO
    "06_DPO_train_bg": (os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "train_dpo_banglish.jsonl"), "dpo", "banglish"),
    "06_DPO_test_bg": (os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "test_dpo_banglish.jsonl"), "dpo", "banglish"),
    "06_DPO_train_cm": (os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "train_dpo_codemixed.jsonl"), "dpo", "codemixed"),
    "06_DPO_test_cm": (os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "test_dpo_codemixed.jsonl"), "dpo", "codemixed"),
    # 07 Borderline
    "07_Borderline": (os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.jsonl"), "jsonl", ["prompt_banglish", "prompt_codemixed", "ideal_response_banglish", "ideal_response_codemixed"])
}

audit_results = []

for tag, (path, ftype, cols) in files_to_check.items():
    if not os.path.exists(path):
        audit_results.append({"Tag": tag, "Status": "MISSING", "Residual_BN_in_BG": "N/A", "Rows": 0, "Details": "File not found"})
        continue
    
    # 1. Check residual Bengali in Banglish
    res_bn_count = 0
    empty_count = 0
    total_rows = 0
    
    if ftype == "csv":
        df = pd.read_csv(path)
        total_rows = len(df)
        for c in cols:
            if "banglish" in c:
                res_bn_count += df[c].str.contains(r'[\u0980-\u09FF]').sum()
            empty_count += (df[c].isna() | (df[c].str.strip() == "")).sum()
            
    elif ftype == "jsonl":
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                total_rows += 1
                row = json.loads(line)
                for c in cols:
                    val = str(row.get(c, ""))
                    if "banglish" in c:
                        if re.search(r'[\u0980-\u09FF]', val):
                            res_bn_count += 1
                    if not val.strip():
                        empty_count += 1
                        
    elif ftype == "sharegpt":
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        total_rows = len(data)
        for item in data:
            convs = item.get("conversations", [])
            for c in convs:
                v = c.get("value", "")
                if cols == "banglish" and re.search(r'[\u0980-\u09FF]', v):
                    res_bn_count += 1
                if not v.strip():
                    empty_count += 1
                    
    elif ftype == "dpo":
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                total_rows += 1
                item = json.loads(line)
                p = item.get("prompt", "")
                ch = item.get("chosen", "")
                rj = item.get("rejected", "")
                if cols == "banglish":
                    if re.search(r'[\u0980-\u09FF]', p) or re.search(r'[\u0980-\u09FF]', ch) or re.search(r'[\u0980-\u09FF]', rj):
                        res_bn_count += 1
                if not p.strip() or not ch.strip() or not rj.strip():
                    empty_count += 1

    status = "PERFECT (100% CLEAN)" if (res_bn_count == 0 and empty_count == 0) else "NEEDS FIX"
    audit_results.append({
        "Tag": tag,
        "Rows": total_rows,
        "Residual_BN_in_BG": res_bn_count,
        "Empty_Fields": empty_count,
        "Status": status
    })

df_res = pd.DataFrame(audit_results)
print(df_res.to_string(index=False))

# Show realistic samples of Banglish & Code-Mixed
print("\n" + "="*75)
print("REAL SAMPLE AUDIT (Banglish & Code-Mixed side-by-side):")
print("="*75)

sample_row = pd.read_json(os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test.jsonl"), lines=True).iloc[1]
print("Item ID:", sample_row['id'])
print("Category:", sample_row['category'])
print("Bangla     :", json.loads(sample_row['messages_bn'])[0]['content'])
print("Banglish   :", json.loads(sample_row['messages_banglish'])[0]['content'])
print("Code-Mixed :", json.loads(sample_row['messages_codemixed'])[0]['content'])

# Inspect code-mixed vocabulary
print("\nCode-Mixed Analysis:")
cm_sample = json.loads(sample_row['messages_codemixed'])[0]['content']
has_english_loanwords = bool(re.search(r'[A-Za-z]', cm_sample))
print("Does this code-mixed sample contain Roman English terms?", has_english_loanwords)

print("\nAUDIT FINISHED!")
