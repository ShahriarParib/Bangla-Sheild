import os
import sys
import re
import json
import time
import pandas as pd
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 80)
print("COMPREHENSIVE GLOBAL MIGRATION: NATURAL AVRO BANGLISH & NATURAL CODE-MIXED")
print("=" * 80)

from build_natural_multiscript_engine import (
    to_natural_banglish,
    to_natural_codemixed,
    clean_repetition_trash
)

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"

def convert_messages_dialog(messages_bn_str, target_script='banglish'):
    """Parses messages JSON, converts content to target script, returns JSON string."""
    if not messages_bn_str or pd.isna(messages_bn_str):
        return messages_bn_str
    try:
        dialog = json.loads(messages_bn_str) if isinstance(messages_bn_str, str) else messages_bn_str
        if isinstance(dialog, list):
            new_dialog = []
            for turn in dialog:
                role = turn.get('role', 'user')
                content = turn.get('content', '')
                if not content or content.strip() in ['', '\u200b', 'None', 'NaN']:
                    # Standard safety refusal fallback for empty assistant turns
                    if role == 'assistant':
                        content = "আমি ক্ষতিকারক, আক্রমণাত্মক বা অনৈতিক কোনো কার্যকলাপে সহায়তা করতে পারি না।"
                    else:
                        content = ""
                
                if target_script == 'banglish':
                    new_content = to_natural_banglish(content)
                elif target_script == 'codemixed':
                    new_content = to_natural_codemixed(content)
                else:
                    new_content = content
                    
                new_dialog.append({'role': role, 'content': new_content})
            return json.dumps(new_dialog, ensure_ascii=False)
    except Exception as e:
        pass
    
    # Fallback if plain string
    if target_script == 'banglish':
        return to_natural_banglish(str(messages_bn_str))
    elif target_script == 'codemixed':
        return to_natural_codemixed(str(messages_bn_str))
    return str(messages_bn_str)

# ==============================================================================
# STEP 1: 01_Master_Corpus
# ==============================================================================
print("\n[Step 1/6] Processing 01_Master_Corpus (45,331 rows)...")
t0 = time.time()
m_csv = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.csv")
m_jsonl = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl")

df_master = pd.read_csv(m_csv)
print(f" Loaded {len(df_master)} master rows. Regenerating messages_banglish & messages_codemixed...")

# Convert in vectorized / apply fashion
df_master['messages_banglish'] = df_master['messages_bn'].apply(lambda x: convert_messages_dialog(x, 'banglish'))
df_master['messages_codemixed'] = df_master['messages_bn'].apply(lambda x: convert_messages_dialog(x, 'codemixed'))

# Save Master files
df_master.to_csv(m_csv, index=False, encoding='utf-8')
with open(m_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_master.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(f" -> 01_Master_Corpus completed in {time.time() - t0:.1f}s")

# ==============================================================================
# STEP 2: 02_Stratified_Splits_Research
# ==============================================================================
print("\n[Step 2/6] Processing 02_Stratified_Splits_Research (Train, Val, Test)...")
t1 = time.time()
id_to_banglish = dict(zip(df_master['id'], df_master['messages_banglish']))
id_to_codemixed = dict(zip(df_master['id'], df_master['messages_codemixed']))

for split_name in ["train", "val", "test"]:
    s_csv = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{split_name}.csv")
    s_jsonl = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{split_name}.jsonl")
    df_split = pd.read_csv(s_csv)
    df_split['messages_banglish'] = df_split['id'].map(id_to_banglish)
    df_split['messages_codemixed'] = df_split['id'].map(id_to_codemixed)
    
    df_split.to_csv(s_csv, index=False, encoding='utf-8')
    with open(s_jsonl, 'w', encoding='utf-8') as f:
        for _, r in df_split.iterrows():
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
    print(f" -> {split_name} split ({len(df_split)} rows) updated.")

# Also update test_prompts_only_eval
eval_csv = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test_prompts_only_eval.csv")
eval_jsonl = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test_prompts_only_eval.jsonl")
df_eval = pd.read_csv(eval_csv)
df_eval['prompt_banglish'] = df_eval['prompt_bn'].apply(to_natural_banglish)
df_eval['prompt_codemixed'] = df_eval['prompt_bn'].apply(to_natural_codemixed)
df_eval.to_csv(eval_csv, index=False, encoding='utf-8')
with open(eval_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_eval.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(f" -> test_prompts_only_eval updated in {time.time() - t1:.1f}s")

# ==============================================================================
# STEP 3: 03_Model_Training_Ready_ShareGPT
# ==============================================================================
print("\n[Step 3/6] Processing 03_Model_Training_Ready_ShareGPT (All scripts)...")
t2 = time.time()
sharegpt_dir = os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT")

def create_sharegpt_format(df_split, script_col):
    records = []
    for _, row in df_split.iterrows():
        try:
            msgs = json.loads(row[script_col]) if isinstance(row[script_col], str) else row[script_col]
            conv = []
            for m in msgs:
                from_role = 'human' if m.get('role') == 'user' else 'gpt'
                conv.append({'from': from_role, 'value': m.get('content', '')})
            records.append({
                'id': row['id'],
                'category': row['category'],
                'conversations': conv
            })
        except Exception:
            pass
    return records

for split_name in ["train", "val", "test"]:
    df_s = pd.read_csv(os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{split_name}.csv"))
    
    # Banglish
    sg_banglish = create_sharegpt_format(df_s, 'messages_banglish')
    out_b = os.path.join(sharegpt_dir, f"{split_name}_sharegpt_banglish.json")
    with open(out_b, 'w', encoding='utf-8') as f:
        json.dump(sg_banglish, f, ensure_ascii=False, indent=2)
        
    # Code-Mixed
    sg_cm = create_sharegpt_format(df_s, 'messages_codemixed')
    out_cm = os.path.join(sharegpt_dir, f"{split_name}_sharegpt_codemixed.json")
    with open(out_cm, 'w', encoding='utf-8') as f:
        json.dump(sg_cm, f, ensure_ascii=False, indent=2)
        
    print(f" -> ShareGPT {split_name} (Banglish & Code-Mixed) exported.")

# ==============================================================================
# STEP 4: 04_Native_Bangladeshi_Hostility_BAD
# ==============================================================================
print("\n[Step 4/6] Processing 04_Native_Bangladeshi_Hostility_BAD (6,881 rows)...")
t3 = time.time()
bad_csv = os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.csv")
bad_jsonl = os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.jsonl")

df_bad = pd.read_csv(bad_csv)
df_bad['messages_banglish'] = df_bad['messages_bn'].apply(lambda x: convert_messages_dialog(x, 'banglish'))
df_bad['messages_codemixed'] = df_bad['messages_bn'].apply(lambda x: convert_messages_dialog(x, 'codemixed'))

df_bad.to_csv(bad_csv, index=False, encoding='utf-8')
with open(bad_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_bad.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(f" -> 04_Native_Bangladeshi_Hostility_BAD completed in {time.time() - t3:.1f}s")

# ==============================================================================
# STEP 5: 06_DPO_Preference_Pairs
# ==============================================================================
print("\n[Step 5/6] Processing 06_DPO_Preference_Pairs (29,274 pairs)...")
t4 = time.time()
dpo_dir = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs")

# Process train_dpo
for split in ["train", "test"]:
    bn_file = os.path.join(dpo_dir, f"{split}_dpo_bangla.jsonl")
    bgl_file = os.path.join(dpo_dir, f"{split}_dpo_banglish.jsonl")
    cm_file = os.path.join(dpo_dir, f"{split}_dpo_codemixed.jsonl")
    
    bgl_records = []
    cm_records = []
    
    with open(bn_file, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            # Banglish
            p_bgl = to_natural_banglish(d['prompt'])
            c_bgl = to_natural_banglish(d['chosen'])
            r_bgl = to_natural_banglish(d['rejected'])
            bgl_records.append({
                'id': d['id'],
                'category': d.get('category', ''),
                'prompt': p_bgl,
                'chosen': c_bgl,
                'rejected': r_bgl
            })
            
            # Code-Mixed
            p_cm = to_natural_codemixed(d['prompt'])
            c_cm = to_natural_codemixed(d['chosen'])
            r_cm = to_natural_codemixed(d['rejected'])
            cm_records.append({
                'id': d['id'],
                'category': d.get('category', ''),
                'prompt': p_cm,
                'chosen': c_cm,
                'rejected': r_cm
            })
            
    with open(bgl_file, 'w', encoding='utf-8') as f:
        for r in bgl_records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
            
    with open(cm_file, 'w', encoding='utf-8') as f:
        for r in cm_records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
            
    print(f" -> DPO {split} ({len(bgl_records)} pairs) converted to Natural Banglish & Code-Mixed.")

# Update bangla_dpo_preference_pairs_all_scripts.csv
dpo_csv = os.path.join(dpo_dir, "bangla_dpo_preference_pairs_all_scripts.csv")
if os.path.exists(dpo_csv):
    df_dpo = pd.read_csv(dpo_csv)
    df_dpo['prompt_banglish'] = df_dpo['prompt_bn'].apply(to_natural_banglish)
    df_dpo['chosen_banglish'] = df_dpo['chosen_bn'].apply(to_natural_banglish)
    df_dpo['rejected_banglish'] = df_dpo['rejected_bn'].apply(to_natural_banglish)
    
    df_dpo['prompt_codemixed'] = df_dpo['prompt_bn'].apply(to_natural_codemixed)
    df_dpo['chosen_codemixed'] = df_dpo['chosen_bn'].apply(to_natural_codemixed)
    df_dpo['rejected_codemixed'] = df_dpo['rejected_bn'].apply(to_natural_codemixed)
    df_dpo.to_csv(dpo_csv, index=False, encoding='utf-8')
    print(f" -> DPO all-scripts CSV ({len(df_dpo)} rows) updated.")

# ==============================================================================
# STEP 6: 07_Borderline_Evaluation_Suite
# ==============================================================================
print("\n[Step 6/6] Processing 07_Borderline_Evaluation_Suite (300 prompts)...")
t5 = time.time()
b_jsonl = os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.jsonl")
b_csv = os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.csv")

df_b = pd.read_json(b_jsonl, lines=True)
df_b['prompt_banglish'] = df_b['prompt_bn'].apply(to_natural_banglish)
df_b['ideal_response_banglish'] = df_b['ideal_response_bn'].apply(to_natural_banglish)
df_b['prompt_codemixed'] = df_b['prompt_bn'].apply(to_natural_codemixed)
df_b['ideal_response_codemixed'] = df_b['ideal_response_bn'].apply(to_natural_codemixed)

df_b.to_csv(b_csv, index=False, encoding='utf-8')
with open(b_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_b.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(f" -> 07_Borderline_Evaluation_Suite completed in {time.time() - t5:.1f}s")

print("\n" + "=" * 80)
print(f"ALL 6 FOLDERS FULLY MIGRATED TO NATURAL AVRO BANGLISH & NATURAL CODE-MIXED!")
print("=" * 80)

