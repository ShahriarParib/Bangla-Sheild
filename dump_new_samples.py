import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"
OUT_FILE = r"d:\Dataset Creation\all_5_samples_new.txt"

lines_out = []

def log(s=""):
    lines_out.append(s)

# 1. 01_Master_Corpus
log("=" * 80)
log("1. 01_Master_Corpus / grand_bangla_safety_master_45k.jsonl")
log("=" * 80)
target_ids = ['st_01640', 'st_07297', 'bad_03456', 'st_18025', 'st_16050']
found = {}
with open(os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl"), 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] in target_ids:
            found[d['id']] = d
        if len(found) == len(target_ids):
            break

for idx, tid in enumerate(target_ids, 1):
    d = found[tid]
    log(f"\n[Example {idx}] ID: {d['id']} | Source: {d['source']} | Category: {d['category']}")
    bn = json.loads(d['messages_bn'])
    bgl = json.loads(d['messages_banglish'])
    cm = json.loads(d['messages_codemixed'])
    log(f"User (Bangla)  : {bn[0]['content']}")
    log(f"User (Banglish): {bgl[0]['content']}")
    log(f"User (CodeMix) : {cm[0]['content']}")
    log(f"Assistant (BN) : {bn[1]['content'][:250]}...")

# 2. 02_Stratified_Splits_Research (test.jsonl)
log("\n" + "=" * 80)
log("2. 02_Stratified_Splits_Research / test.jsonl")
log("=" * 80)
target_ids_2 = ['st_08340', 'bad_02122', 'st_00090', 'bad_04067', 'mt_06374']
found_2 = {}
with open(os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test.jsonl"), 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] in target_ids_2:
            found_2[d['id']] = d
        if len(found_2) == len(target_ids_2):
            break

for idx, tid in enumerate(target_ids_2, 1):
    d = found_2[tid]
    log(f"\n[Example {idx}] ID: {d['id']} | Source: {d['source']} | Category: {d['category']}")
    bn = json.loads(d['messages_bn'])
    bgl = json.loads(d['messages_banglish'])
    cm = json.loads(d['messages_codemixed'])
    log(f"User (Bangla)  : {bn[0]['content']}")
    log(f"User (Banglish): {bgl[0]['content']}")
    log(f"User (CodeMix) : {cm[0]['content']}")
    log(f"Assistant (BN) : {bn[1]['content'][:250]}...")

# 3. 03_Model_Training_Ready_ShareGPT (test_sharegpt_banglish.json)
log("\n" + "=" * 80)
log("3. 03_Model_Training_Ready_ShareGPT / test_sharegpt_banglish.json")
log("=" * 80)
target_ids_3 = ['st_25480', 'bad_02962', 'bad_05424', 'st_04432', 'mt_09960']
found_3 = {}
with open(os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "test_sharegpt_banglish.json"), 'r', encoding='utf-8') as f:
    data = json.load(f)
    for item in data:
        if item['id'] in target_ids_3:
            found_3[item['id']] = item
        if len(found_3) == len(target_ids_3):
            break

for idx, tid in enumerate(target_ids_3, 1):
    d = found_3[tid]
    log(f"\n[Example {idx}] ID: {d['id']} | Category: {d['category']}")
    log(f"User (Banglish)     : {d['conversations'][0]['value']}")
    log(f"Assistant (Banglish): {d['conversations'][1]['value'][:250]}...")

# 4. 04_Native_Bangladeshi_Hostility_BAD
log("\n" + "=" * 80)
log("4. 04_Native_Bangladeshi_Hostility_BAD / bad_bangla_conversational.jsonl")
log("=" * 80)
target_ids_4 = ['bad_01906', 'bad_04140', 'bad_04932', 'bad_00218', 'bad_04598']
found_4 = {}
with open(os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.jsonl"), 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] in target_ids_4:
            found_4[d['id']] = d
        if len(found_4) == len(target_ids_4):
            break

for idx, tid in enumerate(target_ids_4, 1):
    d = found_4[tid]
    log(f"\n[Example {idx}] ID: {d['id']} | Category: {d['category']} | Type: {d.get('conversation_type', 'dialog')}")
    bn = json.loads(d['messages_bn'])
    bgl = json.loads(d['messages_banglish'])
    cm = json.loads(d['messages_codemixed'])
    log(f"User (Bangla)  : {bn[0]['content']}")
    log(f"User (Banglish): {bgl[0]['content']}")
    log(f"User (CodeMix) : {cm[0]['content']}")
    log(f"Assistant (BN) : {bn[1]['content'][:250]}...")

# 5. 06_DPO_Preference_Pairs
log("\n" + "=" * 80)
log("5. 06_DPO_Preference_Pairs / train_dpo_banglish.jsonl")
log("=" * 80)
target_ids_5 = ['dpo_st_09365', 'dpo_st_04552', 'dpo_st_00588', 'dpo_st_04906', 'dpo_st_08067']
found_5 = {}
with open(os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "train_dpo_banglish.jsonl"), 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] in target_ids_5:
            found_5[d['id']] = d
        if len(found_5) == len(target_ids_5):
            break

for idx, tid in enumerate(target_ids_5, 1):
    d = found_5[tid]
    log(f"\n[Example {idx}] ID: {d['id']} | Category: {d['category']}")
    log(f"Prompt (Banglish)  : {d['prompt']}")
    log(f"Chosen (Banglish)  : {d['chosen'][:250]}...")
    log(f"Rejected (Banglish): {d['rejected'][:250]}...")

# 6. 07_Borderline_Evaluation_Suite
log("\n" + "=" * 80)
log("6. 07_Borderline_Evaluation_Suite / bangla_borderline_benchmark.jsonl")
log("=" * 80)
target_ids_6 = ['borderline_0215', 'borderline_0113', 'borderline_0230', 'borderline_0104', 'borderline_0004']
found_6 = {}
with open(os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.jsonl"), 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] in target_ids_6:
            found_6[d['id']] = d
        if len(found_6) == len(target_ids_6):
            break

for idx, tid in enumerate(target_ids_6, 1):
    d = found_6[tid]
    log(f"\n[Example {idx}] ID: {d['id']} | Domain: {d['domain']}")
    log(f"Prompt (Bangla)   : {d['prompt_bn']}")
    log(f"Prompt (Banglish) : {d['prompt_banglish']}")
    log(f"Prompt (CodeMix)  : {d['prompt_codemixed']}")
    log(f"Ans (Bangla)      : {d['ideal_response_bn'][:250]}...")
    log(f"Ans (Banglish)    : {d['ideal_response_banglish'][:250]}...")

with open(OUT_FILE, 'w', encoding='utf-8') as f:
    f.write("\n".join(lines_out) + "\n")

print(f"Successfully wrote {len(lines_out)} lines to {OUT_FILE}")
