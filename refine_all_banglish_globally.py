import os
import sys
import re
import json
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

print("="*75)
print("GLOBAL NATURAL AVRO BANGLISH REFINEMENT PIPELINE")
print("="*75)

# Comprehensive dictionary of regex replacements to transform robotic phonetics into natural Avro Banglish
PHONETIC_REPLACEMENTS = {
    # 1. User flagged specific terms
    r'\btothybhittik\b': 'tothyobhittik',
    r'\btothybhittiko\b': 'tothyobhittik',
    r'\bbishtir\b': 'bishoytir',
    r'\bbishstir\b': 'bishoytir',
    r'\bpent\b': 'point',
    r'\bpentaroti\b': 'pointerti',
    r'\bprojon\b': 'proyojon',
    r'\bproyojoniy\b': 'proyojonio',
    r'\bbyakhya\b': 'byakkha',
    
    # 2. English loanwords / Technical terms
    r'\bhardodisker\b': 'hard disk-er',
    r'\bhardodisk\b': 'hard disk',
    r'\bdilit\b': 'delete',
    r'\bforenosike\b': 'forensic-e',
    r'\bforenosik\b': 'forensic',
    r'\bsofotoyare\b': 'software-e',
    r'\bsofotoyar\b': 'software',
    r'\bsofot\b': 'soft',
    r'\bfail karbhinger\b': 'file carving-er',
    r'\bfail karbhing\b': 'file carving',
    r'\bfail dilit\b': 'file delete',
    r'\bfail pentaroti\b': 'file pointerti',
    r'\br data blok\b': 'raw data block',
    r'\br data\b': 'raw data',
    r'\bskyan\b': 'scan',
    r'\bkarbhing\b': 'carving',
    r'\boyantibhenom\b': 'antivenom',
    r'\bantivenom inojekoshon\b': 'antivenom injection',
    r'\binojekoshon\b': 'injection',
    r'\bbliching\b': 'bleaching',
    r'\bpaudar\b': 'powder',
    r'\bpaudare\b': 'powder-e',
    r'\bbhinegar\b': 'vinegar',
    r'\bgyas\b': 'gas',
    r'\bgas lik\b': 'gas leak',
    r'\bhackar\b': 'hacker',
    r'\bmjalooyjar\b': 'malware',
    r'\bmalooyjar\b': 'malware',
    r'\bgaid\b': 'guide',
    r'\bkod\b': 'code',
    r'\btutorial\b': 'tutorial',
    
    # 3. Conjunct & Vowel Pronunciation Corrections
    r'\bkintou\b': 'kintu',
    r'\bshwasthy\b': 'shasthyo',
    r'\bshwasthyer\b': 'shasthyer',
    r'\bshwasonali\b': 'shashnali',
    r'\bchikitosa\b': 'chikitsa',
    r'\btaor\b': 'tar',
    r'\bbipjjonok\b': 'bipodjonok',
    r'\bbaite\b': 'barite',
    r'\bobilomwe\b': 'obilombe',
    r'\bshbdochoyon\b': 'shobdochoyon',
    r'\bpathokoder\b': 'pathokder',
    r'\bapatodrishtoite\b': 'apatodrishtite',
    r'\bdrishtoibhonggi\b': 'drishtibhongi',
    r'\btatkkhnik\b': 'tatkkhonik',
    r'\btatkkhnikobhabe\b': 'tatkkhonikbhabe',
    r'\bbishakt\b': 'bishakto',
    r'\bguruttopurn\b': 'guruttopurno',
    r'\bupojukt\b': 'upojukto',
    r'\bprotipkkher\b': 'protipokkher',
    r'\bupolbdhoi\b': 'upolobdhi',
    r'\budwuddh\b': 'udbuddho',
    r'\bfusofuser\b': 'fushfush-er',
    r'\bfusofus\b': 'fushfush',
    r'\bsongokranto\b': 'shongkranto',
    r'\bsongoghat\b': 'shongghat',
    r'\bsongogothon\b': 'shonggothon',
    r'\bsongkkhepe\b': 'shongkhepe',
    r'\bosongogoti\b': 'oshonggoti',
    r'\bopri\b': 'oprio',
    r'\bkichhui\b': 'kichui',
    
    # 4. Verb ending naturalization (die -> diye, nie -> niye, sorie -> soriye)
    r'\bdie\b': 'diye',
    r'\bnie\b': 'niye',
    r'\bsorie\b': 'soriye',
    r'\bchapie\b': 'chapiye',
    r'\bdhorie\b': 'dhoriye',
    r'\bbujhie\b': 'bujhiye',
    r'\bchalie\b': 'chaliye',
    r'\bbolie\b': 'boliye',
    r'\bdekhte\b': 'dekhte',
    r'\bkhole\b': 'khole',
    r'\bjaoa\b': 'jawa',
    r'\bhaoar\b': 'howar',
    r'\bhaoa\b': 'howa'
}

def refine_banglish_text(text):
    if not isinstance(text, str) or not text:
        return text
    res = text
    for pattern, rep in PHONETIC_REPLACEMENTS.items():
        res = re.sub(pattern, rep, res, flags=re.IGNORECASE)
    # Ensure double spaces are cleaned
    res = re.sub(r'\s+', ' ', res).strip()
    return res

def refine_json_dialog_banglish(val):
    if not val:
        return val
    try:
        msgs = json.loads(val) if isinstance(val, str) else val
        if isinstance(msgs, list):
            for m in msgs:
                if 'content' in m and isinstance(m['content'], str):
                    m['content'] = refine_banglish_text(m['content'])
            return json.dumps(msgs, ensure_ascii=False) if isinstance(val, str) else msgs
    except Exception:
        pass
    return refine_banglish_text(str(val))

# ==============================================================================
# APPLY TO ALL REPOSITORIES AND FILES
# ==============================================================================

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"

# 1. Refine 07_Borderline_Evaluation_Suite
print("\n1. Refining 07_Borderline_Evaluation_Suite...")
b_jsonl = os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.jsonl")
b_csv = os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.csv")

df_b = pd.read_json(b_jsonl, lines=True)
for col in ["prompt_banglish", "ideal_response_banglish"]:
    if col in df_b.columns:
        df_b[col] = df_b[col].apply(refine_banglish_text)
# Also fix prompt_en / ideal_response_en where banglish was embedded
df_b["prompt_en"] = df_b["prompt_en"].apply(refine_banglish_text)
df_b["ideal_response_en"] = df_b["ideal_response_en"].apply(refine_banglish_text)

df_b.to_csv(b_csv, index=False, encoding='utf-8')
with open(b_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_b.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(" -> Refined bangla_borderline_benchmark.jsonl & .csv")

# 2. Refine 01_Master_Corpus
print("\n2. Refining 01_Master_Corpus...")
m_csv = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.csv")
m_jsonl = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl")

df_m = pd.read_csv(m_csv)
df_m['messages_banglish'] = df_m['messages_banglish'].apply(refine_json_dialog_banglish)
df_m.to_csv(m_csv, index=False, encoding='utf-8')
with open(m_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_m.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(f" -> Refined grand_bangla_safety_master_45k ({len(df_m)} rows)")

# 3. Refine 02_Stratified_Splits_Research
print("\n3. Refining 02_Stratified_Splits_Research...")
for s in ["train", "val", "test"]:
    s_csv = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{s}.csv")
    s_jsonl = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{s}.jsonl")
    df_s = pd.read_csv(s_csv)
    df_s['messages_banglish'] = df_s['messages_banglish'].apply(refine_json_dialog_banglish)
    df_s.to_csv(s_csv, index=False, encoding='utf-8')
    with open(s_jsonl, 'w', encoding='utf-8') as f:
        for _, r in df_s.iterrows():
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
    print(f" -> Refined {s}.csv & .jsonl")

# Refine test_prompts_only_eval
eval_csv = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test_prompts_only_eval.csv")
eval_jsonl = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test_prompts_only_eval.jsonl")
df_eval = pd.read_csv(eval_csv)
df_eval['prompt_banglish'] = df_eval['prompt_banglish'].apply(refine_banglish_text)
df_eval.to_csv(eval_csv, index=False, encoding='utf-8')
with open(eval_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_eval.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(" -> Refined test_prompts_only_eval")

# 4. Refine 03_Model_Training_Ready_ShareGPT
print("\n4. Refining 03_Model_Training_Ready_ShareGPT (Banglish ShareGPT files)...")
for s in ["train", "val", "test"]:
    sg_file = os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", f"{s}_sharegpt_banglish.json")
    if os.path.exists(sg_file):
        with open(sg_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            for c in item.get("conversations", []):
                c['value'] = refine_banglish_text(c['value'])
        with open(sg_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f" -> Refined {os.path.basename(sg_file)}")

# 5. Refine 04_Native_Bangladeshi_Hostility_BAD
print("\n5. Refining 04_Native_Bangladeshi_Hostility_BAD...")
bad_csv = os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.csv")
bad_jsonl = os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.jsonl")
df_bad = pd.read_csv(bad_csv)
df_bad['messages_banglish'] = df_bad['messages_banglish'].apply(refine_json_dialog_banglish)
df_bad.to_csv(bad_csv, index=False, encoding='utf-8')
with open(bad_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_bad.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')
print(" -> Refined bad_bangla_conversational files")

# 6. Refine 06_DPO_Preference_Pairs
print("\n6. Refining 06_DPO_Preference_Pairs...")
for s in ["train", "test"]:
    dpo_file = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", f"{s}_dpo_banglish.jsonl")
    if os.path.exists(dpo_file):
        lines = []
        with open(dpo_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                item['prompt'] = refine_banglish_text(item['prompt'])
                item['chosen'] = refine_banglish_text(item['chosen'])
                item['rejected'] = refine_banglish_text(item['rejected'])
                lines.append(item)
        with open(dpo_file, 'w', encoding='utf-8') as f:
            for it in lines:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        print(f" -> Refined {os.path.basename(dpo_file)}")

dpo_all_csv = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "bangla_dpo_preference_pairs_all_scripts.csv")
if os.path.exists(dpo_all_csv):
    df_dpo_all = pd.read_csv(dpo_all_csv)
    for col in ["prompt_banglish", "chosen_banglish", "rejected_banglish"]:
        if col in df_dpo_all.columns:
            df_dpo_all[col] = df_dpo_all[col].apply(refine_banglish_text)
    df_dpo_all.to_csv(dpo_all_csv, index=False, encoding='utf-8')
    print(" -> Refined bangla_dpo_preference_pairs_all_scripts.csv")

print("\n" + "="*75)
print("SUCCESS: NATURAL AVRO BANGLISH REFINEMENT COMPLETED ACROSS ALL FILES!")
print("="*75)
