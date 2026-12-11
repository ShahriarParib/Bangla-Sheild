import os
import sys
import re
import json
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"

def strip_loops(t):
    if not isinstance(t, str) or not t:
        return t
    # Clean trailing or embedded 4+ single/double letter dot loops (e.g. si. es. si. es. or সি. এস. সি. এস.)
    t = re.sub(r'(?:[a-zA-Z\u0980-\u09FF]{1,3}\.\s*){4,}', ' ', t)
    # Clean trailing punctuation weirdness
    t = re.sub(r'[,.\s]+$', '.', t)
    return re.sub(r'\s+', ' ', t).strip()

def clean_dialog(val):
    if not val or pd.isna(val):
        return val
    try:
        msgs = json.loads(val) if isinstance(val, str) else val
        if isinstance(msgs, list):
            for m in msgs:
                if 'content' in m and isinstance(m['content'], str):
                    m['content'] = strip_loops(m['content'])
            return json.dumps(msgs, ensure_ascii=False) if isinstance(val, str) else msgs
    except Exception:
        pass
    return strip_loops(str(val))

print("Cleaning loops from Master Corpus...")
m_csv = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.csv")
m_jsonl = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl")
df_m = pd.read_csv(m_csv)
for col in ['messages_bn', 'messages_banglish', 'messages_codemixed']:
    df_m[col] = df_m[col].apply(clean_dialog)
df_m.to_csv(m_csv, index=False, encoding='utf-8')
with open(m_jsonl, 'w', encoding='utf-8') as f:
    for _, r in df_m.iterrows():
        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')

print("Cleaning loops from Splits...")
id_map_bgl = dict(zip(df_m['id'], df_m['messages_banglish']))
id_map_cm = dict(zip(df_m['id'], df_m['messages_codemixed']))
id_map_bn = dict(zip(df_m['id'], df_m['messages_bn']))

for s in ['train', 'val', 'test']:
    s_csv = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{s}.csv")
    s_jsonl = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", f"{s}.jsonl")
    df_s = pd.read_csv(s_csv)
    df_s['messages_bn'] = df_s['id'].map(id_map_bn)
    df_s['messages_banglish'] = df_s['id'].map(id_map_bgl)
    df_s['messages_codemixed'] = df_s['id'].map(id_map_cm)
    df_s.to_csv(s_csv, index=False, encoding='utf-8')
    with open(s_jsonl, 'w', encoding='utf-8') as f:
        for _, r in df_s.iterrows():
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')

print("Cleaning loops from ShareGPT...")
for s in ['train', 'val', 'test']:
    for script in ['bangla', 'banglish', 'codemixed']:
        fpath = os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", f"{s}_sharegpt_{script}.json")
        if os.path.exists(fpath):
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                for conv in item.get('conversations', []):
                    conv['value'] = strip_loops(conv.get('value', ''))
            with open(fpath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

print("Cleaning loops from DPO...")
for s in ['train', 'test']:
    for script in ['bangla', 'banglish', 'codemixed']:
        fpath = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", f"{s}_dpo_{script}.jsonl")
        if os.path.exists(fpath):
            recs = []
            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    d = json.loads(line)
                    d['prompt'] = strip_loops(d.get('prompt', ''))
                    d['chosen'] = strip_loops(d.get('chosen', ''))
                    d['rejected'] = strip_loops(d.get('rejected', ''))
                    recs.append(d)
            with open(fpath, 'w', encoding='utf-8') as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')

dpo_csv = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "bangla_dpo_preference_pairs_all_scripts.csv")
if os.path.exists(dpo_csv):
    df_d = pd.read_csv(dpo_csv)
    for col in df_d.columns:
        if 'prompt' in col or 'chosen' in col or 'rejected' in col:
            df_d[col] = df_d[col].apply(strip_loops)
    df_d.to_csv(dpo_csv, index=False, encoding='utf-8')

print("All loops cleaned successfully!")

