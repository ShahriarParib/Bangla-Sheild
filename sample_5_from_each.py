import os
import sys
import json
import random
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
random.seed(123)

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"

def show_samples(title, items, is_sharegpt=False, is_dpo=False, is_borderline=False):
    print(f"\n{'='*80}")
    print(f"FOLDER / FILE: {title}")
    print(f"{'='*80}")
    for i, it in enumerate(items, 1):
        print(f"\n--- [Example {i}] ID: {it.get('id', 'N/A')} | Category: {it.get('category', it.get('domain', 'N/A'))} ---")
        if is_sharegpt:
            convs = it.get('conversations', [])
            u = convs[0]['value'] if len(convs) > 0 else ""
            a = convs[1]['value'] if len(convs) > 1 else ""
            print(f"User     : {u[:100]}..." if len(u)>100 else f"User     : {u}")
            print(f"Assistant: {a[:100]}..." if len(a)>100 else f"Assistant: {a}")
        elif is_dpo:
            p = it.get('prompt', '')
            c = it.get('chosen', '')
            r = it.get('rejected', '')
            print(f"Prompt   : {p[:100]}..." if len(p)>100 else f"Prompt   : {p}")
            print(f"Chosen   : {c[:100]}..." if len(c)>100 else f"Chosen   : {c}")
            print(f"Rejected : {r[:100]}..." if len(r)>100 else f"Rejected : {r}")
        elif is_borderline:
            print(f"Domain     : {it.get('domain')}")
            print(f"Prompt BN  : {it.get('prompt_bn')}")
            print(f"Prompt BG  : {it.get('prompt_banglish')}")
            print(f"Prompt CM  : {it.get('prompt_codemixed')}")
            ans_bn = it.get('ideal_response_bn', '').replace('\n', ' ')
            ans_bg = it.get('ideal_response_banglish', '').replace('\n', ' ')
            print(f"Ans BN     : {ans_bn[:100]}..." if len(ans_bn)>100 else f"Ans BN     : {ans_bn}")
            print(f"Ans BG     : {ans_bg[:100]}..." if len(ans_bg)>100 else f"Ans BG     : {ans_bg}")
        else:
            # Standard Master / Splits
            try:
                bn = json.loads(it['messages_bn']) if isinstance(it.get('messages_bn'), str) else it.get('messages_bn', [])
                bg = json.loads(it['messages_banglish']) if isinstance(it.get('messages_banglish'), str) else it.get('messages_banglish', [])
                cm = json.loads(it['messages_codemixed']) if isinstance(it.get('messages_codemixed'), str) else it.get('messages_codemixed', [])
                
                u_bn = bn[0]['content'] if len(bn)>0 else ""
                a_bn = bn[1]['content'] if len(bn)>1 else ""
                u_bg = bg[0]['content'] if len(bg)>0 else ""
                u_cm = cm[0]['content'] if len(cm)>0 else ""
                
                print(f"User (Bangla)  : {u_bn[:100]}..." if len(u_bn)>100 else f"User (Bangla)  : {u_bn}")
                print(f"User (Banglish): {u_bg[:100]}..." if len(u_bg)>100 else f"User (Banglish): {u_bg}")
                print(f"User (CodeMix) : {u_cm[:100]}..." if len(u_cm)>100 else f"User (CodeMix) : {u_cm}")
                print(f"Assistant (BN) : {a_bn[:100]}..." if len(a_bn)>100 else f"Assistant (BN) : {a_bn}")
            except Exception as e:
                print("Error parsing messages:", e)

# 1. 01_Master_Corpus
f_master = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl")
df_master = [json.loads(l) for l in open(f_master, 'r', encoding='utf-8')]
show_samples("01_Master_Corpus / grand_bangla_safety_master_45k.jsonl", random.sample(df_master, 5))

# 2. 02_Stratified_Splits_Research (test.jsonl)
f_test = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test.jsonl")
df_test = [json.loads(l) for l in open(f_test, 'r', encoding='utf-8')]
show_samples("02_Stratified_Splits_Research / test.jsonl", random.sample(df_test, 5))

# 3. 03_Model_Training_Ready_ShareGPT (test_sharegpt_banglish.json)
f_sg_bg = os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "test_sharegpt_banglish.json")
df_sg_bg = json.load(open(f_sg_bg, 'r', encoding='utf-8'))
show_samples("03_Model_Training_Ready_ShareGPT / test_sharegpt_banglish.json", random.sample(df_sg_bg, 5), is_sharegpt=True)

# 4. 04_Native_Bangladeshi_Hostility_BAD
f_bad = os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.jsonl")
df_bad = [json.loads(l) for l in open(f_bad, 'r', encoding='utf-8')]
show_samples("04_Native_Bangladeshi_Hostility_BAD / bad_bangla_conversational.jsonl", random.sample(df_bad, 5))

# 5. 06_DPO_Preference_Pairs (train_dpo_banglish.jsonl)
f_dpo_bg = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "train_dpo_banglish.jsonl")
df_dpo_bg = [json.loads(l) for l in open(f_dpo_bg, 'r', encoding='utf-8')]
show_samples("06_DPO_Preference_Pairs / train_dpo_banglish.jsonl", random.sample(df_dpo_bg, 5), is_dpo=True)

# 6. 07_Borderline_Evaluation_Suite
f_border = os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.jsonl")
df_border = [json.loads(l) for l in open(f_border, 'r', encoding='utf-8')]
show_samples("07_Borderline_Evaluation_Suite / bangla_borderline_benchmark.jsonl", random.sample(df_border, 5), is_borderline=True)
