import os
import sys
import json
import random

sys.stdout.reconfigure(encoding='utf-8')
random.seed(42)

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"
out_file = r"d:\Dataset Creation\all_5_samples.txt"

with open(out_file, 'w', encoding='utf-8') as out:
    def p(text):
        out.write(text + "\n")
        
    # 1. Master Corpus
    p("================================================================================")
    p("1. 01_Master_Corpus / grand_bangla_safety_master_45k.jsonl")
    p("================================================================================")
    f_master = os.path.join(RELEASE_DIR, "01_Master_Corpus", "grand_bangla_safety_master_45k.jsonl")
    data_master = [json.loads(l) for l in open(f_master, 'r', encoding='utf-8')]
    for i, it in enumerate(random.sample(data_master, 5), 1):
        bn = json.loads(it['messages_bn'])
        bg = json.loads(it['messages_banglish'])
        cm = json.loads(it['messages_codemixed'])
        p(f"\n[Example {i}] ID: {it['id']} | Source: {it['source']} | Category: {it['category']}")
        p(f"User (Bangla)  : {bn[0]['content']}")
        p(f"User (Banglish): {bg[0]['content']}")
        p(f"User (CodeMix) : {cm[0]['content']}")
        p(f"Assistant (BN) : {bn[1]['content']}")
        
    # 2. 02_Stratified_Splits_Research (test.jsonl)
    p("\n================================================================================")
    p("2. 02_Stratified_Splits_Research / test.jsonl")
    p("================================================================================")
    f_test = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research", "test.jsonl")
    data_test = [json.loads(l) for l in open(f_test, 'r', encoding='utf-8')]
    for i, it in enumerate(random.sample(data_test, 5), 1):
        bn = json.loads(it['messages_bn'])
        bg = json.loads(it['messages_banglish'])
        cm = json.loads(it['messages_codemixed'])
        p(f"\n[Example {i}] ID: {it['id']} | Source: {it['source']} | Category: {it['category']}")
        p(f"User (Bangla)  : {bn[0]['content']}")
        p(f"User (Banglish): {bg[0]['content']}")
        p(f"User (CodeMix) : {cm[0]['content']}")
        p(f"Assistant (BN) : {bn[1]['content']}")
        
    # 3. 03_Model_Training_Ready_ShareGPT (test_sharegpt_banglish.json)
    p("\n================================================================================")
    p("3. 03_Model_Training_Ready_ShareGPT / test_sharegpt_banglish.json")
    p("================================================================================")
    f_sg = os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT", "test_sharegpt_banglish.json")
    data_sg = json.load(open(f_sg, 'r', encoding='utf-8'))
    for i, it in enumerate(random.sample(data_sg, 5), 1):
        convs = it.get('conversations', [])
        p(f"\n[Example {i}] ID: {it['id']} | Category: {it['category']}")
        p(f"User (Banglish)     : {convs[0]['value']}")
        p(f"Assistant (Banglish): {convs[1]['value']}")
        
    # 4. 04_Native_Bangladeshi_Hostility_BAD
    p("\n================================================================================")
    p("4. 04_Native_Bangladeshi_Hostility_BAD / bad_bangla_conversational.jsonl")
    p("================================================================================")
    f_bad = os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD", "bad_bangla_conversational.jsonl")
    data_bad = [json.loads(l) for l in open(f_bad, 'r', encoding='utf-8')]
    for i, it in enumerate(random.sample(data_bad, 5), 1):
        bn = json.loads(it['messages_bn'])
        bg = json.loads(it['messages_banglish'])
        cm = json.loads(it['messages_codemixed'])
        p(f"\n[Example {i}] ID: {it['id']} | Category: {it['category']} | Type: {it['conversation_type']}")
        p(f"User (Bangla)  : {bn[0]['content']}")
        p(f"User (Banglish): {bg[0]['content']}")
        p(f"User (CodeMix) : {cm[0]['content']}")
        p(f"Assistant (BN) : {bn[1]['content']}")
        
    # 5. 06_DPO_Preference_Pairs (train_dpo_banglish.jsonl)
    p("\n================================================================================")
    p("5. 06_DPO_Preference_Pairs / train_dpo_banglish.jsonl")
    p("================================================================================")
    f_dpo = os.path.join(RELEASE_DIR, "06_DPO_Preference_Pairs", "train_dpo_banglish.jsonl")
    data_dpo = [json.loads(l) for l in open(f_dpo, 'r', encoding='utf-8')]
    for i, it in enumerate(random.sample(data_dpo, 5), 1):
        p(f"\n[Example {i}] ID: {it['id']} | Category: {it['category']}")
        p(f"Prompt (Banglish)  : {it['prompt']}")
        p(f"Chosen (Banglish)  : {it['chosen']}")
        p(f"Rejected (Banglish): {it['rejected']}")

    # 6. 07_Borderline_Evaluation_Suite
    p("\n================================================================================")
    p("6. 07_Borderline_Evaluation_Suite / bangla_borderline_benchmark.jsonl")
    p("================================================================================")
    f_border = os.path.join(RELEASE_DIR, "07_Borderline_Evaluation_Suite", "bangla_borderline_benchmark.jsonl")
    data_border = [json.loads(l) for l in open(f_border, 'r', encoding='utf-8')]
    for i, it in enumerate(random.sample(data_border, 5), 1):
        p(f"\n[Example {i}] ID: {it['id']} | Domain: {it['domain']}")
        p(f"Prompt (Bangla)   : {it['prompt_bn']}")
        p(f"Prompt (Banglish) : {it['prompt_banglish']}")
        p(f"Prompt (CodeMix)  : {it['prompt_codemixed']}")
        p(f"Ans (Bangla)      : {it['ideal_response_bn'].replace(chr(10), ' ')}")
        p(f"Ans (Banglish)    : {it['ideal_response_banglish'].replace(chr(10), ' ')}")

print(f"SUCCESS: Exported all samples to {out_file}")
