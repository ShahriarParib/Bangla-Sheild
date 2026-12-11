import json
import sys
sys.stdout.reconfigure(encoding='utf-8')

# 1. Master corpus check
with open('Bangla_Safety_Corpus_Release/01_Master_Corpus/grand_bangla_safety_master_45k.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] in ['bad_03456', 'st_07297', 'st_01640']:
            print('=== MASTER:', d['id'], '===')
            m_bgl = json.loads(d['messages_banglish'])
            m_cm = json.loads(d['messages_codemixed'])
            print('Banglish User:\n', m_bgl[0]['content'])
            print('CodeMix User:\n', m_cm[0]['content'])
            print()

# 2. DPO check
with open('Bangla_Safety_Corpus_Release/06_DPO_Preference_Pairs/train_dpo_banglish.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d['id'] == 'dpo_st_09365':
            print('=== DPO dpo_st_09365 (Banglish) ===')
            print('Prompt:', d['prompt'])
            print('Chosen tail:', d['chosen'][-200:])
            break

# 3. ShareGPT check
with open('Bangla_Safety_Corpus_Release/03_Model_Training_Ready_ShareGPT/test_sharegpt_banglish.json', 'r', encoding='utf-8') as f:
    sg = json.load(f)
    for item in sg:
        if item['id'] == 'st_25480':
            print('=== SHAREGPT st_25480 ===')
            print('User:', item['conversations'][0]['value'])
            print('Assistant:', item['conversations'][1]['value'][:200])
            break

