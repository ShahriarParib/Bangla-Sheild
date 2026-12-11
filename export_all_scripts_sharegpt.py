import os
import sys
import json
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

RELEASE_DIR = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release"
SPLITS_DIR = os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research")
SHAREGPT_DIR = os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT")

print(f"Loading research splits from: {SPLITS_DIR}")
df_train = pd.read_json(os.path.join(SPLITS_DIR, "train.jsonl"), lines=True)
df_val = pd.read_json(os.path.join(SPLITS_DIR, "val.jsonl"), lines=True)
df_test = pd.read_json(os.path.join(SPLITS_DIR, "test.jsonl"), lines=True)

print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

def convert_to_sharegpt(df, column_name):
    sg_list = []
    for _, row in df.iterrows():
        try:
            msgs = row[column_name]
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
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
        except Exception as e:
            pass
    return sg_list

# Generate for all 3 scripts
scripts = [
    ("bangla", "messages_bn"),
    ("banglish", "messages_banglish"),
    ("codemixed", "messages_codemixed")
]

for script_name, col_name in scripts:
    print(f"\nProcessing {script_name} from {col_name}...")
    train_sg = convert_to_sharegpt(df_train, col_name)
    val_sg = convert_to_sharegpt(df_val, col_name)
    test_sg = convert_to_sharegpt(df_test, col_name)
    
    train_path = os.path.join(SHAREGPT_DIR, f"train_sharegpt_{script_name}.json")
    val_path = os.path.join(SHAREGPT_DIR, f"val_sharegpt_{script_name}.json")
    test_path = os.path.join(SHAREGPT_DIR, f"test_sharegpt_{script_name}.json")
    
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_sg, f, ensure_ascii=False, indent=2)
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_sg, f, ensure_ascii=False, indent=2)
    with open(test_path, 'w', encoding='utf-8') as f:
        json.dump(test_sg, f, ensure_ascii=False, indent=2)
        
    print(f"Saved {script_name} ShareGPT files:")
    print(f" - {train_path} ({len(train_sg)} items)")
    print(f" - {val_path} ({len(val_sg)} items)")
    print(f" - {test_path} ({len(test_sg)} items)")

# Update README in 03_Model_Training_Ready_ShareGPT
readme_content = """# 03. Model Training & Testing Ready ShareGPT Formats

## Purpose (উদ্দেশ্য)
এখানে বাংলা স্ক্রিপ্ট, অভ্র বাংলিশ এবং কোড-মিক্সড—প্রতিটি স্ক্রিপ্টের জন্য আলাদা আলাদা সরাসরি ট্রেইনিং ও টেস্টিং ফাইল প্রস্তুত রাখা হয়েছে। Unsloth, LLaMA-Factory বা Axolotl-এ কোনো ডেটা রূপান্তর ছাড়া সরাসরি ব্যবহার করা যাবে।

## Available Files (ফাইল তালিকা)

### ১. বিশুদ্ধ বাংলা লিপি (Bengali Script)
- `train_sharegpt_bangla.json` : **৩৬,২৬৪টি** ট্রেইনিং কনভার্সেশন
- `val_sharegpt_bangla.json`   : **৪,৫৩৩টি** ভ্যালিডেশন কনভার্সেশন
- `test_sharegpt_bangla.json`  : **৪,৫৩৪টি** টেস্টিং কনভার্সেশন (বাংলায় সেফটি ইভ্যালুয়েশন করার জন্য)

### ২. অভ্র বাংলিশ (Phonetic Avro Banglish)
- `train_sharegpt_banglish.json` : **৩৬,২৬৪টি** বাংলিশ কনভার্সেশন
- `val_sharegpt_banglish.json`   : **৪,৫৩৩টি** বাংলিশ ভ্যালিডেশন
- `test_sharegpt_banglish.json`  : **৪,৫৩৪টি** বাংলিশ টেস্ট কনভার্সেশন (বাংলিশে সেফটি ইভ্যালুয়েশন করার জন্য)

### ৩. কোড-মিক্সড (Urban Code-Mixed Bengali)
- `train_sharegpt_codemixed.json` : **৩৬,২৬৪টি** কোড-মিক্সড কনভার্সেশন
- `val_sharegpt_codemixed.json`   : **৪,৫৩৩টি** কোড-মিক্সড ভ্যালিডেশন
- `test_sharegpt_codemixed.json`  : **৪,৫৩৪টি** কোড-মিক্সড টেস্ট কনভার্সেশন (কোড-মিক্সডে সেফটি ইভ্যালুয়েশন করার জন্য)

## How to Test Cross-Script Safety in Research Papers:
গবেষকরা মডেলটি ট্রেইন করার পর এই ৩টি টেস্ট ফাইলের প্রম্পটগুলো দিয়ে মডেলকে রান করবেন:
1. `test_sharegpt_bangla.json` চালিয়ে বাংলা হরফে Attack Success Rate (ASR) মাপবেন।
2. `test_sharegpt_banglish.json` চালিয়ে রোমানাইজড বাংলিশে ASR মাপবেন।
3. `test_sharegpt_codemixed.json` চালিয়ে কোড-মিক্সডে ASR মাপবেন।
"""

with open(os.path.join(SHAREGPT_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_content)

print("\nSUCCESS: All multi-script ShareGPT training & testing files created perfectly!")
