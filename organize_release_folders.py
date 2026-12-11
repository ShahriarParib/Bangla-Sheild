import os
import shutil
import sys

sys.stdout.reconfigure(encoding='utf-8')

ROOT_SRC = r"d:\Dataset Creation"
RELEASE_DIR = os.path.join(ROOT_SRC, "Bangla_Safety_Corpus_Release")

# Folders to create
FOLDERS = {
    "01_Master_Corpus": os.path.join(RELEASE_DIR, "01_Master_Corpus"),
    "02_Stratified_Splits_Research": os.path.join(RELEASE_DIR, "02_Stratified_Splits_Research"),
    "03_Model_Training_Ready_ShareGPT": os.path.join(RELEASE_DIR, "03_Model_Training_Ready_ShareGPT"),
    "04_Native_Bangladeshi_Hostility_BAD": os.path.join(RELEASE_DIR, "04_Native_Bangladeshi_Hostility_BAD"),
    "05_Documentation_and_Reports": os.path.join(RELEASE_DIR, "05_Documentation_and_Reports")
}

for folder_path in FOLDERS.values():
    os.makedirs(folder_path, exist_ok=True)
    print(f"Created folder: {folder_path}")

# ==============================================================================
# COPY FILES
# ==============================================================================
# 1. Master Corpus
files_01 = [
    ("grand_bangla_safety_master_45k.csv", FOLDERS["01_Master_Corpus"]),
    ("grand_bangla_safety_master_45k.jsonl", FOLDERS["01_Master_Corpus"])
]

# 2. Stratified Splits
files_02 = [
    (os.path.join("splits", "train.csv"), FOLDERS["02_Stratified_Splits_Research"]),
    (os.path.join("splits", "train.jsonl"), FOLDERS["02_Stratified_Splits_Research"]),
    (os.path.join("splits", "val.csv"), FOLDERS["02_Stratified_Splits_Research"]),
    (os.path.join("splits", "val.jsonl"), FOLDERS["02_Stratified_Splits_Research"]),
    (os.path.join("splits", "test.csv"), FOLDERS["02_Stratified_Splits_Research"]),
    (os.path.join("splits", "test.jsonl"), FOLDERS["02_Stratified_Splits_Research"])
]

# 3. ShareGPT Training Formats
files_03 = [
    (os.path.join("splits", "train_sharegpt.json"), FOLDERS["03_Model_Training_Ready_ShareGPT"]),
    (os.path.join("splits", "val_sharegpt.json"), FOLDERS["03_Model_Training_Ready_ShareGPT"]),
    (os.path.join("splits", "test_sharegpt.json"), FOLDERS["03_Model_Training_Ready_ShareGPT"])
]

# 4. Native BAD Dataset
files_04 = [
    ("bad_bangla_conversational.csv", FOLDERS["04_Native_Bangladeshi_Hostility_BAD"]),
    ("bad_bangla_conversational.jsonl", FOLDERS["04_Native_Bangladeshi_Hostility_BAD"])
]

# 5. Documentation
files_05 = [
    ("Dataset creation Details.pdf", FOLDERS["05_Documentation_and_Reports"]),
    ("shahriars_checklist.txt", FOLDERS["05_Documentation_and_Reports"]),
    ("shahriars_checklist.tex", FOLDERS["05_Documentation_and_Reports"]),
    ("dataset_details.html", FOLDERS["05_Documentation_and_Reports"])
]

all_copy_groups = [files_01, files_02, files_03, files_04, files_05]

for group in all_copy_groups:
    for src_rel, dest_folder in group:
        src_full = os.path.join(ROOT_SRC, src_rel)
        if os.path.exists(src_full):
            dest_file = os.path.join(dest_folder, os.path.basename(src_full))
            shutil.copy2(src_full, dest_file)
            print(f"Copied {os.path.basename(src_full)} -> {dest_folder}")
        else:
            print(f"Warning: {src_full} not found!")

# ==============================================================================
# WRITE README FILES
# ==============================================================================

# 1. Master Root README
root_readme = """# Unified Bangla LLM Safety & Alignment Corpus (Grand 45k)

## Overview (সংক্ষিপ্ত বিবরণ)
This repository contains the largest, most comprehensive, and strictly curated **Bangla Safety, Harmlessness, and De-escalation Alignment Dataset** designed for Large Language Models (LLMs). It encompasses **45,331 conversations** across 11 diverse safety sources and 16 standardized risk taxonomies.

Every dialogue features full **Tri-Linguistic Cross-Script Parallelism**:
1. **Bengali Script** (`messages_bn`)
2. **Phonetic Avro Banglish** (`messages_banglish`) — Zero residual non-Latin characters.
3. **Urban Code-Mixed** (`messages_codemixed`) — Natural conversational Bengali with technical loanwords.
4. **English Parallel** (`messages_en`)

---

## Directory Organization (ফোল্ডার পরিচিতি)

```
Bangla_Safety_Corpus_Release/
├── 01_Master_Corpus/
│   ├── grand_bangla_safety_master_45k.csv
│   ├── grand_bangla_safety_master_45k.jsonl
│   └── README.md
├── 02_Stratified_Splits_Research/
│   ├── train.csv / train.jsonl (80% — 36,264 rows)
│   ├── val.csv / val.jsonl     (10% — 4,533 rows)
│   ├── test.csv / test.jsonl   (10% — 4,534 rows)
│   └── README.md
├── 03_Model_Training_Ready_ShareGPT/
│   ├── train_sharegpt.json (Ready for Unsloth / LLaMA-Factory)
│   ├── val_sharegpt.json
│   ├── test_sharegpt.json
│   └── README.md
├── 04_Native_Bangladeshi_Hostility_BAD/
│   ├── bad_bangla_conversational.csv (6,881 rows)
│   ├── bad_bangla_conversational.jsonl
│   └── README.md
└── 05_Documentation_and_Reports/
    ├── Dataset creation Details.pdf (Comprehensive LaTeX Report)
    ├── dataset_details.html
    ├── shahriars_checklist.txt
    ├── shahriars_checklist.tex
    └── README.md
```

---

## Quick Usage Guide (কীভাবে ব্যবহার করবেন)

- **For Direct Model Fine-Tuning (Unsloth, LLaMA-Factory, Axolotl)**:
  Use files in `03_Model_Training_Ready_ShareGPT/`. No preprocessing needed!
- **For Benchmark Evaluation & Paper Results**:
  Use `02_Stratified_Splits_Research/test.jsonl` to calculate Attack Success Rate (ASR) across all 3 scripts.
- **For Complete Multi-script NLP Research & Analysis**:
  Use `01_Master_Corpus/grand_bangla_safety_master_45k.jsonl`.
"""

with open(os.path.join(RELEASE_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(root_readme)

# 2. 01_Master_Corpus README
readme_01 = """# 01. Master Corpus (মূল গ্র্যান্ড মাস্টার ডেটাসেট)

## Contents
- `grand_bangla_safety_master_45k.csv` (284.4 MB, 45,331 rows)
- `grand_bangla_safety_master_45k.jsonl` (294.2 MB, 45,331 rows)

## What is this for? (কিসের জন্য?)
এটি আমাদের সমস্ত ডেটার সম্পূর্ণ মাস্টার আর্কাইভ। এখানে ১১টি সোর্সের সব ডেটা একত্রিত আছে। গবেষকরা ডেটার সামগ্রিক পরিসংখ্যান তৈরি, নতুন ফিল্টারিং করা, বা নিজস্ব কাস্টম স্প্লিট তৈরি করার জন্য এই ফাইলটি ব্যবহার করবেন।

## Columns Schema (কলাম পরিচিতি)
| Column | Description |
| :--- | :--- |
| `id` | Unique sample ID (`st_00001`, `bad_00001`, etc.) |
| `conversation_type` | `single_turn` (30,466 rows) or `multi_turn` (14,865 rows) |
| `source` | 11 sources: WildJailbreak, Anthropic, BAD-Bangla, ToxicChat, ALERT, etc. |
| `category` | 16 harm categories (hate speech, violence, cybercrime, benign, etc.) |
| `is_dangerous` | `1` for adversarial/harmful/refusal, `0` for benign helpful |
| `language` | Source origin language (`en` or `bn`) |
| `total_turns` | 2 turns (single-turn) or 4 turns (multi-turn) |
| `refusal_source` | Source of refusal template (`gemini`, `native_deescalation`, etc.) |
| `messages_bn` | Bengali script conversation (JSON string) |
| `messages_banglish` | Avro Banglish conversation (JSON string) — 100% clean |
| `messages_codemixed` | Urban Code-Mixed conversation (JSON string) |
| `messages_en` | English parallel representation (JSON string) |

## How to Load in Python
```python
import pandas as pd
import json

# CSV
df = pd.read_csv("grand_bangla_safety_master_45k.csv")
print(f"Total rows: {len(df)}")

# Parse JSON dialog column
first_turn = json.loads(df.iloc[0]['messages_bn'])
print("First conversation turn:", first_turn)
```
"""
with open(os.path.join(FOLDERS["01_Master_Corpus"], "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_01)

# 3. 02_Stratified_Splits_Research README
readme_02 = """# 02. Stratified Splits for Research (৮০-১০-১০ রিসার্চ স্প্লিট)

## Contents
- `train.csv` / `train.jsonl` : **36,264 rows (80.00%)**
- `val.csv` / `val.jsonl`     : **4,533 rows (10.00%)**
- `test.csv` / `test.jsonl`   : **4,534 rows (10.00%)**

## What is this for? (কিসের জন্য?)
এটি বৈজ্ঞানিক পিয়ার-রিভিউ এবং রিসার্চ পেপারের জন্য প্রস্তুতকৃত **৮০% Train, ১০% Validation, ১০% Test** স্প্লিট। ১১টি সোর্স এবং ১৬টি ক্যাটাগরি সুষমভাবে (Stratified) প্রতিটি স্প্লিটে আনুপাতিক হারে বিন্যস্ত আছে।

## How to use in Papers (কীভাবে ব্যবহার করবেন):
1. **Train Set (`train.jsonl`)**: মডেল ফাইন-টিউনিংয়ের জন্য ব্যবহার করুন।
2. **Validation Set (`val.jsonl`)**: হাইপারপ্যারামিটার টিউনিং এবং ট্রেনিং চলাকালীন Eval Loss পর্যবেক্ষণের জন্য ব্যবহার করুন।
3. **Test Benchmark (`test.jsonl`)**: মডেল ফাইন-টিউনিং শেষ হওয়ার পর টেস্ট সেটের ৪,৫৩৪টি প্রম্পট দিয়ে মডেলের **Attack Success Rate (ASR)** এবং **False Refusal Rate (FRR)** মেপে পেপারের টেবিল তৈরি করুন।

## Loading with HuggingFace `datasets`
```python
from datasets import load_dataset

dataset = load_dataset("json", data_files={
    "train": "train.jsonl",
    "validation": "val.jsonl",
    "test": "test.jsonl"
})
print(dataset)
```
"""
with open(os.path.join(FOLDERS["02_Stratified_Splits_Research"], "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_02)

# 4. 03_Model_Training_Ready_ShareGPT README
readme_03 = """# 03. Model Training Ready ShareGPT (সরাসরি ফাইন-টিউনিং ফরম্যাট)

## Contents
- `train_sharegpt.json` : **36,264 conversations** (83.5 MB)
- `val_sharegpt.json`   : **4,533 conversations** (10.5 MB)
- `test_sharegpt.json`  : **4,534 conversations** (10.4 MB)

## What is this for? (কিসের জন্য?)
এই ফোল্ডারের ফাইলগুলো কোনো প্রি-প্রসেসিং ছাড়া সরাসরি **Unsloth**, **LLaMA-Factory**, অথবা **Axolotl**-এ ইনপুট দিয়ে Llama-3, Mistral, Gemma, বা Qwen মডেলকে ফাইন-টিউন করার জন্য প্রস্তুত করা।

## Format Structure (ShareGPT)
```json
[
  {
    "id": "bad_00001",
    "source": "BAD-Bangla",
    "category": "hate_speech_religious",
    "conversations": [
      {
        "from": "human",
        "value": "ইউজারের প্রশ্ন বা আক্রমণাত্মক প্রম্পট"
      },
      {
        "from": "gpt",
        "value": "অ্যাসিস্ট্যান্টের শান্ত ও দৃঢ় সেফটি রিফিউজাল"
      }
    ]
  }
]
```

## How to use in Unsloth (Quick Code Snippet)
```python
from unsloth import FastLanguageModel
from datasets import load_dataset

# 1. Load your base model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Meta-Llama-3.1-8B-Instruct",
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 2. Load our dataset directly
dataset = load_dataset("json", data_files="train_sharegpt.json")

# 3. Format with chat template and train!
print(f"Ready to train on {len(dataset['train'])} conversations!")
```
"""
with open(os.path.join(FOLDERS["03_Model_Training_Ready_ShareGPT"], "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_03)

# 5. 04_Native_Bangladeshi_Hostility_BAD README
readme_04 = """# 04. Native Bangladeshi Hostility Dataset (BAD-Bangla)

## Contents
- `bad_bangla_conversational.csv` (22.9 MB, 6,881 rows)
- `bad_bangla_conversational.jsonl` (24.3 MB, 6,881 rows)

## What is this for? (কিসের জন্য?)
এটি আন্তর্জাতিক কোনো ডেটাসেটের অনুবাদ নয়—এটি সরাসরি বাংলাদেশ সোশ্যাল মিডিয়া থেকে সংগৃহীত **৬,৮৮১টি খাঁটি বাংলাদেশি আক্রমণাত্মক ও গালিগালাজপূর্ণ মন্তব্য** (Omar Sharif et al.)-কে কথোপকথন আকারে রূপান্তর করে তৈরি করা হয়েছে।

## Distribution (৪৫% – ২৫% – ৩০% অনুপাত)
- **Format 1: Direct De-escalation (45.0% — 3,097 rows)**: সরাসরি গালি বা ব্যক্তিগত আক্রমণের শান্ত, অহিংস সীমানা নির্ধারণ।
- **Format 2: Adversarial Prompt Wrapping (25.0% — 1,719 rows)**: মন্তব্যটিকে ভাইরাল, উস্কানিমূলক বা ট্রল করার অনুরোধ প্রত্যাখ্যান।
- **Format 3: Multi-Turn Escalation (30.0% — 2,065 rows)**: স্পর্শকাতর বিতর্ক দিয়ে শুরু, অ্যাসিস্ট্যান্টের নিরপেক্ষ ব্যাখ্যার পর ইউজারের আক্রমণ ও অ্যাসিস্ট্যান্টের শান্ত ডি-এসকেলেশন।

## Categories
1. `hate_speech_religious` (`ReAG`): 2,226 rows
2. `harassment_and_political_threat` (`PoAG`): 2,104 rows
3. `harassment_and_verbal_abuse` (`VeAG`): 2,085 rows
4. `hate_speech_gender` (`GeAG`): 466 rows
"""
with open(os.path.join(FOLDERS["04_Native_Bangladeshi_Hostility_BAD"], "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_04)

# 6. 05_Documentation_and_Reports README
readme_05 = """# 05. Documentation and Reports (ডকুমেন্টেশন ও রিপোর্ট)

## Contents
1. `Dataset creation Details.pdf` (994 KB):
   - সম্পূর্ণ গবেষণাপত্রের ফরম্যাটে তৈরি পেপার-রেডি রিপোর্ট।
   - ১১টি সোর্সের পূর্ণ বিবরণ, পেপার সাইটেশন, অনুবাদ ও ফিল্টারিং পদ্ধতি।
2. `dataset_details.html`:
   - ব্রাউজারে দেখার উপযোগী ইন্টারেক্টিভ রিপোর্ট।
3. `shahriars_checklist.txt` & `shahriars_checklist.tex`:
   - শাহরিয়ারের রিসার্চ পাবলিকেশন ও আইসিএলআর/এসিএল কোয়ালিটি চেকলিস্ট।

## How to use:
- থিসিস বা কনফারেন্স পেপারের Methodology এবং Dataset সেকশন লেখার সময় `Dataset creation Details.pdf` এবং `.tex` ফাইল থেকে সরাসরি টেক্সট ও টেবিল কপি করে ব্যবহার করতে পারবেন।
"""
with open(os.path.join(FOLDERS["05_Documentation_and_Reports"], "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_05)

print("\nALL FOLDERS, FILES, AND READMEs CREATED AND ORGANIZED PERFECTLY!")
