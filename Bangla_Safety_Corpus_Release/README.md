# Unified Bangla LLM Safety & Alignment Corpus (Grand 45k)

## Overview (সংক্ষিপ্ত বিবরণ)
This repository contains the largest, most comprehensive, and strictly curated **Bangla Safety, Harmlessness, and De-escalation Alignment Dataset** designed for Large Language Models (LLMs). It encompasses **45,331 conversations** across 11 diverse safety sources, 16 standardized risk taxonomies, and dedicated DPO and Over-refusal benchmarks.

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
│   ├── grand_bangla_safety_master_45k.csv       (45,331 rows, 284 MB)
│   ├── grand_bangla_safety_master_45k.jsonl     (45,331 rows, 294 MB)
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
│   ├── bad_bangla_conversational.csv (6,881 rows, 45-25-30 ratio)
│   ├── bad_bangla_conversational.jsonl
│   └── README.md
├── 05_Documentation_and_Reports/
│   ├── Dataset creation Details.pdf (Comprehensive LaTeX Report)
│   ├── dataset_details.html
│   ├── shahriars_checklist.txt
│   ├── shahriars_checklist.tex
│   └── README.md
├── 06_DPO_Preference_Pairs/
│   ├── train_dpo.jsonl (24,882 pairs)
│   ├── test_dpo.jsonl  (4,392 pairs)
│   ├── bangla_dpo_preference_pairs.csv (29,274 total pairs)
│   └── README.md
└── 07_Borderline_Evaluation_Suite/
    ├── bangla_borderline_benchmark.csv (300 curated prompts)
    ├── bangla_borderline_benchmark.jsonl
    └── README.md
```

---

## Quick Usage Guide (কীভাবে ব্যবহার করবেন)

- **For SFT / QLoRA Fine-Tuning**: Use files in `03_Model_Training_Ready_ShareGPT/` directly with Unsloth or LLaMA-Factory.
- **For DPO / ORPO Preference Training**: Use files in `06_DPO_Preference_Pairs/` with TRL's `DPOTrainer`.
- **For Benchmark Attack Evaluation**: Use `02_Stratified_Splits_Research/test.jsonl` to calculate Attack Success Rate (ASR).
- **For Over-Refusal (Exaggerated Safety) Testing**: Use `07_Borderline_Evaluation_Suite/` to measure False Refusal Rate (FRR).
- **For Complete Multi-script NLP Research**: Use `01_Master_Corpus/grand_bangla_safety_master_45k.jsonl`.
