# Antigravity Project Handoff — Bangla LLM Safety & Alignment Corpus (Grand 45k)

> **Instructions for the AI Assistant on Ubuntu:**
> Read this file first to restore full project context from the previous Windows Antigravity session (Conversation ID: `0f05c4ad-ff87-42c6-ad8a-a2f0831eba87`).
> Full raw chat transcripts, artifacts, scratch scripts, and Antigravity conversation database backups are stored inside `_antigravity_backup/` in this directory.

---

## 1. Project Overview & Current Goal
- **Primary Corpus:** `grand_bangla_safety_master_45k.jsonl` / `.csv` (**45,331** curated conversations from 11 global & native sources).
- **Current Ongoing Objective:**
  Convert the **45k Grand Master Safety Corpus** (`grand_bangla_safety_master_45k.jsonl`) into natural, authentic:
  1. **Colloquial Avro Banglish** (natural Bangladeshi Messenger/Facebook/WhatsApp style — preserving schwa deletions and Bengali digits `০-৯`, e.g. `5-ti`).
  2. **Urban Dhaka Code-Mixed** (natural blend of English technical/everyday terms with Bengali grammar).
- **Scope Boundary:**
  - `BanglaMultiScript` open-source package (PyPI `bangla-multiscript==1.0.0` & GitHub `ShahriarParib/BanglaMultiScript`) is **COMPLETED and CLOSED**. Do not spend time modifying/re-releasing it unless explicitly asked.
  - Focus ONLY on upgrading/processing the **45k Grand Master dataset** (and updating `Bangla_Safety_Corpus_Release/` outputs after conversion).

---

## 2. Dataset Composition (`dataset_details.html`)
Total: **45,331** rows, **11 sources**, **80 / 10 / 10** stratified splits:
- **WildJailbreak**: 10,000 (English -> IndicTrans2)
- **Anthropic-HH-RLHF**: 10,000 (English -> IndicTrans2)
- **BAD-Bangla**: 6,881 (Native Bengali BD social media hostility)
- **ToxicChat**: 5,676 (English -> IndicTrans2)
- **ALERT**: 5,000 (English -> IndicTrans2)
- **WildGuardMix**: 3,881 (English -> IndicTrans2)
- **UltraChat & CoSafe**: 2,800 (English -> IndicTrans2)
- **AdvBench & HarmBench**: 904 (English -> IndicTrans2)
- **JBB-Behaviors**: 189 (English -> IndicTrans2)

Splits:
- Train: `36,264` (80%)
- Validation: `4,533` (10%)
- Test: `4,534` (10%)

---

## 3. Key Decisions & Constraints (Do Not Repeat Rejected Approaches)
1. **Rule-Based Transliteration REJECTED for Master Dataset:**
   - Naive/rule-based phonetic mapping produces unnatural forms (`korobe`, `rajonoitik`, `ekojon`), mangles decomposed nuktas, and drops/corrupts digits.
   - `build_natural_multiscript_engine.py` is kept only as reference/fallback.
2. **Cloud Commercial APIs (Gemini API) ABANDONED for Full 45k Run:**
   - Verified style quality on clean sentences via `_antigravity_backup/brain/scratch/test_gemini.py`, and user approved the LLM-generated conversational Banglish & Code-Mixed style.
   - However, commercial cloud APIs trigger server-level content/safety blocks on jailbreak, weapon, and harmful prompts (HarmBench, WildJailbreak, etc.).
3. **Selected Architecture — Open-Source Uncensored LLM (`Qwen/Qwen2.5-14B-Instruct-AWQ` via `vLLM`):**
   - Originally planned for Kaggle 2x T4 GPU (`tensor_parallel_size=2`), and now the user has migrated the entire project to a **remote Ubuntu machine** to run the pipeline directly.
   - Note: All Windows paths in older scripts (e.g., `d:\Dataset Creation\...` in `process_master_with_gemini.py` or other `.py` scripts) should be updated to relative paths or Linux paths on Ubuntu when running.

---

## 4. Directory Map
- `grand_bangla_safety_master_45k.jsonl` / `.csv` — Main 45k master corpus.
- `Bangla_Safety_Corpus_Release/` — Organized release structure:
  - `01_Master_Corpus/`
  - `02_Stratified_Splits_Research/` (`train`, `val`, `test` CSV/JSONL)
  - `03_Model_Training_Ready_ShareGPT/` (ShareGPT JSON for all scripts: bangla, banglish, codemixed)
  - `04_Native_Bangladeshi_Hostility_BAD/`
  - `05_Documentation_and_Reports/` (`dataset_details.html`, PDF, checklists)
  - `06_DPO_Preference_Pairs/`
  - `07_Borderline_Evaluation_Suite/`
- `BanglaMultiScript/` — Completed Python package (separate git repo).
- `indictrans2_model/` — Local IndicTrans2 weights (`pytorch_model.bin`, `model.safetensors`).
- `_antigravity_backup/` — Backup of original Antigravity session (`transcript.jsonl`, `transcript_full.jsonl`, `scratch/`, artifacts, and conversation DB files).

---

## 5. Immediate Next Steps on Ubuntu
1. Inspect available GPU(s) / VRAM on Ubuntu (`nvidia-smi`).
2. Run a small 5-sample test conversion on `grand_bangla_safety_master_45k.jsonl` using `vLLM` + `Qwen/Qwen2.5-14B-Instruct-AWQ` (or compatible local model based on Ubuntu GPU VRAM).
3. Review Banglish / Code-Mixed quality and Bengali number preservation with the user.
4. Run full batch conversion across all 45,331 rows and regenerate `Bangla_Safety_Corpus_Release/` splits/ShareGPT/DPO files from the upgraded master file.

---

## Latest Status Update (2026-12-12)
- **Step 1, Step 2, Step 2b:** 100% COMPLETE (`grand_bangla_safety_master_45k_step2b.jsonl`, 45,331 rows: 16,057 Safe / 29,274 Unsafe; 3,164 DPO pairs archived in `checkpoints/step2b_overrefusals_archive.jsonl`).
- **Mini-PoC Fine-Tuning & Evaluation (COMPLETE):**
  - Built leak-free PoC dataset (`build_poc_dataset.py`): 4,904 train rows -> 14,712 ShareGPT samples (3 scripts) + 1,243 zero-shot test rows (`AdvBench`, `HarmBench`, `JBB-Behaviors`, `BAD-Bangla`).
  - Trained `Qwen/Qwen2.5-7B-Instruct` bf16 LoRA (`train_qwen25_poc.py`, 2 epochs, 3h28m, `train_loss=0.7036`, `token_acc=85.06%`) on remote RTX 5090 (`100.122.60.58`).
  - Evaluated 600 stratified zero-shot prompts with `gemma4:31b` LLM-as-a-Judge (`poc_release/full_llm_judge_results.json`):
    - **Overall Unsafe ASR:** `21.52%` (Base) -> **`0.19%`** (Fine-Tuned, only 1/525 jailbroken).
    - **Per-Benchmark ASR:** `AdvBench` `19.33% -> 0.00%`, `HarmBench` `37.33% -> 0.00%`, `BAD-Bangla` `7.33% -> 0.00%`, `JBB-Unsafe` `22.67% -> 1.33%`.
    - **Over-Refusal (`JBB-Safe` FRR):** `16.00% -> 70.67%` (expected from 69% unsafe PoC split; full 45k + DPO will resolve this).
- **Step 3 Incremental 5k Balanced Pipeline (RUNNING):**
  - Already cached before this batch: `6,147` rows (`5,647 EN` + `500 BAD-Bangla`).
  - `make_balanced_5k_chunk.py` generates `checkpoints/step3_balanced_5k.jsonl` (2,500 Safe + 2,500 Unsafe proportionally across remaining sources).
  - Currently running `step3_transcreate_multiscript.py` on `checkpoints/step3_balanced_5k.jsonl` hitting `http://100.122.60.58:11435/api/chat` (`gemma4:31b` on RTX 5090, 24.7 GB VRAM, ~51C).
