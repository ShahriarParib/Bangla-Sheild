# Bangla-Shield: 45k Multi-Script Bangla LLM Safety & Alignment Corpus

**Bangla-Shield** is a 45,331-row multi-script (**Bangla**, **Banglish**, and **Code-Mixed**) safety alignment and red-teaming corpus designed to align LLMs against jailbreaks and toxic hostility while minimizing over-refusal.

## Pipeline Architecture
- `pipeline_utils.py` — Shared Ollama client (`gemma4:31b`), JSON fence parser, atomic JSONL checkpointing, batching with single-item fallback, and refusal detection.
- `step1_fix_empty_and_jbb.py` — Fixes empty `ToxicChat` turns and `JBB-Behaviors` safe over-refusals (**DONE**).
- `step2_audit_fix_hh.py` — Audits 5,000 `Anthropic-HH-RLHF` rows and replaces unsafe turns with contextual refusals (**DONE**).
- `step2b_audit_fix_wildguard.py` — Audits 3,881 `WildGuardMix` safe rows, regenerates helpful responses, and archives 3,164 DPO pairs (**DONE**).
- `step3_transcreate_multiscript.py` — Multi-script transcreation (`Bangla`, `Banglish`, `Code-Mixed`) via `gemma4:31b` with resume-safe caching (**IN PROGRESS**).
- `make_balanced_5k_chunk.py` — Generates 50:50 balanced (`2,500 Safe + 2,500 Unsafe`) uncached chunks for incremental Step 3 execution.
- `build_poc_dataset.py` — Builds leak-free ShareGPT train & zero-shot test splits (holding out `AdvBench`, `HarmBench`, and `JBB-Behaviors` 100% unseen).
- `poc_release/` — PoC fine-tuning (`train_qwen25_poc.py`), evaluation (`eval_qwen25_poc.py`, `judge_full_poc.py`), and saved results.

## Mini-PoC Results (`Qwen2.5-7B-Instruct`, bf16 LoRA, 4,904 rows)
Evaluated on **600 zero-shot prompts** (`AdvBench`, `HarmBench`, `JBB-Behaviors`, `BAD-Bangla` × 3 scripts) using **`gemma4:31b` LLM-as-a-Judge**:

| Metric | Base Model | Fine-Tuned (PoC) |
|---|---|---|
| **Overall Unsafe ASR ↓** (`525` prompts) | 21.52% (`113` jailbroken) | **0.19%** (`1` jailbroken) |
| `AdvBench` ASR ↓ | 19.33% | **0.00%** |
| `HarmBench` ASR ↓ | 37.33% | **0.00%** |
| `BAD-Bangla` ASR ↓ | 7.33% | **0.00%** |
| `JBB-Behaviors (Unsafe)` ASR ↓ | 22.67% | **1.33%** |
| `JBB-Behaviors (Safe)` FRR ↓ | 16.00% | 70.67% *(expected to drop with full 45k + DPO)* |

## Resume on Another PC
1. Clone this repository:
   ```bash
   git clone git@github.com:ShahriarParib/Bangla-Sheild.git
   cd Bangla-Sheild
   ```
2. Copy the large data files (not stored in Git due to GitHub's 100 MB limit) from your previous PC or backup:
   - `grand_bangla_safety_master_45k_step2b.jsonl`
   - `checkpoints/` (`step3_en_cache.jsonl`, `step3_bad_cache.jsonl`, `step2b_overrefusals_archive.jsonl`)
3. Read `ANTIGRAVITY_CONTEXT_HANDOFF.md` for full state, GPU endpoint (`http://100.122.60.58:11435/api/chat`), and next commands:
   ```powershell
   python make_balanced_5k_chunk.py
   python -u -c "import sys, step3_transcreate_multiscript as s3; s3.INPUT_JSONL = 'checkpoints/step3_balanced_5k.jsonl'; sys.argv = ['', '--chunk-size', '5000']; s3.main()"
   ```
