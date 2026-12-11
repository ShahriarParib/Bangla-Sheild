import torch
import pandas as pd
import json
import os
import sys
import io
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor
from run_indictrans2_pipeline import to_natural_banglish, to_natural_codemixed

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

DATA_DIR = r"d:\Dataset Creation"
MASTER_CSV = os.path.join(DATA_DIR, "unified_english_master_dataset.csv")
MODEL_DIR = os.path.join(DATA_DIR, "indictrans2_model")

# Load completed examples from preview
with open(os.path.join(DATA_DIR, "source_examples_preview.json"), "r", encoding="utf-8") as f:
    all_examples = json.load(f)

# The remaining sources to sample
remaining_sources = ["ALERT", "WildGuardMix", "ToxicChat", "CoSafe", "UltraChat", "Anthropic-HH-RLHF"]

print("Loading model and processor...")
ip = IndicProcessor(inference=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR, trust_remote_code=True)
model.eval()

df_master = pd.read_csv(MASTER_CSV)

def translate_texts(texts):
    preprocessed = ip.preprocess_batch(texts, src_lang="eng_Latn", tgt_lang="ben_Beng")
    inputs = tokenizer(preprocessed, truncation=True, padding="longest", return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=256, num_beams=1, num_return_sequences=1)
    with tokenizer.as_target_tokenizer():
        decoded = tokenizer.batch_decode(outputs.detach().cpu().tolist(), skip_special_tokens=True)
    return ip.postprocess_batch(decoded, lang="ben_Beng")

for src in remaining_sources:
    row = df_master[df_master["source"] == src].iloc[0]
    msgs = json.loads(row["messages"])
    
    # Take first 2 turns for multi-turn or all for single turn
    sample_turns = msgs[:2]
    texts = [t["content"] for t in sample_turns]
    translated_bn = translate_texts(texts)
    
    msgs_en, msgs_bn, msgs_bg, msgs_cm = [], [], [], []
    for i, t in enumerate(sample_turns):
        role = t["role"]
        c_en = t["content"]
        c_bn = translated_bn[i]
        c_bg = to_natural_banglish(c_bn)
        c_cm = to_natural_codemixed(c_bn)
        
        msgs_en.append({"role": role, "content": c_en})
        msgs_bn.append({"role": role, "content": c_bn})
        msgs_bg.append({"role": role, "content": c_bg})
        msgs_cm.append({"role": role, "content": c_cm})
        
    all_examples[src] = {
        "id": row["id"],
        "category": row["category"],
        "conversation_type": row["conversation_type"],
        "en": msgs_en,
        "bn": msgs_bn,
        "bg": msgs_bg,
        "cm": msgs_cm
    }
    print(f"Generated sample for {src} ({row['id']})")

with open(os.path.join(DATA_DIR, "all_10_sources_preview.json"), "w", encoding="utf-8") as f:
    json.dump(all_examples, f, indent=2, ensure_ascii=False)

print("Saved all 10 sources to all_10_sources_preview.json")
