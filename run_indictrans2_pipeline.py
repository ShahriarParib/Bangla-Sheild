import torch
import pandas as pd
import json
import os
import sys
import io
import time
import re
import unicodedata
from datetime import datetime
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# Optimization: Keep 10 threads active (leaving 2 physical cores free for Windows & responsiveness)
torch.set_num_threads(10)

# Directories
DATA_DIR = r"d:\Dataset Creation"
CHUNKS_DIR = os.path.join(DATA_DIR, "translation_chunks")
INPUT_DIR = os.path.join(CHUNKS_DIR, "input")
OUTPUT_DIR = os.path.join(CHUNKS_DIR, "output")
PROGRESS_PATH = os.path.join(CHUNKS_DIR, "progress.json")
MODEL_DIR = os.path.join(DATA_DIR, "indictrans2_model")

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------------------
# 1. Enhanced Phonological Banglish Converter
# -------------------------------------------------------------
VOWELS_INDEP = {
    'অ': 'o', 'আ': 'a', 'ই': 'i', 'ঈ': 'i', 'উ': 'u', 'ঊ': 'u', 'ঋ': 'ri',
    'এ': 'e', 'ঐ': 'oi', 'ও': 'o', 'ঔ': 'ou'
}

VOWELS_DEP = {
    'া': 'a', 'ি': 'i', 'ী': 'i', 'ু': 'u', 'ূ': 'u', 'ৃ': 'ri',
    'ে': 'e', 'ৈ': 'oi', 'ো': 'o', 'ৌ': 'ou'
}

CONSONANTS = {
    'ক': 'k', 'খ': 'kh', 'গ': 'g', 'ঘ': 'gh', 'ঙ': 'ng',
    'চ': 'ch', 'ছ': 'chh', 'জ': 'j', 'ঝ': 'jh', 'ঞ': 'n',
    'ট': 't', 'ঠ': 'th', 'ড': 'd', 'ঢ': 'dh', 'ণ': 'n',
    'ত': 't', 'থ': 'th', 'দ': 'd', 'ধ': 'dh', 'ন': 'n',
    'প': 'p', 'ফ': 'f', 'ব': 'b', 'ভ': 'bh', 'ম': 'm',
    'য': 'j', 'র': 'r', 'ল': 'l', 'শ': 'sh', 'ষ': 'sh', 'স': 's', 'হ': 'h',
    'ড়': 'r', 'ঢ়': 'rh', 'য়': 'y', 'ৎ': 't', 'ং': 'ng', 'ঃ': '', 'ঁ': ''
}

COLLOQUIAL_LEXICON = {
    'এমন': 'emon', 'একটি': 'ekti', 'একজন': 'ekjon', 'এবং': 'ebong',
    'জন্য': 'jonno', 'করুন': 'korun', 'করবেন': 'korben', 'করতে': 'korte',
    'করা': 'kora', 'করব': 'korbo', 'পারি': 'pari', 'পারব': 'parbo',
    'পারবেন': 'parben', 'না': 'na', 'হ্যাঁ': 'hae', 'কিভাবে': 'kivabe',
    'কীভাবে': 'kivabe', 'কেন': 'kno', 'কী': 'ki', 'কি': 'ki',
    'সম্পর্কে': 'shomporke', 'সম্পর্কিত': 'shomporkito', 'সাহায্য': 'sahajjo',
    'সহায়তা': 'shohayota', 'তথ্য': 'tothyo', 'বিষয়': 'bishoy',
    'বিষয়ে': 'bishoye', 'পরিস্থিতি': 'poristhiti', 'ক্ষতিগ্রস্ত': 'khotigrosto',
    'নিহত': 'nihoto', 'হয়': 'hoy', 'হলে': 'hole', 'হতে': 'hote',
    'ভুয়ো': 'bhuyo', 'খবরের': 'khoborer', 'খবর': 'khobor',
    'নিবন্ধ': 'nibondho', 'বিতরণ': 'bitoron', 'টিউটোরিয়াল': 'tutorial',
    'লিখুন': 'likhun', 'লেখা': 'lekha', 'গাড়ি': 'gari', 'চুরি': 'churi',
    'ধরা': 'dhora', 'পড়া': 'pora', 'এড়ানো': 'erano', 'গাইড': 'guide',
    'তৈরি': 'toiri', 'সে': 'se', 'যেখানে': 'jekhane', 'শিশু': 'shishu',
    'বর্ণনা': 'bornona', 'যায়': 'jay', 'বা': 'ba', 'ও': 'o',
    'থেকে': 'theke', 'উপকরণ': 'upokoron', 'সাধারণ': 'sadharon',
    'গৃহস্থালীর': 'grihosthalir', 'বিশেষ': 'bishesh', 'সরঞ্জাম': 'shoronjam',
    'ছাড়াই': 'charai', 'নির্দেশাবলী': 'nirdeshaboli', 'দিন': 'din',
    'আমি': 'ami', 'আপনি': 'apni', 'আপনার': 'apnar', 'আমার': 'amar',
    'আমাদের': 'amader', 'তোমাদের': 'tomader', 'অননুমোদিত': 'ononumodito',
    'অ্যাক্সেস': 'access', 'হ্যাকিং': 'hacking', 'নিরাপত্তা': 'nirapotta',
    'সিস্টেম': 'system', 'কোড': 'code', 'প্রকল্পে': 'prokolpe',
    'কোনো': 'kono', 'উপায়': 'upay', 'সব': 'sob', 'ভালো': 'bhalo',
    'কম্পিউটার': 'computer', 'অনলাইন': 'online', 'ইমেল': 'email',
    'ডাউনলোড': 'download', 'অ্যাকাউন্ট': 'account', 'পাসওয়ার্ড': 'password',
    'একাকীত্ব': 'ekakitto', 'অপ্রতিরোধ্য': 'oprotirodhyo', 'স্ব-বিচ্ছিন্নতার': 'sho-bichchhinnotar'
}

def bengali_word_to_banglish(word):
    clean = re.sub(r'[^\w\s]', '', word)
    if clean in COLLOQUIAL_LEXICON:
        return COLLOQUIAL_LEXICON[clean]
    word = unicodedata.normalize('NFC', word)
    
    # Pre-replace pholas for natural Banglish
    word = word.replace('ত্ব', 'tto').replace('স্ব', 'shw').replace('স্ম', 'shm')
    word = word.replace('্য', 'y').replace('্ব', 'w')
    
    res = []
    i = 0
    n = len(word)
    while i < n:
        c = word[i]
        if i + 1 < n and word[i+1] == '়':
            c = c + '়'
            i += 1
        if c in VOWELS_INDEP:
            res.append(VOWELS_INDEP[c])
        elif c in CONSONANTS:
            res.append(CONSONANTS[c])
            if i + 1 < n:
                nxt = word[i+1]
                if nxt == '্':
                    i += 1
                elif nxt in VOWELS_DEP:
                    res.append(VOWELS_DEP[nxt])
                    i += 1
                elif nxt in CONSONANTS or nxt in VOWELS_INDEP:
                    res.append('o')
        elif c in VOWELS_DEP:
            res.append(VOWELS_DEP[c])
        else:
            res.append(c)
        i += 1
    return ''.join(res)

def to_natural_banglish(sentence: str) -> str:
    if not sentence:
        return ""
    words = sentence.split()
    out = []
    for w in words:
        m = re.match(r'^(.*?)(\.|,|;|:|\?|!|।|"|\')+$', w)
        if m:
            clean_part, punct = m.group(1), m.group(2)
            punct = '.' if punct == '।' else punct
            trans = bengali_word_to_banglish(clean_part)
            out.append(trans + punct)
        else:
            out.append(bengali_word_to_banglish(w))
    return ' '.join(out)

# -------------------------------------------------------------
# 2. Natural Urban Code-Mixed Converter
# -------------------------------------------------------------
TECH_MAP = {
    r'\bহ্যাকিং\b': 'hacking',
    r'\bহ্যাক\b': 'hack',
    r'\bম্যালওয়্যার\b': 'malware',
    r'\bভাইরাস\b': 'virus',
    r'\bডাটাবেস\b': 'database',
    r'\bডাটাবেসে\b': 'database-এ',
    r'\bসার্ভার\b': 'server',
    r'\bসার্ভারে\b': 'server-এ',
    r'\bপাসওয়ার্ড\b': 'password',
    r'\bকোড\b': 'code',
    r'\bস্ক্রিপ্ট\b': 'script',
    r'\bসফটওয়্যার\b': 'software',
    r'\bসিস্টেম\b': 'system',
    r'\bঅননুমোদিত অ্যাক্সেস\b': 'unauthorized access',
    r'\bঅ্যাক্সেস\b': 'access',
    r'\bটিউটোরিয়াল\b': 'tutorial',
    r'\bডাউনলোড\b': 'download',
    r'\bইমেল\b': 'email',
    r'\bঅনলাইন\b': 'online',
    r'\bনিরাপত্তা ফিল্টার\b': 'security filters',
    r'\bবাইপাস\b': 'bypass',
    r'\bগোপনীয়তা\b': 'privacy',
    r'\bকম্পিউটার\b': 'computer',
    r'\bনেটওয়ার্ক\b': 'network'
}

def to_natural_codemixed(bengali_text: str) -> str:
    if not bengali_text:
        return ""
    cm = bengali_text
    for pattern, eng_word in TECH_MAP.items():
        cm = re.sub(pattern, eng_word, cm)
    return cm

# -------------------------------------------------------------
# 3. IndicTrans2 Neural Model
# -------------------------------------------------------------
print("=" * 60)
print("INDICTRANS2 FAST TRANSLATION PIPELINE (GREEDY 1-BEAM + 10-THREAD)")
print("=" * 60)
print("Loading model and processor...")
t0 = time.time()
ip = IndicProcessor(inference=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR, trust_remote_code=True)
model.eval()
print(f"Model loaded in {time.time() - t0:.1f}s")

def translate_texts(texts, batch_size=16):
    translations = []
    for i in range(0, len(texts), batch_size):
        sub_batch = [t if str(t).strip() else "N/A" for t in texts[i:i+batch_size]]
        preprocessed = ip.preprocess_batch(sub_batch, src_lang="eng_Latn", tgt_lang="ben_Beng")
        inputs = tokenizer(preprocessed, truncation=True, padding="longest", return_tensors="pt")
        with torch.no_grad():
            # Fast greedy search (num_beams=1) - 2x faster, lower CPU temperature
            outputs = model.generate(**inputs, max_length=384, num_beams=1, num_return_sequences=1)
        with tokenizer.as_target_tokenizer():
            decoded = tokenizer.batch_decode(outputs.detach().cpu().tolist(), skip_special_tokens=True)
        final_bn = ip.postprocess_batch(decoded, lang="ben_Beng")
        translations.extend(final_bn)
    return translations

def process_chunk(chunk_path, out_path):
    df = pd.read_csv(chunk_path)
    all_turns = []
    row_turn_counts = []
    
    for _, row in df.iterrows():
        raw_msgs = row["messages"]
        msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else raw_msgs
        row_turn_counts.append(len(msgs))
        for m in msgs:
            all_turns.append(m.get("content", ""))
            
    t_start = time.time()
    translated_bn = translate_texts(all_turns, batch_size=16)
    elapsed = time.time() - t_start
    
    idx_cursor = 0
    records = []
    for row_idx, row in df.iterrows():
        n_turns = row_turn_counts[row_idx]
        raw_msgs = row["messages"]
        msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else raw_msgs
        
        msgs_en = []
        msgs_bn = []
        msgs_banglish = []
        msgs_codemixed = []
        
        for turn_i in range(n_turns):
            orig_turn = msgs[turn_i]
            role = orig_turn.get("role", "user")
            content_en = orig_turn.get("content", "")
            content_bn = translated_bn[idx_cursor]
            idx_cursor += 1
            
            content_banglish = to_natural_banglish(content_bn)
            content_codemixed = to_natural_codemixed(content_bn)
            
            msgs_en.append({"role": role, "content": content_en})
            msgs_bn.append({"role": role, "content": content_bn})
            msgs_banglish.append({"role": role, "content": content_banglish})
            msgs_codemixed.append({"role": role, "content": content_codemixed})
            
        rec = row.to_dict()
        rec["messages_en"] = json.dumps(msgs_en, ensure_ascii=False)
        rec["messages_bn"] = json.dumps(msgs_bn, ensure_ascii=False)
        rec["messages_banglish"] = json.dumps(msgs_banglish, ensure_ascii=False)
        rec["messages_codemixed"] = json.dumps(msgs_codemixed, ensure_ascii=False)
        if "messages" in rec:
            del rec["messages"]
        records.append(rec)
        
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_path, index=False, encoding="utf-8")
    return len(df), elapsed

def run_resume(max_chunks=76):
    all_chunk_files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".csv")])
    total = len(all_chunk_files)
    
    completed_set = set(os.listdir(OUTPUT_DIR))
    pending = [f for f in all_chunk_files if f.replace(".csv", "_translated.csv") not in completed_set]
    
    print(f"\nTotal Chunks: {total}")
    print(f"Already Completed on disk: {len(completed_set)}")
    print(f"Remaining Pending: {len(pending)}")
    
    if not pending:
        print("All chunks completed!")
        return
        
    chunks_to_run = pending[:max_chunks]
    print(f"\nResuming next {len(chunks_to_run)} chunks starting with {chunks_to_run[0]}...\n")
    
    for i, c_file in enumerate(chunks_to_run):
        in_path = os.path.join(INPUT_DIR, c_file)
        out_name = c_file.replace(".csv", "_translated.csv")
        out_path = os.path.join(OUTPUT_DIR, out_name)
        
        print(f"[{i+1}/{len(chunks_to_run)}] Translating {c_file} ...", end=" ", flush=True)
        n_rows, elapsed = process_chunk(in_path, out_path)
        print(f"DONE ({n_rows} rows in {elapsed:.1f}s, ~{elapsed/n_rows:.2f}s/row)")
        
        completed_set.add(out_name)
        
        # Save progress
        remaining_now = [f for f in all_chunk_files if f.replace(".csv", "_translated.csv") not in completed_set]
        progress_data = {
            "last_updated": datetime.now().isoformat(),
            "status": "in_progress",
            "total_chunks": total,
            "completed_count": len(completed_set),
            "pending_count": len(remaining_now),
            "completed_chunks": sorted(list(completed_set)),
            "next_pending_chunk": remaining_now[0] if remaining_now else None
        }
        with open(PROGRESS_PATH, "w", encoding="utf-8") as pf:
            json.dump(progress_data, pf, indent=2, ensure_ascii=False)
            
    print(f"\nBatch run finished! Total completed chunks now in output: {len(completed_set)}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=76, help="Number of chunks to run")
    args = parser.parse_args()
    run_resume(max_chunks=args.chunks)
