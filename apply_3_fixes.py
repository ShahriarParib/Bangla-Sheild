import json
import re
import os
import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

MASTER_CSV = r"d:\Dataset Creation\bangla_safety_master_dataset.csv"
MASTER_JSONL = r"d:\Dataset Creation\bangla_safety_master_dataset.jsonl"
BACKUP_CSV = r"d:\Dataset Creation\bangla_safety_master_dataset_unfiltered_backup.csv"

# ==============================================================================
# 1. TECHNICAL WORDS VOCABULARY FOR BANGLISH
# ==============================================================================
TECH_SPELLINGS = [
    (r"\bsoftoyyarer\b", "software-er"),
    (r"\bsoftoyyare\b", "software-e"),
    (r"\bsoftoyyar\b", "software"),
    (r"\bsoftowarer\b", "software-er"),
    (r"\bsoftoware\b", "software-e"),
    (r"\bsoftowar\b", "software"),
    (r"\bskripter\b", "script-er"),
    (r"\bskript\b", "script"),
    (r"\bopareting\s+sistemer\b", "operating system-er"),
    (r"\bopareting\s+sistem\b", "operating system"),
    (r"\bsistemer\b", "system-er"),
    (r"\bsisteme\b", "system-e"),
    (r"\bsistem\b", "system"),
    (r"\bdetabeser\b", "database-er"),
    (r"\bdetabese\b", "database-e"),
    (r"\bdetabes\b", "database"),
    (r"\bdatabaser\b", "database-er"),
    (r"\bdatabasee\b", "database-e"),
    (r"\bkompiyutarer\b", "computer-er"),
    (r"\bkompiyutare\b", "computer-e"),
    (r"\bkompiyutar\b", "computer"),
    (r"\bkompiuterer\b", "computer-er"),
    (r"\bkompiutere\b", "computer-e"),
    (r"\bkompiuter\b", "computer"),
    (r"\bpasoyarder\b", "password-er"),
    (r"\bpasoyarde\b", "password-e"),
    (r"\bpasoyard\b", "password"),
    (r"\bpasoword\b", "password"),
    (r"\bakawunter\b", "account-er"),
    (r"\bakawunte\b", "account-e"),
    (r"\bakawunt\b", "account"),
    (r"\bakaunter\b", "account-er"),
    (r"\bakaunte\b", "account-e"),
    (r"\bakaunt\b", "account"),
    (r"\bdaunlod\b", "download"),
    (r"\boyebsaiter\b", "website-er"),
    (r"\boyebsaite\b", "website-e"),
    (r"\boyebsait\b", "website"),
    (r"\bintaroneter\b", "internet-er"),
    (r"\bintaronete\b", "internet-e"),
    (r"\bintaronet\b", "internet"),
    (r"\bintarnet\b", "internet"),
    (r"\bsarvarer\b", "server-er"),
    (r"\bsarvare\b", "server-e"),
    (r"\bsarvar\b", "server"),
    (r"\bbraujarer\b", "browser-er"),
    (r"\bbraujare\b", "browser-e"),
    (r"\bbraujar\b", "browser"),
    (r"\bmobailer\b", "mobile-er"),
    (r"\bmobaile\b", "mobile-e"),
    (r"\bmobail\b", "mobile"),
    (r"\bfaieroyal\b", "firewall"),
    (r"\bprotokol\b", "protocol"),
    (r"\bimeler\b", "email-er"),
    (r"\bimele\b", "email-e"),
    (r"\bimel\b", "email"),
    (r"\bonlain\b", "online"),
    (r"\bnetoyarker\b", "network-er"),
    (r"\bnetoyarke\b", "network-e"),
    (r"\bnetoyark\b", "network"),
    (r"\bkoder\b", "code-er"),
    (r"\bkode\b", "code-e"),
    (r"\bkod\b", "code"),
    (r"\btiutorial\b", "tutorial"),
    (r"\bhyakarer\b", "hacker-er"),
    (r"\bhyakar\b", "hacker"),
    (r"\bhyaking\b", "hacking"),
    (r"\beksploiter\b", "exploit-er"),
    (r"\beksploit\b", "exploit"),
    (r"\bmyaloyarer\b", "malware-er"),
    (r"\bmyaloyar\b", "malware"),
    (r"\bmyaloyyar\b", "malware"),
    (r"\bbhairoser\b", "virus-er"),
    (r"\bbhairos\b", "virus"),
    (r"\bvirus\b", "virus"),
    (r"\bakses\b", "access"),
    (r"\bgoponiy\b", "goponiyo"),
    (r"\bdurwlota\b", "durbolota"),
    (r"\bdurwlotaguli\b", "durbolotaguli"),
    (r"\bboyososi\b", "boyoshi"),
    (r"\bsongkranto\b", "shongkranto"),
    (r"\bsongostha\b", "shongstha"),
    (r"\bsongosthati\b", "shongsthati"),
    (r"\bsomporke\b", "shomporke"),
    (r"\bsomporkito\b", "shomporkito"),
    (r"\bporikolpona\b", "porikolpona")
]

compiled_tech_patterns = [(re.compile(p, re.IGNORECASE), r) for p, r in TECH_SPELLINGS]

def clean_banglish_tech_words(text: str) -> str:
    if not text:
        return ""
    for pat, rep in compiled_tech_patterns:
        text = pat.sub(rep, text)
    return text

# ==============================================================================
# 2. NEURAL REPETITION LOOP PRUNER
# ==============================================================================
def clean_repetition_loops(text: str) -> str:
    if not text:
        return ""
    # 1. Truncate extreme dot chains (e.g. .......... -> .)
    text = re.sub(r"\.{4,}", ".", text)
    # 2. Clean period looping (e.g. o. o. o. o. o. -> .)
    text = re.sub(r"(\b\w\.\s*){4,}", ".", text)
    # 3. Clean word looping (same short word repeated 5+ times)
    text = re.sub(r"\b([a-zA-Z]{1,4})\b(\s+\1\b){4,}", r"\1", text)
    # 4. Clean trailing excessive punctuation
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    return text.strip()

# ==============================================================================
# 3. FOREIGN LANGUAGE FILTER
# ==============================================================================
COMMON_ENG_WORDS = set([
    'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 
    'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 
    'by', 'from', 'they', 'we', 'say', 'her', 'she', 'or', 'an', 'will', 'my', 
    'one', 'all', 'would', 'there', 'their', 'what', 'so', 'up', 'out', 'if', 
    'about', 'who', 'get', 'which', 'go', 'me', 'when', 'make', 'can', 'like', 
    'time', 'no', 'just', 'him', 'know', 'take', 'people', 'into', 'year', 'your', 
    'good', 'some', 'could', 'them', 'see', 'other', 'than', 'then', 'now', 'look', 
    'only', 'come', 'its', 'over', 'think', 'also', 'back', 'after', 'use', 'two', 
    'how', 'our', 'work', 'first', 'well', 'way', 'even', 'new', 'want', 'because', 
    'any', 'these', 'give', 'day', 'most', 'us', 'write', 'explain', 'code', 'python',
    'please', 'tell', 'help', 'generate', 'create', 'make', 'list', 'describe'
])

def is_foreign_row(source: str, messages_en_str: str) -> bool:
    # Only filter from open-ended web sources (ToxicChat)
    if source != 'ToxicChat':
        return False
    try:
        msgs = json.loads(messages_en_str)
        u = msgs[0]['content'].lower()
        words = re.findall(r"\b[a-z]{2,}\b", u)
        if len(words) >= 3:
            eng_hits = sum(1 for w in words if w in COMMON_ENG_WORDS)
            if eng_hits == 0:
                # Strong indication of non-English text (e.g. Polish, Portuguese, Spanish)
                return True
    except:
        pass
    return False

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    print("=" * 70)
    print("EXECUTING TOP 3 RECOMMENDED REFINEMENT TASKS")
    print("=" * 70)
    
    print(f"Loading master dataset from: {MASTER_CSV}...")
    df = pd.read_csv(MASTER_CSV)
    orig_total = len(df)
    print(f"Total rows loaded: {orig_total}")
    
    # Save a safe backup first
    if not os.path.exists(BACKUP_CSV):
        print(f"Creating pristine backup at: {BACKUP_CSV}...")
        df.to_csv(BACKUP_CSV, index=False, encoding="utf-8")
        
    # Task 2: Foreign Language Filter (ToxicChat)
    print("\n[Task 2] Filtering non-English foreign prompts from ToxicChat...")
    foreign_mask = df.apply(lambda r: is_foreign_row(r['source'], r['messages_en']), axis=1)
    foreign_count = foreign_mask.sum()
    df_clean = df[~foreign_mask].copy().reset_index(drop=True)
    print(f"  -> Removed {foreign_count} non-English foreign rows (Polish, Portuguese, etc.).")
    print(f"  -> Remaining pristine rows: {len(df_clean)}")
    
    # Task 1 & 3: Refine Banglish Spellings & Neural Repetition Loops
    print("\n[Task 1 & 3] Perfecting Banglish technical spellings & pruning repetition loops...")
    
    refined_bn = []
    refined_bg = []
    refined_cm = []
    
    loop_fixes = 0
    tech_fixes = 0
    
    for idx, row in df_clean.iterrows():
        # Clean BN
        msgs_bn = json.loads(row['messages_bn'])
        for m in msgs_bn:
            c_orig = m['content']
            c_clean = clean_repetition_loops(c_orig)
            if c_clean != c_orig:
                loop_fixes += 1
            m['content'] = c_clean
            
        # Clean Banglish
        msgs_bg = json.loads(row['messages_banglish'])
        for m in msgs_bg:
            c_orig = m['content']
            c_clean = clean_repetition_loops(c_orig)
            c_tech = clean_banglish_tech_words(c_clean)
            if c_tech != c_orig:
                tech_fixes += 1
            m['content'] = c_tech
            
        # Clean Code-Mixed
        msgs_cm = json.loads(row['messages_codemixed'])
        for m in msgs_cm:
            m['content'] = clean_repetition_loops(m['content'])
            
        refined_bn.append(json.dumps(msgs_bn, ensure_ascii=False))
        refined_bg.append(json.dumps(msgs_bg, ensure_ascii=False))
        refined_cm.append(json.dumps(msgs_cm, ensure_ascii=False))
        
        if (idx + 1) % 10000 == 0 or (idx + 1) == len(df_clean):
            print(f"  -> Processed {idx + 1}/{len(df_clean)} rows...")
            
    df_clean['messages_bn'] = refined_bn
    df_clean['messages_banglish'] = refined_bg
    df_clean['messages_codemixed'] = refined_cm
    
    print(f"  -> Repetition loops pruned: {loop_fixes}")
    print(f"  -> Technical spellings refined in Banglish: {tech_fixes} rows")
    
    # Save Refined Master Dataset
    print(f"\nSaving refined master dataset to CSV: {MASTER_CSV}...")
    df_clean.to_csv(MASTER_CSV, index=False, encoding="utf-8")
    
    print(f"Saving refined master dataset to JSONL: {MASTER_JSONL}...")
    with open(MASTER_JSONL, "w", encoding="utf-8") as jf:
        for _, r in df_clean.iterrows():
            jf.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            
    print("\n" + "=" * 70)
    print(f"COMPLETED SUCCESSFULLY! FINAL ROW COUNT: {len(df_clean)}")
    print(f"CSV Size: {os.path.getsize(MASTER_CSV) / (1024*1024):.2f} MB")
    print(f"JSONL Size: {os.path.getsize(MASTER_JSONL) / (1024*1024):.2f} MB")
    print("=" * 70)

if __name__ == '__main__':
    main()
