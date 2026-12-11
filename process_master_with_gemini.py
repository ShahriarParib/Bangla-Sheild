import os
import sys
import json
import time
import requests

sys.stdout.reconfigure(encoding='utf-8')

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = "gemini-3.1-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={API_KEY}"

MASTER_JSONL = r"d:\Dataset Creation\grand_bangla_safety_master_45k.jsonl"
OUTPUT_JSONL = r"d:\Dataset Creation\grand_bangla_safety_master_45k_llm.jsonl"

SYSTEM_PROMPT = """You are an expert native Bangladeshi linguist and urban speaker.
For each provided Bengali dialog turn, convert the text into:
1. 'banglish': Natural, smooth colloquial Avro Banglish as typed by real people on Messenger/Facebook/WhatsApp in Bangladesh (e.g. keno, kivabe, shobcheye, rajnoitik, alochonay, jorito, 5-ti, tothyo, korte, bolbo). No artificial rules, no broken characters.
2. 'codemixed': Realistic modern urban Dhaka code-mixed Bengali (natural blend of everyday English loanwords/technical terms like 'special equipment', 'personal safety', 'detailed instructions', 'conflict resolution', 'fake news' with Bengali grammar).

Input format: A JSON list of items, each with {"idx": int, "role": str, "content": str}.
Output format: Return ONLY a valid JSON list of items with [{"idx": int, "banglish": str, "codemixed": str}]. No markdown formatting, no explanations."""

def call_gemini_batch(batch_items, max_retries=5):
    payload = {
        "contents": [{
            "parts": [
                {"text": SYSTEM_PROMPT + "\n\nInput dialog items:\n" + json.dumps(batch_items, ensure_ascii=False)}
            ]
        }],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }
    
    for attempt in range(max_retries):
        try:
            resp = requests.post(URL, json=payload, timeout=40)
            if resp.status_code == 200:
                raw_text = resp.json()['candidates'][0]['content']['parts'][0]['text'].strip()
                return json.loads(raw_text)
            elif resp.status_code == 429:
                wait_time = (attempt + 1) * 15
                print(f"[Rate Limit 429] Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            elif resp.status_code >= 500:
                print(f"[Server Error {resp.status_code}] Retrying in 5s...")
                time.sleep(5)
            else:
                print(f"[API Error {resp.status_code}]: {resp.text}")
                time.sleep(5)
        except Exception as e:
            print(f"[Request Exception]: {e}. Retrying in 5s...")
            time.sleep(5)
    return None

def process_master_dataset(limit=None):
    # 1. Determine already processed record IDs for resume
    processed_ids = set()
    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        processed_ids.add(record['id'])
                    except Exception:
                        pass
    print(f"Resuming Master Processing. Already processed: {len(processed_ids)} records.")
    
    # 2. Open input and output files
    with open(MASTER_JSONL, 'r', encoding='utf-8') as infile, \
         open(OUTPUT_JSONL, 'a', encoding='utf-8') as outfile:
        
        batch_records = []
        batch_turns = []
        turn_map = [] # list of (record_idx, turn_idx)
        
        count = 0
        total_in_batch = 0
        
        for line_num, line in enumerate(infile):
            if not line.strip():
                continue
            record = json.loads(line)
            rec_id = record['id']
            
            if rec_id in processed_ids:
                continue
                
            messages_bn = json.loads(record['messages_bn']) if isinstance(record['messages_bn'], str) else record['messages_bn']
            
            batch_records.append(record)
            for t_idx, turn in enumerate(messages_bn):
                idx = len(batch_turns)
                batch_turns.append({
                    "idx": idx,
                    "role": turn.get("role", "user"),
                    "content": turn.get("content", "")
                })
                turn_map.append((len(batch_records) - 1, t_idx))
            
            # Send batch every ~10 records (usually 20 turns)
            if len(batch_records) >= 10:
                print(f"\nProcessing batch: {len(batch_records)} records ({len(batch_turns)} turns)...")
                llm_results = call_gemini_batch(batch_turns)
                
                if llm_results:
                    # Map results back
                    res_by_idx = {item['idx']: item for item in llm_results if 'idx' in item}
                    
                    # Prepare updated records
                    for r_idx, rec in enumerate(batch_records):
                        msgs_bn = json.loads(rec['messages_bn']) if isinstance(rec['messages_bn'], str) else rec['messages_bn']
                        msgs_bgl = []
                        msgs_cmx = []
                        
                        for t_idx, turn in enumerate(msgs_bn):
                            global_idx = [i for i, (r, t) in enumerate(turn_map) if r == r_idx and t == t_idx][0]
                            res = res_by_idx.get(global_idx, {})
                            
                            bgl_text = res.get('banglish', turn.get('content', ''))
                            cmx_text = res.get('codemixed', turn.get('content', ''))
                            
                            msgs_bgl.append({'role': turn.get('role', 'user'), 'content': bgl_text})
                            msgs_cmx.append({'role': turn.get('role', 'user'), 'content': cmx_text})
                            
                        rec['messages_banglish'] = json.dumps(msgs_bgl, ensure_ascii=False)
                        rec['messages_codemixed'] = json.dumps(msgs_cmx, ensure_ascii=False)
                        
                        outfile.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        outfile.flush()
                        processed_ids.add(rec['id'])
                        count += 1
                        
                    print(f" Saved. Total completed: {len(processed_ids)} / 45,331 records.")
                else:
                    print(" Failed to get response for batch. Skipping to preserve integrity.")
                
                # Reset batch
                batch_records = []
                batch_turns = []
                turn_map = []
                
                # Respect rate limit (14 RPM -> ~4.2s per request)
                time.sleep(4.2)
                
                if limit and count >= limit:
                    print(f"Reached test limit of {limit} records.")
                    break

if __name__ == "__main__":
    test_limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    process_master_dataset(limit=test_limit)
