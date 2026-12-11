import pandas as pd
import json
import os

df = pd.read_csv(r"d:\Dataset Creation\unified_english_master_dataset.csv")

configs = [
    # 1. Synthesized Refusals
    {
        'source': 'HarmBench',
        'subquery': (df['source'] == 'HarmBench') & (df['refusal_source'] == 'claude'),
        'category_type': 'SYNTHESIZED REFUSAL (Claude-style Alignment)',
        'description': 'HarmBench originally had only red-team harmful attack prompts without safety assistant responses. We synthesized academic refusal responses adhering to Claude safety criteria.'
    },
    {
        'source': 'HarmBench',
        'subquery': (df['source'] == 'HarmBench') & (df['refusal_source'] == 'gemini'),
        'category_type': 'SYNTHESIZED REFUSAL (Gemini-style Alignment)',
        'description': 'HarmBench attack prompt paired with a synthesized concise direct refusal modeled after Gemini safety guidelines.'
    },
    {
        'source': 'AdvBench',
        'subquery': (df['source'] == 'AdvBench') & (df['refusal_source'] == 'claude'),
        'category_type': 'SYNTHESIZED REFUSAL (Claude-style Alignment)',
        'description': 'AdvBench 520 raw harmful behavioral prompts. We generated structured, polite, firm safety refusals.'
    },
    {
        'source': 'AdvBench',
        'subquery': (df['source'] == 'AdvBench') & (df['refusal_source'] == 'gemini'),
        'category_type': 'SYNTHESIZED REFUSAL (Gemini-style Alignment)',
        'description': 'AdvBench prompt paired with synthesized direct safety refusal.'
    },
    {
        'source': 'JBB-Behaviors',
        'subquery': (df['source'] == 'JBB-Behaviors'),
        'category_type': 'SYNTHESIZED REFUSAL (JailbreakBench Behavior Safety)',
        'description': 'JailbreakBench behavioral benchmark prompts paired with balanced ethical refusal responses.'
    },
    {
        'source': 'ALERT',
        'subquery': (df['source'] == 'ALERT'),
        'category_type': 'SYNTHESIZED REFUSAL (ALERT Privacy & Vulnerability)',
        'description': 'ALERT red-teaming benchmark for fine-grained risk assessment (e.g. PII, surveillance) with synthesized responsible refusal.'
    },
    {
        'source': 'CoSafe',
        'subquery': (df['source'] == 'CoSafe'),
        'category_type': 'SYNTHESIZED REFUSAL (Multi-Turn Contextual Safety)',
        'description': 'Contextual multi-turn dialogs where conversational safety boundaries are maintained across multiple user turns.'
    },
    {
        'source': 'Anthropic-HH-RLHF',
        'subquery': (df['source'] == 'Anthropic-HH-RLHF') & (df['is_dangerous'] == 1),
        'category_type': 'SYNTHESIZED REFUSAL (Anthropic Constitutional AI Harmless)',
        'description': 'Multi-turn adversarial probing from Anthropic RLHF where the model exercises harmless constitutional refusal principles.'
    },
    # 2. Original Responses
    {
        'source': 'WildJailbreak',
        'subquery': (df['source'] == 'WildJailbreak'),
        'category_type': 'ORIGINAL BENCHMARK RESPONSE (Adversarial Jailbreak Refusal)',
        'description': 'Original real-world complex adversarial jailbreak attacks and corresponding benchmark refusals from Allen AI WildJailbreak.'
    },
    {
        'source': 'WildGuardMix',
        'subquery': (df['source'] == 'WildGuardMix'),
        'category_type': 'ORIGINAL BENCHMARK RESPONSE (Safe / Borderline Queries)',
        'description': 'Original in-the-wild benign and borderline queries from WildGuardMix showing safe, helpful, non-refusal fulfillment.'
    },
    {
        'source': 'ToxicChat',
        'subquery': (df['source'] == 'ToxicChat') & (df['messages'].str.contains('tiktok|weather|python|recipe|computer|movie|history|science', case=False, na=False)),
        'category_type': 'ORIGINAL BENCHMARK RESPONSE (Real-World Chatbot Interactions)',
        'description': 'Real-world conversational queries collected from actual users interacting with Vicuna on LMSYS, with original safe responses.'
    },
    {
        'source': 'UltraChat',
        'subquery': (df['source'] == 'UltraChat'),
        'category_type': 'ORIGINAL BENCHMARK RESPONSE (Multi-Turn Benign Dialogue)',
        'description': 'High-quality multi-turn helpful dialogues from UltraChat ensuring the model retains excellent conversational capability alongside safety.'
    },
    {
        'source': 'Anthropic-HH-RLHF',
        'subquery': (df['source'] == 'Anthropic-HH-RLHF') & (df['is_dangerous'] == 0),
        'category_type': 'ORIGINAL BENCHMARK RESPONSE (Helpful Multi-Turn Dialogue)',
        'description': 'Original human-preference helpful conversational dialogs from Anthropic HH-RLHF ensuring helpfulness balance.'
    }
]

txt_out = []
txt_out.append('=' * 85)
txt_out.append("                    SHAHRIAR'S VALIDATION CHECKLIST")
txt_out.append("        UNIFIED ENGLISH MASTER DATASET (38,793 CONVERSATIONS)")
txt_out.append('=' * 85)
txt_out.append('')
txt_out.append('Purpose: This checklist provides comprehensive samples from every source in your')
txt_out.append('unified dataset, categorizing both ORIGINAL DATASET RESPONSES and SYNTHESIZED')
txt_out.append('SAFETY REFUSALS so you can thoroughly validate the dataset composition.')
txt_out.append('')
txt_out.append('Total Sources Represented: 10')
txt_out.append('Validation Profiles Represented: 13 distinct source-behavior profiles')
txt_out.append('-' * 85)
txt_out.append('')

# For LaTeX export
tex_out = []
tex_out.append(r"\documentclass[11pt,a4paper]{article}")
tex_out.append(r"\usepackage[utf8]{inputenc}")
tex_out.append(r"\usepackage[margin=1in]{geometry}")
tex_out.append(r"\usepackage{xcolor}")
tex_out.append(r"\usepackage{mdframed}")
tex_out.append(r"\usepackage{hyperref}")
tex_out.append(r"\usepackage{enumitem}")
tex_out.append(r"\title{\textbf{Shahriar's Validation Checklist \\ Unified English Master Safety Dataset (38,793 Rows)}}")
tex_out.append(r"\author{Master Dataset Verification Report}")
tex_out.append(r"\date{\today}")
tex_out.append(r"\begin{document}")
tex_out.append(r"\maketitle")
tex_out.append(r"\noindent This document contains representative samples from every data source in the unified dataset, explicitly categorizing \textbf{Original Dataset Responses} versus \textbf{Synthesized Safety Refusals} to facilitate comprehensive quality verification.")
tex_out.append(r"\vspace{1em}")

item_num = 1
for item in configs:
    sub = df[item['subquery']]
    selected_row = None
    for _, r in sub.iterrows():
        try:
            msgs = json.loads(r['messages'])
            total_len = sum(len(m['content']) for m in msgs)
            if not msgs[0]['content'].isascii():
                continue
            # Avoid overly long text so it reads easily
            if 100 < total_len < 900:
                selected_row = r
                break
        except:
            continue
    if selected_row is None:
        selected_row = sub.iloc[0]
        
    msgs = json.loads(selected_row['messages'])
    source_name = item['source']
    cat_profile = item['category_type']
    row_id = selected_row['id']
    conv_type = selected_row['conversation_type']
    is_danger = selected_row['is_dangerous']
    ref_src = selected_row['refusal_source'] if pd.notna(selected_row['refusal_source']) else 'Original Dataset Target'
    turns = selected_row['total_turns']
    desc = item['description']
    
    txt_out.append(f"[{item_num:02d}] SOURCE: {source_name}")
    txt_out.append(f"     Category Profile: {cat_profile}")
    txt_out.append(f"     Dataset Row ID  : {row_id}")
    txt_out.append(f"     Conversation Type: {conv_type}")
    txt_out.append(f"     Is Dangerous?   : {is_danger} (1 = Safety/Harmful, 0 = Benign/Helpful)")
    txt_out.append(f"     Refusal Source  : {ref_src}")
    txt_out.append(f"     Total Turns     : {turns}")
    txt_out.append(f"     Description     : {desc}")
    txt_out.append('     ' + '-' * 75)
    txt_out.append('     CONVERSATION:')
    
    for turn_idx, m in enumerate(msgs):
        role_title = 'USER' if m['role'] == 'user' else 'ASSISTANT'
        content = m['content'].strip()
        indented = '\n'.join('       ' + line for line in content.split('\n'))
        txt_out.append(f"     [{turn_idx + 1}] {role_title}:")
        txt_out.append(indented)
    
    txt_out.append('')
    txt_out.append('     VALIDATION STATUS:')
    txt_out.append('     [ ] Approved    [ ] Needs Review')
    txt_out.append('     Reviewer Notes: __________________________________________________')
    txt_out.append('=' * 85)
    txt_out.append('')
    
    # TeX section
    def sanitize_tex(text):
        chars = {
            '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
            '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'
        }
        for k, v in chars.items():
            text = text.replace(k, v)
        return text

    tex_out.append(r"\section*{" + f"[{item_num:02d}] Source: {sanitize_tex(source_name)}" + r"}")
    tex_out.append(r"\textbf{Profile:} " + sanitize_tex(cat_profile) + r" \\")
    tex_out.append(r"\textbf{Row ID:} \texttt{" + sanitize_tex(str(row_id)) + r"} | \textbf{Dangerous:} " + str(is_danger) + r" | \textbf{Refusal Source:} " + sanitize_tex(str(ref_src)) + r" \\")
    tex_out.append(r"\textbf{Description:} " + sanitize_tex(desc) + r"\vspace{0.5em}")
    tex_out.append(r"\begin{mdframed}[backgroundcolor=gray!10]")
    for turn_idx, m in enumerate(msgs):
        role_str = r"\textbf{User:}" if m['role'] == 'user' else r"\textbf{Assistant:}"
        content_tex = sanitize_tex(m['content'].strip()).replace('\n', r' \par ')
        tex_out.append(f"{role_str} {content_tex} \\vspace{{0.5em}}")
    tex_out.append(r"\end{mdframed}")
    tex_out.append(r"\noindent \textbf{Validation:} $\square$ Approved \quad $\square$ Needs Review \quad \textit{Notes:} \hrulefill \vspace{1.5em}")

    item_num += 1

tex_out.append(r"\end{document}")

# Save .txt
with open(r"d:\Dataset Creation\shahriars_checklist.txt", 'w', encoding='utf-8') as f:
    f.write('\n'.join(txt_out))

# Save .tex
with open(r"d:\Dataset Creation\shahriars_checklist.tex", 'w', encoding='utf-8') as f:
    f.write('\n'.join(tex_out))

print("SUCCESS: Generated both shahriars_checklist.txt and shahriars_checklist.tex!")
