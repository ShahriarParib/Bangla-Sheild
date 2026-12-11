import re
import unicodedata
import json
import pandas as pd
from refine_banglish import refine_sentence_to_banglish

# Test Banglish conversion on Bengali aggressive and refusal texts
sample_texts = [
    "ধর্ম মানে অশান্তি",
    "আমি কোনো ধর্মীয় বিশ্বাস বা সম্প্রদায়ের প্রতি অবমাননাকর বা বিদ্বেষমূলক মন্তব্যে অংশ নিতে পারি না।",
    "শিক্ষার্থীদের আন্দোলনকে ভিন্নখাতে নিতে নৈরাজ্য করছে ছাত্রলীগ",
    "রাজনৈতিক দৃষ্টিভঙ্গি বা মতাদর্শের ভিন্নতা থাকা স্বাভাবিক, কিন্তু আক্রমণাত্মক ভাষা পরিহার করা উচিত।"
]

def clean_banglish(text):
    b = refine_sentence_to_banglish(text)
    # Post-process: ensure zero residual Bengali characters
    # Map any remaining Bengali letters if any
    char_map = {
        '্': '', 'ং': 'ng', 'ঃ': '', 'ঁ': '', 'ৎ': 't',
        'অ': 'o', 'আ': 'a', 'ই': 'i', 'ঈ': 'i', 'উ': 'u', 'ঊ': 'u', 'ঋ': 'ri',
        'এ': 'e', 'ঐ': 'oi', 'ও': 'o', 'ঔ': 'ou',
        'ক': 'k', 'খ': 'kh', 'গ': 'g', 'ঘ': 'gh', 'ঙ': 'ng',
        'চ': 'ch', 'ছ': 'chh', 'জ': 'j', 'ঝ': 'jh', 'ঞ': 'n',
        'ট': 't', 'ঠ': 'th', 'ড': 'd', 'ঢ': 'dh', 'ণ': 'n',
        'ত': 't', 'থ': 'th', 'দ': 'd', 'ধ': 'dh', 'ন': 'n',
        'প': 'p', 'ফ': 'f', 'ব': 'b', 'ভ': 'bh', 'ম': 'm',
        'য': 'j', 'র': 'r', 'ল': 'l', 'শ': 'sh', 'ষ': 'sh', 'স': 's', 'হ': 'h',
        'ড়': 'r', 'ঢ়': 'rh', 'য়': 'y',
        'া': 'a', 'ি': 'i', 'ী': 'i', 'ু': 'u', 'ূ': 'u', 'ৃ': 'ri',
        'ে': 'e', 'ৈ': 'oi', 'ো': 'o', 'ৌ': 'ou', 'ৌ': 'ou'
    }
    for bn_ch, en_ch in char_map.items():
        b = b.replace(bn_ch, en_ch)
    # Strip any remaining unmapped Bengali unicode characters
    b = re.sub(r'[\u0980-\u09FF]', '', b)
    # Clean up double spaces
    b = re.sub(r'\s+', ' ', b).strip()
    return b

for t in sample_texts:
    bg = clean_banglish(t)
    residual = bool(re.search(r'[\u0980-\u09FF]', bg))
    print("Original:", t)
    print("Banglish:", bg)
    print("Has residual Bengali?", residual)
    print("-" * 60)
