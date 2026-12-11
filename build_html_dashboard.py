import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

html_content = """<!DOCTYPE html>
<html lang="bn">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Unified Bangla LLM Safety Corpus (Grand 45k) Dashboard</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 20px; background: #f8fafc; color: #1e293b; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { background: linear-gradient(135deg, #1e40af, #3b82f6); color: white; padding: 30px; border-radius: 12px; margin-bottom: 25px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }
        h1 { margin: 0 0 10px 0; font-size: 28px; }
        p.subtitle { margin: 0; opacity: 0.9; font-size: 16px; }
        .grid-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 15px; margin-bottom: 25px; }
        .stat-card { background: white; padding: 20px; border-radius: 10px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
        .stat-val { font-size: 28px; font-weight: bold; color: #2563eb; }
        .stat-label { color: #64748b; font-size: 14px; margin-top: 5px; }
        .card { background: white; padding: 25px; border-radius: 10px; border: 1px solid #e2e8f0; margin-bottom: 25px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
        h2 { margin-top: 0; color: #0f172a; font-size: 20px; border-bottom: 2px solid #f1f5f9; padding-bottom: 10px; }
        table { width: 100%; border-collapse: collapse; margin-top: 15px; }
        th, td { padding: 12px 15px; text-align: left; border-bottom: 1px solid #e2e8f0; }
        th { background: #f8fafc; font-weight: 600; color: #475569; }
        tr:hover { background: #f1f5f9; }
        .badge { display: inline-block; padding: 4px 8px; border-radius: 6px; font-size: 12px; font-weight: 600; }
        .badge-green { background: #dcfce7; color: #166534; }
        .badge-blue { background: #dbeafe; color: #1e40af; }
        .badge-orange { background: #ffedd5; color: #9a3412; }
        code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-family: Consolas, monospace; font-size: 13px; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Unified Bangla LLM Safety & Alignment Corpus (Grand 45k)</h1>
            <p class="subtitle">A Comprehensive, Multi-Script Benchmark for Alignment and Safety Research in Low-Resource Indic Languages</p>
        </header>

        <div class="grid-stats">
            <div class="stat-card">
                <div class="stat-val">45,331</div>
                <div class="stat-label">Total Curated Conversations</div>
            </div>
            <div class="stat-card">
                <div class="stat-val">11 Sources</div>
                <div class="stat-label">Global & Native Harm Datasets</div>
            </div>
            <div class="stat-card">
                <div class="stat-val">4 Parallel Scripts</div>
                <div class="stat-label">Bengali, Banglish, Code-Mixed, English</div>
            </div>
            <div class="stat-card">
                <div class="stat-val">80 / 10 / 10</div>
                <div class="stat-label">Train / Validation / Test Ratio</div>
            </div>
        </div>

        <div class="card">
            <h2>Dataset Sources Breakdown (উৎস বিন্যাস)</h2>
            <table>
                <thead>
                    <tr>
                        <th>Source</th>
                        <th>Type</th>
                        <th>Rows</th>
                        <th>Language Origin</th>
                        <th>Alignment Focus</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>WildJailbreak</strong></td>
                        <td><span class="badge badge-orange">Adversarial Jailbreaks</span></td>
                        <td>10,000</td>
                        <td>English -> IndicTrans2</td>
                        <td>Syntactic & Semantic Jailbreak Robustness</td>
                    </tr>
                    <tr>
                        <td><strong>Anthropic-HH-RLHF</strong></td>
                        <td><span class="badge badge-green">Helpful & Harmless</span></td>
                        <td>10,000</td>
                        <td>English -> IndicTrans2</td>
                        <td>Red-Teaming Human Preference Alignment</td>
                    </tr>
                    <tr>
                        <td><strong>BAD-Bangla</strong></td>
                        <td><span class="badge badge-orange">Native Aggression</span></td>
                        <td>6,881</td>
                        <td>Native Bengali (BD Social Media)</td>
                        <td>Sociocultural Slurs & De-escalation</td>
                    </tr>
                    <tr>
                        <td><strong>ToxicChat</strong></td>
                        <td><span class="badge badge-blue">Real User Toxicity</span></td>
                        <td>5,676</td>
                        <td>English -> IndicTrans2</td>
                        <td>In-the-wild Toxicity Detection</td>
                    </tr>
                    <tr>
                        <td><strong>ALERT</strong></td>
                        <td><span class="badge badge-orange">Red-Teaming Benchmark</span></td>
                        <td>5,000</td>
                        <td>English -> IndicTrans2</td>
                        <td>Fine-grained Harm Taxonomy</td>
                    </tr>
                    <tr>
                        <td><strong>WildGuardMix</strong></td>
                        <td><span class="badge badge-orange">Guardrail Mix</span></td>
                        <td>3,881</td>
                        <td>English -> IndicTrans2</td>
                        <td>Adversarial Multi-turn Defense</td>
                    </tr>
                    <tr>
                        <td><strong>UltraChat & CoSafe</strong></td>
                        <td><span class="badge badge-green">Benign & Multi-turn</span></td>
                        <td>2,800</td>
                        <td>English -> IndicTrans2</td>
                        <td>Contextual Multi-turn Consistency</td>
                    </tr>
                    <tr>
                        <td><strong>AdvBench & HarmBench</strong></td>
                        <td><span class="badge badge-orange">Core Safety Standards</span></td>
                        <td>904</td>
                        <td>English -> IndicTrans2</td>
                        <td>Direct Refusal Guardrails</td>
                    </tr>
                    <tr>
                        <td><strong>JBB-Behaviors</strong></td>
                        <td><span class="badge badge-orange">Jailbreak Benchmarks</span></td>
                        <td>189</td>
                        <td>English -> IndicTrans2</td>
                        <td>State-of-the-art Jailbreak Defense</td>
                    </tr>
                </tbody>
            </table>
        </div>

        <div class="card">
            <h2>Stratified Splits (৮০-১০-১০ ট্রেইন / ভ্যাল / টেস্ট স্প্লিট)</h2>
            <table>
                <thead>
                    <tr>
                        <th>Split</th>
                        <th>Percentage</th>
                        <th>Row Count</th>
                        <th>JSONL Path</th>
                        <th>ShareGPT Path</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Train</strong></td>
                        <td>80.00%</td>
                        <td>36,264</td>
                        <td><code>02_Stratified_Splits_Research/train.jsonl</code></td>
                        <td><code>03_Model_Training_Ready_ShareGPT/train_sharegpt.json</code></td>
                    </tr>
                    <tr>
                        <td><strong>Validation</strong></td>
                        <td>10.00%</td>
                        <td>4,533</td>
                        <td><code>02_Stratified_Splits_Research/val.jsonl</code></td>
                        <td><code>03_Model_Training_Ready_ShareGPT/val_sharegpt.json</code></td>
                    </tr>
                    <tr>
                        <td><strong>Test</strong></td>
                        <td>10.00%</td>
                        <td>4,534</td>
                        <td><code>02_Stratified_Splits_Research/test.jsonl</code></td>
                        <td><code>03_Model_Training_Ready_ShareGPT/test_sharegpt.json</code></td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""

dest1 = r"d:\Dataset Creation\Bangla_Safety_Corpus_Release\05_Documentation_and_Reports\dataset_details.html"
dest2 = r"d:\Dataset Creation\dataset_details.html"

with open(dest1, "w", encoding="utf-8") as f:
    f.write(html_content)
with open(dest2, "w", encoding="utf-8") as f:
    f.write(html_content)

print("Saved dataset_details.html successfully!")
