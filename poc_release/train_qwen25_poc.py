import json
import os
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATA_PATH = "/home/ubuntu/poc_work/poc_train_sharegpt.json"
OUT_DIR = "/home/ubuntu/poc_work/qwen25_7b_bangla_safety_lora"


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = []
    for item in raw:
        msgs = []
        for c in item["conversations"]:
            role = "user" if c["from"] == "human" else "assistant"
            msgs.append({"role": role, "content": c["value"]})
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        texts.append({"text": txt})

    dataset = Dataset.from_list(texts).shuffle(seed=42)
    print(f"Loaded {len(dataset)} ShareGPT samples for training.")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=OUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        bf16=True,
        logging_steps=25,
        save_strategy="epoch",
        save_total_limit=1,
        max_length=1536,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"Training complete! Adapter saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
