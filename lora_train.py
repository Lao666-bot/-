"""
智能家居控制 LLM 微调脚本 v2（GPU 版）
==============================================
基于 Qwen3.5-0.8B + QLoRA (4-bit) 进行 LoRA 微调
技术栈：peft 0.19+ / transformers 5.x / trl 1.x / bitsandbytes / torch nightly cu128

用法：
    conda activate llm_micro
    python lora_train.py

训练完成后输出：
    ./smart_home_lora/lora_adapter/   → LoRA 适配器权重
    ./smart_home_lora/merged_model/   → 合并后的完整模型（FP16，可直接推理）
"""

import os
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig

# ── 路径配置 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Qwen3.5-0.8B")
DATA_PATH = os.path.join(BASE_DIR, "mixed_train_data.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "smart_home_lora")

# ── GPU 检查 ──
print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ── 1. 加载 Tokenizer ──
print(f"\n[INFO] 加载 Tokenizer: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print(f"[INFO] 词表大小: {len(tokenizer)}")

# ── 2. 4-bit 量化配置 ──
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("[INFO] 加载模型 (4-bit QLoRA + Flash-Attention-2)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
)
model.config.use_cache = False  # 训练时关闭 KV cache

# ── 3. 准备 k-bit 训练 + 配置 LoRA ──
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── 4. 加载智能家居数据集 ──
import json as _json
print(f"\n[INFO] 加载数据集: {DATA_PATH}")
with open(DATA_PATH, "r", encoding="utf-8") as _f:
    _raw = _json.load(_f)
dataset = Dataset.from_list(_raw)
print(f"[INFO] 数据集大小: {len(dataset)} 条")


def formatting_func(example):
    """将 messages 格式转为模型输入文本。"""
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


dataset = dataset.map(formatting_func)

# 预览第一条
print("\n[INFO] 数据预览:")
print(dataset[0]["text"][:400])
print("...\n")

# ── 5. 训练参数（trl 1.x 用 SFTConfig）──
# 645条数据 × 15 epochs ≈ 600 次训练，约5-8分钟
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=15,                      # 数据量增大，适当减少 epochs
    per_device_train_batch_size=4,            # 0.8B 小模型，batch 可加大
    gradient_accumulation_steps=4,            # 有效 batch = 4*4 = 16
    learning_rate=3e-4,                       # 数据多可以稍高学习率
    warmup_steps=5,
    logging_steps=5,
    save_strategy="epoch",
    fp16=False,
    bf16=True,
    optim="adamw_torch",
    report_to="none",
    lr_scheduler_type="cosine",
    dataloader_drop_last=True,
    dataset_text_field="text",
    max_length=512,
    packing=True,                             # 打包提升训练效率
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=sft_config,
    processing_class=tokenizer,
)

# ── 6. 开始训练 ──
print("=" * 55)
print("  智能家居控制模型 — 开始训练")
print(f"  模型: Qwen3.5-0.8B + LoRA r=16 (4-bit QLoRA)")
print(f"  数据: {len(dataset)} 条 | Epochs: 15")
print(f"  Batch: 4 x GradAccum: 4 (有效 batch=16)")
print(f"  输出: 设备控制 JSON + 自然语言对话 (混合模式)")
print(f"  注册表: event_registry.json")
print("=" * 55)

trainer.train()

# ── 7. 保存 LoRA 适配器 ──
adapter_path = os.path.join(OUTPUT_DIR, "lora_adapter")
print(f"\n[INFO] 保存 LoRA 适配器: {adapter_path}")
model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)

# ── 8. 合并 LoRA → 基座（FP16，端侧部署用）──
merged_path = os.path.join(OUTPUT_DIR, "merged_model")
print(f"[INFO] 合并 LoRA → 基座: {merged_path}")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
peft_model = PeftModel.from_pretrained(base_model, adapter_path)
merged_model = peft_model.merge_and_unload()
merged_model.save_pretrained(merged_path)
tokenizer.save_pretrained(merged_path)

print("\n" + "=" * 55)
print("  训练完成!")
print(f"  LoRA:   {adapter_path}/")
print(f"  Merged: {merged_path}/")
print("=" * 55)
