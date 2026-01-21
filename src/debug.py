import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
import numpy as np

# --- 极速调试模式 (只跑1条) ---
MODEL_NAME = "unsloth/llama-3-8b-Instruct-bnb-4bit"

print("1. Loading Model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_NAME,
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)
tokenizer.pad_token = tokenizer.eos_token

print("2. Loading 1 Sample...")
dataset = load_dataset("medmcqa", split="validation[:1]", trust_remote_code=True)
item = dataset[0]

prompt = f"Question: {item['question']}\nAnswer:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("3. Generating...")
# 步骤 A: 生成
with torch.no_grad():
    outputs_ids = model.generate(
        **inputs, 
        max_new_tokens=5, 
        pad_token_id=tokenizer.eos_token_id,
        use_cache=True
    )

print("4. Forward Passing (Extracting features)...")
# 步骤 B: 回看 (这就是之前一直失败的地方)
with torch.no_grad():
    # 强制要求输出 hidden_states
    forward_out = model(outputs_ids, output_hidden_states=True)

    # --- 诊断打印 ---
    print(f"   [Diagnosis] Output Type: {type(forward_out)}")
    
    if forward_out.hidden_states is None:
        print("   [CRITICAL FAIL] hidden_states is None!")
        # 尝试另一种 Unsloth 可能的路径
        print("   [Attempt] Trying model.model(...) access...")
        exit()
    else:
        print(f"   [Success] hidden_states is present.")
        print(f"   [Info] Number of layers: {len(forward_out.hidden_states)}")
        
        # 尝试提取最后一层
        last_layer = forward_out.hidden_states[-1]
        print(f"   [Info] Last layer shape: {last_layer.shape}")

print("5. Debug Finished Successfully.")