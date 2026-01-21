import os
import pickle
import argparse
import numpy as np
import torch
from tqdm import tqdm
from datasets import load_dataset
from unsloth import FastLanguageModel


def format_prompt(item) -> str:
    # medmcqa fields: question, opa/opb/opc/opd, cop (0-3)
    return (
        "Answer the multiple choice question.\n"
        f"Question: {item.get('question','')}\n"
        f"A: {item.get('opa','')}\n"
        f"B: {item.get('opb','')}\n"
        f"C: {item.get('opc','')}\n"
        f"D: {item.get('opd','')}\n"
        "Answer:"
    )


def get_label(cop_index: int) -> str:
    return ["A", "B", "C", "D"][int(cop_index)]


@torch.no_grad()
def process_split(
    model,
    tokenizer,
    split_name: str,
    num_samples: int,
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
    device: str,
):
    print(f"\n[Split={split_name}] Loading {num_samples} samples ...")
    dataset = load_dataset("medmcqa", split=f"{split_name}[:{num_samples}]")

    features = []
    labels = []

    skipped = 0
    shown = 0

    # 手动分 batch
    buf_items = []
    for item in dataset:
        buf_items.append(item)
        if len(buf_items) == batch_size:
            feats, labs, s, sh = run_batch(model, tokenizer, buf_items, max_length, max_new_tokens, device, shown)
            shown = sh
            skipped += s
            features.extend(feats)
            labels.extend(labs)
            buf_items = []

    if len(buf_items) > 0:
        feats, labs, s, sh = run_batch(model, tokenizer, buf_items, max_length, max_new_tokens, device, shown)
        shown = sh
        skipped += s
        features.extend(feats)
        labels.extend(labs)

    kept = len(features)
    print(f"[Split={split_name}] kept={kept}, skipped={skipped}")

    if kept == 0:
        raise RuntimeError(
            f"No features extracted for split={split_name}. "
            f"This usually means your batch generation/forward failed systematically."
        )

    X = np.stack(features).astype(np.float32)  # 强制同维度，否则直接报错
    y = np.array(labels, dtype=np.int64)
    return X, y


@torch.no_grad()
def run_batch(model, tokenizer, items, max_length, max_new_tokens, device, shown_errors):
    prompts = [format_prompt(it) for it in items]
    gts = [get_label(it["cop"]) for it in items]

    try:
        tok = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        # 每条 prompt 的真实长度（用于切分生成出的答案部分）
        prompt_lens = tok["attention_mask"].sum(dim=1).tolist()

        # 生成
        gen_ids = model.generate(
            **tok,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

        # 再 forward 提 hidden states（提取最后一层最后一个 token）
        out = model(gen_ids, output_hidden_states=True)
        last_layer = out.hidden_states[-1]  # [B, T, H]
        # 直接取每个序列的最后一个位置（包含 padding/eos 也没关系，稳定）
        vecs = last_layer[:, -1, :].detach().float().cpu().numpy()  # [B, H]

        feats = []
        labs = []

        for i in range(len(items)):
            # decode 生成的答案段：从 prompt_len 开始
            pl = int(prompt_lens[i])
            gen_text = tokenizer.decode(gen_ids[i][pl:], skip_special_tokens=True).strip()

            # 只看开头几个字符是否包含正确选项字母
            gt = gts[i]
            is_correct = 1 if gt.lower() in gen_text.lower()[:5] else 0

            feats.append(vecs[i])
            labs.append(is_correct)

        return feats, labs, 0, shown_errors

    except Exception as e:
        # 这个 batch 整体失败：打印前几个错误，便于 debug
        if shown_errors < 5:
            print("\n[BATCH ERROR]", repr(e))
            shown_errors += 1
        # batch 内全 skip
        return [], [], len(items), shown_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["debug", "full"], default="debug")
    parser.add_argument("--model_name", default="unsloth/llama-3-8b-Instruct-bnb-4bit")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--train_samples", type=int, default=None)
    parser.add_argument("--val_samples", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    # debug / full 默认参数
    if args.mode == "debug":
        train_n = args.train_samples or 32
        val_n = args.val_samples or 16
        out_path = args.out or "../data/medmcqa_features_debug.pkl"
        # debug 更激进的长度可以进一步提速
        if args.max_length > 256:
            args.max_length = 256
    else:
        train_n = args.train_samples or 2000
        val_n = args.val_samples or 500
        out_path = args.out or "../data/medmcqa_features_full.pkl"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device={device}")
    print("Loading model ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=2048,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    tokenizer.pad_token = tokenizer.eos_token  # 维持兼容性

    # 跑两份 split
    X_train, y_train = process_split(
        model, tokenizer, "train", train_n, args.batch_size, args.max_length, args.max_new_tokens, device
    )
    X_val, y_val = process_split(
        model, tokenizer, "validation", val_n, args.batch_size, args.max_length, args.max_new_tokens, device
    )

    # 基本校验：维度必须一致且非空
    print("\n[CHECK]")
    print("train_X:", X_train.shape, "train_y:", y_train.shape)
    print("val_X  :", X_val.shape, "val_y  :", y_val.shape)
    if X_train.ndim != 2 or X_val.ndim != 2:
        raise RuntimeError("X should be 2D arrays with shape [N, D].")
    if X_train.shape[1] != X_val.shape[1]:
        raise RuntimeError("Feature dim mismatch between train and val.")
    if X_train.shape[0] == 0 or X_val.shape[0] == 0:
        raise RuntimeError("Empty features extracted. Check printed batch errors above.")

    with open(out_path, "wb") as f:
        pickle.dump(
            {"train_X": X_train, "train_y": y_train, "val_X": X_val, "val_y": y_val},
            f,
        )

    print(f"\n✅ Saved features to: {out_path}")
    print("Next: run train script with the same --data path.")


if __name__ == "__main__":
    main()
