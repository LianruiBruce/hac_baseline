import os
import pickle
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import argparse

# --- 必须重新定义网络结构才能加载权重 ---
class SelectiveHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

def get_accuracy_coverage(confidence, y_true_correct, num_bins=100):
    """
    计算平滑后的 Accuracy-Coverage 曲线
    """
    # 按置信度排序
    idx = np.argsort(confidence)[::-1]
    sorted_correct = y_true_correct[idx]

    n = len(sorted_correct)
    bin_size = max(1, n // num_bins)

    coverages = []
    accuracies = []

    correct_so_far = 0

    for i in range(1, n + 1):
        correct_so_far += sorted_correct[i - 1]

        if i % bin_size == 0 or i == n:
            cov = i / n
            acc = correct_so_far / i
            coverages.append(cov)
            accuracies.append(acc)

    return coverages, accuracies


def main():
    parser = argparse.ArgumentParser()
    # 默认指向你刚刚生成的 full 文件
    parser.add_argument("--data", default="../data/medmcqa_features_full.pkl")
    parser.add_argument("--model", default="../models/selectllm_head_full.pth")
    parser.add_argument("--out_dir", default="../images")
    args = parser.parse_args()

    # 1. 加载数据
    print(f"Reading data from: {args.data}")
    with open(args.data, "rb") as f:
        data = pickle.load(f)
    
    X_val = data["val_X"]
    y_val = data["val_y"] # 1=Correct, 0=Wrong

    # 2. 加载模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_dim = X_val.shape[1]
    
    model = SelectiveHead(input_dim=input_dim).to(device)
    print(f"Loading model from: {args.model}")
    model.load_state_dict(torch.load(args.model))
    model.eval()

    # 3. 推理 (获取置信度)
    print("Running inference...")
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    with torch.no_grad():
        # 模型输出的是"这是正确答案"的概率
        confidence = model(X_val_t).cpu().numpy().flatten()

    # 4. 计算曲线
    print("Calculating Risk-Coverage curve...")
    # 计算曲线
    coverages, accuracies = get_accuracy_coverage(confidence, y_val)

    # Always-answer baseline
    always_answer_acc = np.mean(y_val)

    plt.figure(figsize=(8, 6))

    # SelectLLM 曲线
    plt.plot(
        coverages,
        accuracies,
        label='Selective Baseline (Ours)',
        linewidth=2.8,
    )

    # Always-answer 点
    plt.scatter(
        [1.0],
        [always_answer_acc],
        color='black',
        zorder=5,
        label='Always Answer'
    )

    # Random / Always-answer baseline 线
    plt.axhline(
        always_answer_acc,
        linestyle='--',
        linewidth=1.5,
        alpha=0.7,
    )

    # 标注 baseline
    plt.text(
        0.02,
        always_answer_acc + 0.01,
        f'Always Answer Acc = {always_answer_acc:.2f}',
        fontsize=10,
    )

    # 坐标与标题
    plt.xlabel('Coverage (Fraction of samples answered)', fontsize=12)
    plt.ylabel('Accuracy on answered samples', fontsize=12)
    plt.title('Accuracy–Coverage Curve (MedMCQA)', fontsize=14, fontweight='bold')

    plt.xlim(0.05, 1.0)   # 避免左侧极端噪声
    plt.ylim(
        min(accuracies) - 0.05,
        max(accuracies) + 0.05
    )

    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=11)
    plt.tight_layout()
    # 保存
    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, "risk_coverage_curve.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Plot saved to: {save_path}")
    print("Go open this image and check your baseline!")

if __name__ == "__main__":
    main()