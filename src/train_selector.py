import os
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["debug", "full"], default="debug")
    parser.add_argument("--data", default="../data/medmcqa_features_debug.pkl")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=1024)  # 这里是 selector 的 batch，不是 LLM 的 batch
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Reading data: {args.data}")
    with open(args.data, "rb") as f:
        data = pickle.load(f)

    X_train = data["train_X"]
    y_train = data["train_y"]
    X_val = data["val_X"]
    y_val = data["val_y"]

    # 强校验，避免你之前那种 1x0 的炸法
    print("[CHECK]")
    print("train_X:", X_train.shape, "train_y:", y_train.shape)
    print("val_X  :", X_val.shape, "val_y  :", y_val.shape)

    if not (isinstance(X_train, np.ndarray) and X_train.ndim == 2 and X_train.shape[0] > 0):
        raise RuntimeError(f"Bad train_X: {type(X_train)} shape={getattr(X_train,'shape',None)}")
    if not (isinstance(X_val, np.ndarray) and X_val.ndim == 2 and X_val.shape[0] > 0):
        raise RuntimeError(f"Bad val_X: {type(X_val)} shape={getattr(X_val,'shape',None)}")
    if X_train.shape[1] != X_val.shape[1]:
        raise RuntimeError(f"Feature dim mismatch: train D={X_train.shape[1]} vs val D={X_val.shape[1]}")

    input_dim = X_train.shape[1]

    # debug / full epochs 默认
    if args.mode == "debug":
        epochs = args.epochs or 5
        out_path = args.out or "../models/selectllm_head_debug.pth"
    else:
        epochs = args.epochs or 50
        out_path = args.out or "../models/selectllm_head_full.pth"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Tensor
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_np = y_val.astype(np.float32)

    model = SelectiveHead(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    print(f"Training selector: input_dim={input_dim}, hidden_dim={args.hidden_dim}, epochs={epochs}, device={device}")

    n = X_train_t.shape[0]
    bs = min(args.batch_size, n)

    for epoch in range(epochs + 1):
        model.train()

        # minibatch SGD（比你原来一次性全量更稳，也更容易 debug）
        perm = torch.randperm(n, device=device)
        total_loss = 0.0

        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = X_train_t[idx]
            yb = y_train_t[idx]

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.shape[0]

        avg_loss = total_loss / n

        if epoch % 1 == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_t).detach().cpu().numpy().reshape(-1)
                auc = roc_auc_score(y_val_np, val_pred)
            print(f"Epoch {epoch:03d}: loss={avg_loss:.4f}, val_auc={auc:.4f}")

    torch.save(model.state_dict(), out_path)
    print(f"✅ Saved selector head to: {out_path}")


if __name__ == "__main__":
    main()
