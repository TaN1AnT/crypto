import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SeqDataset(Dataset):
    def __init__(self, X_3d, Y_2d):
        self.X = X_3d.astype(np.float32)
        self.Y = Y_2d.astype(np.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.Y[i]

class LSTMForecast(nn.Module):
    def __init__(self, n_features, hidden=128, layers=2, dropout=0.2, n_out=3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def train_lstm(X_tr, Y_tr, X_val, Y_val, cfg: dict, out_path: str):
    import math
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMForecast(X_tr.shape[-1], cfg["hidden_size"], cfg["num_layers"], cfg["dropout"], Y_tr.shape[1]).to(device)
    tr = DataLoader(SeqDataset(X_tr, Y_tr), batch_size=cfg["batch_size"], shuffle=True)
    va = DataLoader(SeqDataset(X_val, Y_val), batch_size=cfg["batch_size"], shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()
    best_val, best_state = float("inf"), None
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        model.eval(); vals = []
        with torch.no_grad():
            for xb, yb in va:
                xb, yb = xb.to(device), yb.to(device)
                vals.append(loss_fn(model(xb), yb).item())
        v = float(np.mean(vals))
        if v < best_val: best_val, best_state = v, model.state_dict()
    if best_state: model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "n_features": X_tr.shape[-1], "n_out": Y_tr.shape[1], "cfg": cfg}, out_path)
    return model


def predict_lstm(bundle_path: str, X):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(bundle_path, map_location=device)
    model = LSTMForecast(ckpt["n_features"], ckpt["cfg"]["hidden_size"], ckpt["cfg"]["num_layers"], ckpt["cfg"]["dropout"], ckpt["n_out"]).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    X = torch.tensor(X.astype(np.float32), device=device)
    with torch.no_grad(): out = model(X).cpu().numpy()
    return out
