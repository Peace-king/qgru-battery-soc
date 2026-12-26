"""State-of-charge (SOC) estimation on the Oxford battery dataset: GRU vs hybrid quantum GRU (QGRU).

Usage: python qgru_soc.py path/to/Oxford_Battery_Degradation_Dataset_1.mat
The 4-qubit circuit is simulated with PennyLane (default.qubit); no quantum hardware is used.
"""
import argparse
import random

import numpy as np
import pandas as pd
import pennylane as qml
import scipy.io as sio
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data", help="path to the Oxford .mat file")
parser.add_argument("--seeds", type=int, nargs="+", default=[42])
parser.add_argument("--epochs", type=int, default=60)
args = parser.parse_args()

DOWNSAMPLE_SECONDS, WINDOW = 5, 12          # 12 x 5 s = 60 s of history
FEATURES, TARGET = ["voltage", "current", "temperature"], "SOC"
TRAIN_UNITS = ["Cell1", "Cell2", "Cell3", "Cell4", "Cell5"]
VAL_UNITS, TEST_UNITS = ["Cell6"], ["Cell7", "Cell8"]
PATIENCE, MIN_DELTA, BATCH_SIZE, LEARNING_RATE, DROPOUT = 10, 1e-6, 128, 1e-3, 0.2
N_QUBITS, N_LAYERS = 4, 2

# ---------- data ----------
mat = sio.loadmat(args.data, squeeze_me=True, struct_as_record=False)
cells = sorted([k for k in mat if k.startswith("Cell")], key=lambda x: int(x[4:]))
print("Cells:", cells)


def field_names(obj):
    names = getattr(obj, "_fieldnames", None)
    return list(names) if names is not None else list(vars(obj).keys())


frames = []
for cell_name in cells:
    cell = mat[cell_name]
    cycle_names = sorted(
        [n for n in field_names(cell) if n.startswith("cyc")],
        key=lambda x: int(x[3:])
    )
    for cyc in cycle_names:
        cycle = getattr(cell, cyc)
        if not hasattr(cycle, "C1dc"):
            continue
        d = cycle.C1dc
        try:
            t, v, q, T = (np.asarray(getattr(d, k), dtype=float).ravel() for k in ("t", "v", "q", "T"))
        except Exception:
            continue
        n = min(len(t), len(v), len(q), len(T))
        if n < 10:
            continue
        frames.append(pd.DataFrame({
            "unit": cell_name,
            "profile": cyc,
            "episode": f"{cell_name}/{cyc}",
            "time_days": t[:n],
            "voltage": v[:n],
            "charge": q[:n],
            "temperature": T[:n],
        }))

raw_df = pd.concat(frames, ignore_index=True)
print("Raw rows:", len(raw_df), "| episodes (discharge cycles):", raw_df["episode"].nunique())

def process_oxford_episode(g):
    g = g.sort_values("time_days").copy()
    g["time_seconds"] = (g["time_days"] - g["time_days"].iloc[0]) * 86400.0
    g = g.drop_duplicates("time_seconds")

    q = g["charge"].to_numpy()
    # sign-robust: discharged charge grows from 0 regardless of logging convention
    sign = -1.0 if q[-1] < q[0] else 1.0
    discharged = (q - q[0]) * sign                       # mAh
    capacity = discharged.max()
    g["capacity_mAh"] = capacity
    g["SOC"] = np.clip(100.0 * (1.0 - discharged / capacity), 0, 100) if capacity > 0 else np.nan

    dt = np.diff(g["time_seconds"].to_numpy(), prepend=np.nan)
    dq = np.diff(discharged, prepend=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        current = dq / dt * 3.6                          # mAh/s -> A, positive = discharge
    current[~np.isfinite(current)] = np.nan
    g["current"] = pd.Series(current, index=g.index).interpolate().bfill().ffill()
    return g


processed = []
for _, g in raw_df.groupby("episode", sort=False):
    processed.append(process_oxford_episode(g))
model_df = pd.concat(processed, ignore_index=True)
bad = model_df.groupby("episode")["capacity_mAh"].first()
bad = bad[bad < 50].index
if len(bad):
    print(f"Dropping {len(bad)} episode(s) with <50 mAh discharged:", list(bad))
    model_df = model_df[~model_df["episode"].isin(bad)]

def downsample(df):
    df = df.copy()
    df["bin"] = (df["time_seconds"] / DOWNSAMPLE_SECONDS).round().astype(int)
    out = df.groupby(["episode", "bin"], as_index=False, sort=False).agg(
        unit=("unit", "first"),
        profile=("profile", "first"),
        time_seconds=("time_seconds", "mean"),
        voltage=("voltage", "mean"),
        current=("current", "mean"),
        temperature=("temperature", "mean"),
        SOC=("SOC", "mean"),
    )
    return out.sort_values(["episode", "time_seconds"]).reset_index(drop=True)

data_5s = downsample(model_df)
train_df = data_5s[data_5s["unit"].isin(TRAIN_UNITS)].copy()
val_df = data_5s[data_5s["unit"].isin(VAL_UNITS)].copy()
test_df = data_5s[data_5s["unit"].isin(TEST_UNITS)].copy()

# scalers are fitted on the training cells only
feature_scaler = StandardScaler().fit(train_df[FEATURES])
target_scaler = StandardScaler().fit(train_df[[TARGET]])


def scale(df):
    out = df.copy()
    out[FEATURES] = feature_scaler.transform(df[FEATURES])
    out["target_scaled"] = target_scaler.transform(df[[TARGET]]).ravel()
    return out

train_s, val_s, test_s = scale(train_df), scale(val_df), scale(test_df)


def make_windows(df, stride=1):
    Xs, ys, ysoc, metas = [], [], [], []
    for _, g in df.groupby("episode", sort=False):
        g = g.sort_values("time_seconds")
        if len(g) < WINDOW:
            continue
        f = g[FEATURES].to_numpy(np.float32)
        w = np.lib.stride_tricks.sliding_window_view(f, WINDOW, axis=0).transpose(0, 2, 1)
        idx = np.arange(0, len(w), stride)
        Xs.append(w[idx])
        ys.append(g["target_scaled"].to_numpy(np.float32)[WINDOW - 1:][idx])
        ysoc.append(g[TARGET].to_numpy(np.float64)[WINDOW - 1:][idx])
        metas.append(g.iloc[WINDOW - 1:].iloc[idx][["episode", "unit", "profile", "time_seconds"]])
    return (np.ascontiguousarray(np.concatenate(Xs)), np.concatenate(ys),
            np.concatenate(ysoc), pd.concat(metas, ignore_index=True))

X_train, y_train, _, _ = make_windows(train_s)
X_val, y_val, _, _ = make_windows(val_s)
X_test, _, y_test_soc, _ = make_windows(test_s)
N_FEATURES = len(FEATURES)
train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))


# ---------- models ----------
class GRUBackbone(nn.Module):
    """Shared by every GRU-family model, so they differ only after the encoder."""
    def __init__(self):
        super().__init__()
        self.gru1 = nn.GRU(N_FEATURES, 64, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.gru2 = nn.GRU(64, 32, batch_first=True)

    def forward(self, x):
        x, _ = self.gru1(x)
        x, _ = self.gru2(self.drop(x))
        return x[:, -1, :]


class GRUBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = GRUBackbone()
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.head(self.backbone(x))


quantum_device = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(quantum_device, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    # angle encoding
    for i in range(N_QUBITS):
        qml.RY(inputs[:, i], wires=i)
        qml.RZ(inputs[:, i], wires=i)
    # variational layers with ring-CNOT entanglement
    for layer in range(N_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class QuantumLayer(nn.Module):
    """4-qubit VQC. Inputs bounded to (-pi, pi) via pi*tanh; outputs <Z_i> in [-1, 1]."""
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(0.05 * torch.randn(N_LAYERS, N_QUBITS, 2))

    def forward(self, x):
        angles = np.pi * torch.tanh(x)
        out = quantum_circuit(angles, self.weights)
        return torch.stack(list(out), dim=-1).float()


class QGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = GRUBackbone()
        self.pre = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, N_QUBITS))
        self.quantum = QuantumLayer()
        self.head = nn.Sequential(nn.Linear(N_QUBITS, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        return self.head(self.quantum(self.pre(self.backbone(x))))


# ---------- training and evaluation ----------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_scaled(model, X, batch=2048):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + batch])).squeeze(-1).numpy()
                               for i in range(0, len(X), batch)])


def to_soc(pred_scaled):
    return np.clip(target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel(), 0, 100)


def train_model(cls, seed):
    set_seed(seed)
    model = cls()
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb).squeeze(-1), yb).backward()
            opt.step()
        val_loss = float(np.mean((predict_scaled(model, X_val) - y_val) ** 2))
        print(f"  epoch {epoch:3d} | val MSE {val_loss:.6f}")
        if val_loss < best_val - MIN_DELTA:
            best_val, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


results = []
for name, cls in [("GRU", GRUBaseline), ("QGRU", QGRU)]:
    for seed in args.seeds:
        print(f"{name} | seed {seed}")
        pred = to_soc(predict_scaled(train_model(cls, seed), X_test))
        results.append({"model": name, "seed": seed,
                        "MAE": mean_absolute_error(y_test_soc, pred),
                        "RMSE": np.sqrt(mean_squared_error(y_test_soc, pred))})

table = pd.DataFrame(results)
print("\nTest error on unseen cells (SOC percentage points)")
print(table.groupby("model")[["MAE", "RMSE"]].mean().round(4))
