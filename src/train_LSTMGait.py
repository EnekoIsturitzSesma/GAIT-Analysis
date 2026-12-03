import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score
from scipy.optimize import linear_sum_assignment

from tqdm import tqdm
import gc
import json
import pandas as pd

import sys
import os
import copy

sys.path.append(os.path.abspath(os.path.join('..')))

from models.LSTMGait import LSTMGait, CNNBiLSTMGait, CNN
from src.load_data_gait import load_trial, align_raw
from src.plot_data_gait import find_intervals

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

ALL = ["HE", "LB", "RF", "LF"]


class LSTMGaitDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):

        return self.X[idx], self.y[idx]  


def compute_normalization(X):
   X_reshaped = X.reshape(-1, X.shape[-1])
   mean = X_reshaped.mean(axis=0)
   std = X_reshaped.std(axis=0)

   return mean, std


def apply_normalization(X, mean, std):
    return (X - mean) / (std + 1e-8)


def normalize_per_window(X):
    mean = X.mean(axis=1, keepdims=True)
    std  = X.std(axis=1, keepdims=True) + 1e-8
    return (X - mean) / std


def f1_by_group(preds_win, true_win, groups):
    rows = []
    for g in np.unique(groups):
        mask = groups == g
        p = preds_win[mask].reshape(-1)
        t = true_win[mask].reshape(-1)
        rows.append({
            "subject": g,
            "cohort": g.split("_")[0],
            "f1": f1_score(t, p, average="macro"),
            "n_windows": int(mask.sum()),
        })
    return pd.DataFrame(rows)


def training_loop(model, train_dl, val_dl, num_classes, epochs=100, lr=0.0005, patience=20, report=None):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=patience//2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    best_val_f1 = 0 
    best_model_state = None
    patience_counter = 0

    epoch_bar = tqdm(range(epochs), desc="Training", leave=False)

    for epoch in epoch_bar:
        model.train()
        train_loss = 0.0
        train_total = 0

        for x, y in train_dl:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, num_classes), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * y.numel()
            train_total += y.numel()

        model.eval()
        val_preds_all = []
        val_true_all = []

        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)

                output = model(x)
                
                preds = output.argmax(dim=2).cpu().numpy().flatten()
                true = y.cpu().numpy().flatten()

                val_preds_all.extend(preds)
                val_true_all.extend(true)

        val_f1 = f1_score(val_true_all, val_preds_all, average='macro')
        
        scheduler.step(val_f1)

        if report is not None:
            report(epoch, val_f1)

        epoch_bar.set_postfix({
            "Val F1": f"{val_f1:.3f}",
            "LR": f"{optimizer.param_groups[0]['lr']:.6f}"
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            epoch_bar.write(f"Early stopping in epoch {epoch}. Best F1: {best_val_f1:.4f}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, best_val_f1



def train_model(X, y, subjects, model_name, norm="subj", epochs=100, lr=0.0003, patience=20, dropout=0.25, cnn_channels=64, kernel_size=5, hidden_size=128, num_layers=2, batch_size=128, split=None, seed=44, out_dir="checkpoints", plot=False):
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.makedirs(out_dir, exist_ok=True)

    num_channels = X.shape[-1]
    num_classes  = len(np.unique(y))

    if split is None:
        unique_subjects = np.unique(subjects)
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        trainval_subj_idx, test_subj_idx = next(gss_test.split(unique_subjects, groups=unique_subjects))

        trainval_subjects = set(unique_subjects[trainval_subj_idx])
        test_subjects     = set(unique_subjects[test_subj_idx])

        trainval_mask = np.isin(subjects, list(trainval_subjects))
        test_mask     = np.isin(subjects, list(test_subjects))

        X_trainval, y_trainval = X[trainval_mask], y[trainval_mask]
        X_test,     y_test     = X[test_mask],     y[test_mask]
        subjects_trainval      = subjects[trainval_mask]
        subjects_test          = subjects[test_mask] 

        print(f"Subject split  →  train+val: {len(trainval_subjects)} subjects  |  test: {len(test_subjects)} subjects")
        print(f"Window split   →  train+val: {X_trainval.shape[0]}  |  test: {X_test.shape[0]}")

        unique_trainval_subjects = np.unique(subjects_trainval)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        train_subj_idx, val_subj_idx = next(gss_val.split(unique_trainval_subjects, groups=unique_trainval_subjects))

        train_subjects = set(unique_trainval_subjects[train_subj_idx])
        val_subjects   = set(unique_trainval_subjects[val_subj_idx])

        train_mask = np.isin(subjects_trainval, list(train_subjects))
        val_mask   = np.isin(subjects_trainval, list(val_subjects))

        X_train, y_train = X_trainval[train_mask], y_trainval[train_mask]
        X_val,   y_val   = X_trainval[val_mask],   y_trainval[val_mask]
        subjects_val      = subjects_trainval[val_mask]  
    else:
        train_subjects = set(split['train'])
        val_subjects   = set(split['val'])
        test_subjects  = set(split['test'])

        train_mask = np.isin(subjects, list(train_subjects))
        val_mask   = np.isin(subjects, list(val_subjects))
        test_mask  = np.isin(subjects, list(test_subjects))

        X_train, y_train = X[train_mask], y[train_mask]
        X_val,   y_val   = X[val_mask],   y[val_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]
        subjects_val      = subjects[val_mask]  
        subjects_test     = subjects[test_mask]

    print(f"               →  train: {len(train_subjects)} subjects ({X_train.shape[0]} windows)"
          f"  |  val: {len(val_subjects)} subjects ({X_val.shape[0]} windows)")

    if norm == "subj":
        mean, std = compute_normalization(X_train)
        X_train = apply_normalization(X_train, mean, std)
        X_val   = apply_normalization(X_val,   mean, std)
        X_test  = apply_normalization(X_test,  mean, std)
    elif norm == "window":
        mean, std = None, None
        X_train = normalize_per_window(X_train)
        X_val   = normalize_per_window(X_val)
        X_test  = normalize_per_window(X_test)

    g = torch.Generator()
    g.manual_seed(seed)
    train_dl = DataLoader(LSTMGaitDataset(X_train, y_train), batch_size=batch_size, shuffle=True,  generator=g)
    val_dl   = DataLoader(LSTMGaitDataset(X_val,   y_val),   batch_size=batch_size, shuffle=False)
    test_dl  = DataLoader(LSTMGaitDataset(X_test,  y_test),  batch_size=batch_size, shuffle=False)

    if model_name.lower() == "lstm":
        model = LSTMGait(num_channels, num_classes, hidden_size=hidden_size, num_layers=num_layers, dropout_rate=dropout)
    elif model_name.lower() == "bilstm":
        model = LSTMGait(num_channels, num_classes, hidden_size=hidden_size, num_layers=num_layers, dropout_rate=dropout, bidirectional=True)
    elif model_name.lower() == "cnn":
        model = CNN(num_channels, num_classes, cnn_channels=cnn_channels, kernel_size=kernel_size, dropout_rate=dropout)
    elif model_name.lower() == "cnnbilstm":
        model = CNNBiLSTMGait(num_channels, num_classes, cnn_channels=cnn_channels, kernel_size=kernel_size, hidden_size=hidden_size, num_layers=num_layers, dropout_rate=dropout)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    trained_model, best_val_f1 = training_loop(model, train_dl, val_dl, num_classes, epochs=epochs, lr=lr, patience=patience)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained_model.eval()

    if plot:
        val_preds_win, val_true_win = [], []
        with torch.no_grad():
            for x, yb in val_dl:
                x = x.to(device)
                preds = trained_model(x).argmax(dim=2).cpu().numpy()
                val_preds_win.append(preds)
                val_true_win.append(yb.numpy())
        val_preds_win = np.concatenate(val_preds_win, axis=0)
        val_true_win  = np.concatenate(val_true_win, axis=0)
        df_val_f1 = f1_by_group(val_preds_win, val_true_win, subjects_val)

        test_preds_win, test_true_win = [], []
        with torch.no_grad():
            for x, yb in test_dl:
                x = x.to(device)
                preds = trained_model(x).argmax(dim=2).cpu().numpy()
                test_preds_win.append(preds)
                test_true_win.append(yb.numpy())
        test_preds_win = np.concatenate(test_preds_win, axis=0)
        test_true_win  = np.concatenate(test_true_win, axis=0)
        test_f1 = f1_score(test_true_win.reshape(-1), test_preds_win.reshape(-1), average='macro')
        df_test_f1 = f1_by_group(test_preds_win, test_true_win, subjects_test)

        print(f"\nVal F1: {best_val_f1:.4f}  |  Test F1: {test_f1:.4f}")
    else:
        test_preds, test_true = [], []
        with torch.no_grad():
            for x, yb in test_dl:
                x = x.to(device)
                preds = trained_model(x).argmax(dim=2).cpu().numpy().flatten()
                test_preds.extend(preds)
                test_true.extend(yb.numpy().flatten())

        test_f1 = f1_score(test_true, test_preds, average='macro')
        print(f"\nVal F1: {best_val_f1:.4f}  |  Test F1: {test_f1:.4f}")

    ckpt_path = os.path.join(out_dir, "model.pt")
    ckpt = {
        'state_dict':       trained_model.state_dict(),
        'model_name':       model_name,
        'val_f1':           round(best_val_f1, 6),
        'test_f1':          round(test_f1, 6),
        'norm_type':        norm,
        'cnn_channels':     cnn_channels,
        'kernel_size':      kernel_size,
        'hidden_size':      hidden_size,
        'num_layers':       num_layers,
        'num_channels':     num_channels,
        'num_classes':      num_classes,
        'dropout':          dropout,
        'train_subjects':   sorted(train_subjects),
        'val_subjects':     sorted(val_subjects),
        'test_subjects':    sorted(test_subjects),
    }
    if norm == "subj":
        ckpt['norm_mean'] = mean
        ckpt['norm_std']  = std

    torch.save(ckpt, ckpt_path)

    summary = {
        'model_name':       model_name,
        'norm':             norm,
        'val_f1':           round(best_val_f1, 6),
        'test_f1':          round(test_f1, 6),
        'n_train_subjects': len(train_subjects),
        'n_val_subjects':   len(val_subjects),
        'n_test_subjects':  len(test_subjects),
        'test_subjects':    sorted(str(s) for s in test_subjects),
        'checkpoint':       ckpt_path,
    }
    with open(os.path.join(out_dir, "summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Checkpoint saved → {ckpt_path}")

    del train_dl, val_dl, test_dl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if plot:
        return trained_model, best_val_f1, test_f1, df_val_f1, df_test_f1
    else:
        return trained_model, best_val_f1, test_f1


def load_model(subject=None, model_name=None, out_dir="checkpoints/processed"):
    ckpt = torch.load(
        os.path.join(out_dir, "model.pt"),
        map_location='cpu',
        weights_only=False
    )
    if model_name is None:
        model_name = ckpt.get('model_name', 'lstm')

    if model_name.lower() == "lstm":
        model = LSTMGait(
            ckpt['num_channels'],
            ckpt['num_classes'],
            hidden_size=ckpt['hidden_size'],
            num_layers=ckpt['num_layers'],
            dropout_rate=ckpt['dropout']
        )

    elif model_name.lower() == "cnnbilstm":
        model = CNNBiLSTMGait(
            ckpt['num_channels'],
            ckpt['num_classes'],
            cnn_channels=ckpt['cnn_channels'],
            kernel_size=ckpt['kernel_size'],
            hidden_size=ckpt['hidden_size'],
            num_layers=ckpt['num_layers'],
            dropout_rate=ckpt['dropout']
        )

    elif model_name.lower() == "cnn":
        model = CNN(
            ckpt['num_channels'],
            ckpt['num_classes'],
            cnn_channels=ckpt['cnn_channels'],
            kernel_size=ckpt['kernel_size'],
            dropout_rate=ckpt['dropout']
        )

    elif model_name.lower() == "bilstm":
        model = LSTMGait(
            ckpt['num_channels'],
            ckpt['num_classes'],
            hidden_size=ckpt['hidden_size'],
            num_layers=ckpt['num_layers'],
            dropout_rate=ckpt['dropout'],
            bidirectional=True
        )

    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    norm_mean = ckpt.get('norm_mean')
    norm_std  = ckpt.get('norm_std')
    norm_type = ckpt.get('norm_type', 'subj')

    return model, norm_type, norm_mean, norm_std



def predict_trial(base_path, trial_name, subject, model_name, process="preprocessed", sensors=None, window_size=100, stride=25, max_pad=100, out_dir="checkpoints/processed"):

    trial = load_trial(base_path, trial_name)
    if process in ("raw", "free_raw"):
        needed = ALL if (sensors is None or any(s not in ALL for s in sensors)) else list(sensors)
        aligned = align_raw(trial['data_raw'], len(trial['data_processed']), needed, max_pad=max_pad)

        if aligned is None:
            raise ValueError(f"No se pudo alinear el raw con el procesado en {trial_name}")                                     # en predict_trial: raise
        trial['data_raw'] = aligned
    trial_metadata = trial['metadata']

    deficit_side = {
        "right": "RF",
        "left": "LF",
        None: "LF"
    } 

    no_deficit_side = {
        "right": "LF",
        "left": "RF",
        None: "LF"
    } 

    if process == "preprocessed":
        X_trial = trial['data_processed']
        X_raw = pd.DataFrame(X_trial)
    elif process == "raw":
        X_trial = trial['data_raw']
        if sensors is None:
            X_raw = pd.concat([df.add_prefix(f"{sensor_key}_") for sensor_key, df in X_trial.items()], axis=1)
        else:
            if "affected" in sensors:
                sensor_list = list(sensors)  
                affected_side_sensor = trial_metadata['clinicalDeficitSide']
                real_sensor = deficit_side[affected_side_sensor]

                sensor_alias = {s: s for s in sensor_list}
                sensor_alias[real_sensor] = "affected" 

                sensor_list[sensor_list.index("affected")] = real_sensor

                filtered_dfs = [
                    df.add_prefix(f"{sensor_alias[sensor_key]}_")  
                    for sensor_key, df in X_trial.items()
                    if sensor_key in sensor_list
                ]

            elif "non_affected" in sensors:
                sensor_list = list(sensors)  
                affected_side_sensor = trial_metadata['clinicalDeficitSide']
                real_sensor = no_deficit_side[affected_side_sensor]

                sensor_alias = {s: s for s in sensor_list}
                sensor_alias[real_sensor] = "non_affected" 

                sensor_list[sensor_list.index("non_affected")] = real_sensor

                filtered_dfs = [
                    df.add_prefix(f"{sensor_alias[sensor_key]}_")  
                    for sensor_key, df in X_trial.items()
                    if sensor_key in sensor_list
                ]

            else:
                filtered_dfs = [
                    df.add_prefix(f"{sensor_key}_")
                    for sensor_key, df in X_trial.items()
                    if sensor_key in sensors
                ]

            X_raw = pd.concat(filtered_dfs, axis=1)

    elif process == "free_raw":
        static_samples = 200
        X_trial = trial['data_raw']

        sensor_list = list(sensors) if sensors is not None else ["HE", "LB", "RF", "LF"]
        if "affected" in sensor_list:
            real = deficit_side[trial_metadata['clinicalDeficitSide']]
            sensor_list = [real if s == "affected" else s for s in sensor_list]
        elif "non_affected" in sensor_list:
            real = no_deficit_side[trial_metadata['clinicalDeficitSide']]
            sensor_list = [real if s == "non_affected" else s for s in sensor_list]

        corrected_dfs = []
        for sensor_key, df in X_trial.items():
            if sensor_key not in sensor_list:
                continue
            df = df.copy()
            acc_cols = [c for c in df.columns if c.startswith("Acc_")]
            gravity = df[acc_cols].iloc[:static_samples].mean()
            df[acc_cols] = df[acc_cols] - gravity
            corrected_dfs.append(df.add_prefix(f"{sensor_key}_"))

        X_raw = pd.concat(corrected_dfs, axis=1)

    else:
        raise ValueError(f"Unknown process: {process}")

    X_clean_df = (
        X_raw
        .drop(columns=[c for c in X_raw.columns if "PacketCounter" in c])
        .dropna(how="any")
    )
    X_clean = X_clean_df.to_numpy()
    n_samples = X_clean.shape[0]

    y_true = np.zeros(n_samples, dtype=np.int64)
    for start, end in trial_metadata['leftGaitEvents']:
        y_true[start:min(end, n_samples)] = 1
    for start, end in trial_metadata['rightGaitEvents']:
        y_true[start:min(end, n_samples)] = 2

    model, norm_type, norm_mean, norm_std = load_model(subject, model_name, out_dir)

    windows = []
    window_starts = list(range(0, n_samples - window_size + 1, stride))
    for start in window_starts:
        windows.append(X_clean[start:start + window_size])
    X_wins = np.stack(windows).astype(np.float32) 

    if norm_type == "subj":
        X_wins = apply_normalization(X_wins, norm_mean, norm_std)
    elif norm_type == "window":
        X_wins = normalize_per_window(X_wins)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with torch.no_grad():
        output = model(torch.from_numpy(X_wins).to(device))
        preds  = output.argmax(dim=2).cpu().numpy() 

    num_classes = output.shape[2]
    votes = np.zeros((n_samples, num_classes), dtype=np.int32)

    for i, start in enumerate(window_starts):
        for t in range(window_size):
            votes[start + t, preds[i, t]] += 1

    covered = votes.sum(axis=1) > 0
    y_pred = np.zeros(n_samples, dtype=np.int64)
    y_pred[covered] = votes[covered].argmax(axis=1)

    last_valid = window_starts[-1] + window_size
    if last_valid < n_samples:
        y_pred[last_valid:] = y_pred[last_valid - 1]

    return y_pred, y_true, X_clean_df


def swing_events(y, cls):
    iv = find_intervals(y, cls)                             
    return np.array([a for a, b in iv]), np.array([b for a, b in iv])


def match_events(ref, pred, tol):
    if len(ref) == 0 or len(pred) == 0:
        return 0, len(pred), len(ref), np.array([])
    cost = np.abs(ref[:, None] - pred[None, :]).astype(float)
    cost[cost > tol] = 1e6                                 
    r, p = linear_sum_assignment(cost)
    ok = cost[r, p] <= tol
    tp = int(ok.sum())
    return tp, len(pred) - tp, len(ref) - tp, cost[r[ok], p[ok]]


def evaluate_events(y_true, y_pred, freq=100, tol_frac=0.2, tol_ms=None):
    out = {"TO": [0, 0, 0, []], "HS": [0, 0, 0, []]}
    for cls in (1, 2):                                       
        to_r, hs_r = swing_events(y_true, cls)
        to_p, hs_p = swing_events(y_pred, cls)
        stride = np.median(np.diff(to_r)) if len(to_r) > 1 else 1.1 * freq
        tol = tol_ms * freq / 1000 if tol_ms else tol_frac * stride
        for name, r, p in (("TO", to_r, to_p), ("HS", hs_r, hs_p)):
            tp, fp, fn, e = match_events(r, p, tol)
            o = out[name]; o[0] += tp; o[1] += fp; o[2] += fn; o[3] += list(e * 1000 / freq)
    return out


def summarize(results):                                      
    for name in ("TO", "HS"):
        tp = sum(r[name][0] for r in results); fp = sum(r[name][1] for r in results); fn = sum(r[name][2] for r in results)
        err = np.array(sum((r[name][3] for r in results), []))
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); F1 = 2 * P * R / max(P + R, 1e-9)
        q = np.percentile(err, [25, 75]) if len(err) else [np.nan, np.nan]
        print(f"{name}: F1={F1:.3f} P={P:.3f} R={R:.3f} | error mediano {np.median(err):.0f} ms [IQR {q[0]:.0f}-{q[1]:.0f}]")