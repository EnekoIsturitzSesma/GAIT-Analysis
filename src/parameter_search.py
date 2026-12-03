# gridsearch.py
import os, sys, gc
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

sys.path.append(os.path.abspath(os.path.join('..')))
from src.load_data_gait import load_dataset_gait
from models.LSTMGait import CNNBiLSTMGait
from src.train_LSTMGait import (LSTMGaitDataset, normalize_per_window,
                                training_loop)

BASE_PATH  = '../datasets/GAIT_signals/dataset/data'
PROCESS    = "free_raw"
NORM       = "window"
SENSORS    = ['LB']
SEED       = 42
EPOCHS     = 200
PATIENCE   = 20
STUDY_NAME = "cnnbilstm_joint_v1"
DB_PATH    = "../checkpoints/optuna_joint_v1.db"
CSV_PATH   = "../checkpoints/optuna_joint_v1_trials.csv"
N_TRIALS   = 200

CNN_OPTIONS = {"64_128_128": (64, 128, 128), "64_128": (64, 128)}


def make_split(subjects):
    unique = np.unique(subjects)
    tv_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.20, random_state=42)
                            .split(unique, groups=unique))
    trainval = np.unique(unique[tv_idx])
    tr_idx, va_idx = next(GroupShuffleSplit(1, test_size=0.20, random_state=42)
                          .split(trainval, groups=trainval))
    train_s, val_s = set(trainval[tr_idx]), set(trainval[va_idx])
    test_s = set(unique[test_idx])
    assert not (train_s | val_s) & test_s, "fuga: test en train/val"
    return train_s, val_s


def build_loaders(X, y, subjects, batch_size, seed):
    train_s, val_s = make_split(subjects)
    tr = np.isin(subjects, list(train_s))
    va = np.isin(subjects, list(val_s))

    X_tr = normalize_per_window(X[tr])
    X_va = normalize_per_window(X[va])

    g = torch.Generator()
    g.manual_seed(seed)
    train_dl = DataLoader(LSTMGaitDataset(X_tr, y[tr]), batch_size=batch_size,
                          shuffle=True, generator=g)
    val_dl = DataLoader(LSTMGaitDataset(X_va, y[va]), batch_size=batch_size, shuffle=False)
    return train_dl, val_dl


def make_report(trial):
    def report(epoch, val_f1):
        trial.report(val_f1, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return report


def objective(trial):
    window      = trial.suggest_categorical("window_size", [100, 200, 400])
    stride_frac = trial.suggest_categorical("stride_frac", [0.25, 0.5, 1.0])
    stride      = int(window * stride_frac)

    lr          = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
    dropout     = trial.suggest_categorical("dropout", [0.2, 0.3, 0.5])
    kernel      = trial.suggest_categorical("conv_kernel", [3, 5, 7])
    batch_size  = trial.suggest_categorical("batch_size", [128, 256])
    cnn_key     = trial.suggest_categorical("cnn_channels", list(CNN_OPTIONS))
    hidden      = trial.suggest_categorical("hidden_size", [64, 128, 256])
    num_layers  = trial.suggest_categorical("num_layers", [1, 2, 3])

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    X, y, subjects = load_dataset_gait(BASE_PATH, process=PROCESS, sensors=SENSORS,
                                       window_size=window, stride=stride)
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    num_classes  = len(np.unique(y))
    num_channels = X.shape[-1]

    train_dl, val_dl = build_loaders(X, y, subjects, batch_size, SEED)
    trial.set_user_attr("n_windows_train", len(train_dl.dataset))
    trial.set_user_attr("n_windows_val", len(val_dl.dataset))

    model = CNNBiLSTMGait(num_channels, num_classes,
                          cnn_channels=CNN_OPTIONS[cnn_key],
                          kernel_size=kernel, hidden_size=hidden,
                          num_layers=num_layers, dropout_rate=dropout)
    try:
        _, best_val_f1 = training_loop(model, train_dl, val_dl, num_classes,
                                       epochs=EPOCHS, lr=lr, patience=PATIENCE,
                                       report=make_report(trial))
    finally:
        del model, train_dl, val_dl, X, y, subjects
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return best_val_f1


def main():
    os.makedirs("../checkpoints", exist_ok=True)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=f"sqlite:///{DB_PATH}",
        direction="maximize",
        sampler=TPESampler(seed=SEED, multivariate=True, n_startup_trials=40),
        pruner=MedianPruner(n_startup_trials=40, n_warmup_steps=20),
        load_if_exists=True,
    )

    remaining = max(0, N_TRIALS - len(study.trials))
    print(f"Trials existentes: {len(study.trials)} | pendientes: {remaining}")

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)

    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs"))
    df["stride"] = (df["params_window_size"] * df["params_stride_frac"]).astype(int)
    df.to_csv(CSV_PATH, index=False)

    print("Mejor trial:", study.best_trial.number)
    print("Mejor val F1:", round(study.best_value, 6))
    print("Parámetros:", study.best_params)


if __name__ == "__main__":
    main()