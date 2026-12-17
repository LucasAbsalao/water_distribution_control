import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from automacao_inteligente.data import (
    CSVDatasetTimeSeries,
    FLUX_COLS,
    INPUT_COLS,
    LEVEL_COLS,
    generate_train_val_test,
)
from automacao_inteligente.model import TimeSeriesGRU, TimeSeriesLSTM

DATA_DIR = Path("data")
TESTE_ADAPTATIVO = Path("data/logs/teste_adaptativo")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_level_distribution(name: str, df: pd.DataFrame):
    print(f"\nDistribuição dos sensores de nível em {name} (n={len(df)}):")
    for col in LEVEL_COLS:
        pos = int((df[col] == 1).sum())
        neg = int((df[col] == 0).sum())
        pct = (pos / len(df)) * 100 if len(df) > 0 else 0.0
        print(f"  {col}: 1 = {pos} ({pct:.1f}%) | 0 = {neg}")


def train_single_task(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_idx: int,
    model_path: Path,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 15,
    max_grad_norm: float = 1.0,
    task_name: str = "Task",
):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in tqdm(range(epochs), desc=task_name, leave=False):
        model.train()
        total_train_loss = 0.0
        for batch in train_loader:
            inputs = batch[0].to(device)
            labels = batch[target_idx].to(device)

            optimizer.zero_grad()
            preds = model(inputs)
            loss = criterion(preds, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / max(len(train_loader), 1)
        train_losses.append(avg_train_loss)

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch[0].to(device)
                labels = batch[target_idx].to(device)
                preds = model(inputs)
                loss = criterion(preds, labels)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / max(len(val_loader), 1)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_path)
        else:
            epochs_no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(
                f"[{task_name}] Epoch [{epoch + 1}/{epochs}] - "
                f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}"
            )

        if epochs_no_improve >= patience:
            print(
                f"[{task_name}] Early stopping at epoch {epoch + 1} "
                f"(best epoch: {best_epoch}, best val loss: {best_val_loss:.4f})"
            )
            break

    return train_losses, val_losses, best_epoch, best_val_loss


def tune_level_thresholds(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tune per-tank probability thresholds on validation data to maximize F1."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)

    model.eval()
    val_probs_list, val_true_list = [], []
    with torch.no_grad():
        for inputs_val, _, level_val in val_loader:
            inputs_val = inputs_val.to(device)
            probs = torch.sigmoid(model(inputs_val)).cpu().numpy()
            val_probs_list.append(probs)
            val_true_list.append(level_val.int().numpy())

    val_probs = np.concatenate(val_probs_list, axis=0)
    val_true = np.concatenate(val_true_list, axis=0)

    best_thresholds = np.full(val_probs.shape[1], 0.5, dtype=float)
    best_f1s = np.zeros(val_probs.shape[1], dtype=float)

    for i in range(val_probs.shape[1]):
        y_true = val_true[:, i]
        y_prob = val_probs[:, i]
        if np.sum(y_true == 1) == 0:
            continue

        best_t = 0.5
        best_f1 = -1.0
        for t in grid:
            f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
            if (f1 > best_f1) or (
                np.isclose(f1, best_f1) and abs(t - 0.5) < abs(best_t - 0.5)
            ):
                best_f1 = f1
                best_t = float(t)

        best_thresholds[i] = best_t
        best_f1s[i] = best_f1

    return best_thresholds, best_f1s


def main():
    set_seed(42)

    adaptive_dataframes = []
    for session_idx, file in enumerate(sorted(TESTE_ADAPTATIVO.rglob("*.csv"))):
        df_session = pd.read_csv(file)
        df_session["session_id"] = session_idx
        adaptive_dataframes.append(df_session)
    full_dataframe = pd.concat(adaptive_dataframes, ignore_index=True)

    # Keep water_pump == 0 rows (preserves drainage & eliminates time gaps)
    # Stratified contiguous-block Train / Val / Test split (never crossing session boundaries)
    train_path, val_path, test_path, flux_scaler, split_info = generate_train_val_test(
        full_dataframe, n_blocks=15, n_val_blocks=3, n_test_blocks=3
    )
    print(f"Loaded {len(adaptive_dataframes)} sessions ({len(full_dataframe)} rows total)")
    print(f"Block split: {split_info}")

    print_level_distribution("Train", pd.read_csv(train_path))
    print_level_distribution("Val", pd.read_csv(val_path))
    print_level_distribution("Test", pd.read_csv(test_path))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    seq_lens = [10, 20, 50, 70, 100]
    model_cls = TimeSeriesGRU

    input_size = len(INPUT_COLS)
    flux_output_size = len(FLUX_COLS)
    level_output_size = len(LEVEL_COLS)

    # Smaller regularized architecture to prevent early overfitting
    hidden_size = 32
    num_layers = 1
    dropout = 0.3
    batch_size = 32
    epochs = 100
    learning_rate = 1e-3
    weight_decay = 1e-3
    patience = 15

    for seq_len in seq_lens:
        print(f"\n================ seq_len = {seq_len} ================")
        train_ds = CSVDatasetTimeSeries(train_path, seq_len)
        val_ds = CSVDatasetTimeSeries(val_path, seq_len)
        test_ds = CSVDatasetTimeSeries(test_path, seq_len)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        # Compute pos_weight strictly from training windows for LEVEL_COLS (level_1..4)
        train_level_targets = np.stack(
            [train_ds.level_targets[s + seq_len - 1] for s in train_ds.valid_starts],
            axis=0,
        )
        pos_counts = (train_level_targets == 1).sum(axis=0)
        neg_counts = (train_level_targets == 0).sum(axis=0)
        valid = (pos_counts > 0) & (neg_counts > 0)
        raw_weights = np.divide(
            neg_counts,
            pos_counts,
            out=np.ones_like(pos_counts, dtype=float),
            where=valid,
        )
        raw_weights = np.sqrt(raw_weights)
        pos_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
        print(f"Level pos_weights (sqrt neg/pos): {pos_weights.cpu().numpy().round(3)}")

        results_dir = Path(
            f"results/{model_cls.__name__}_{seq_len}_Decoupled_ADAPTATIVO"
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        with open(results_dir / "scalers.json", "w") as f:
            json.dump(split_info["scalers"], f, indent=2)

        flux_model_path = results_dir / "best_flux_model.pth"
        level_model_path = results_dir / "best_level_model.pth"

        # 1. Decoupled Flux Model (Regression)
        flux_model = model_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_size=flux_output_size,
            dropout=dropout,
            last_only=True,
        ).to(device)

        flux_train_losses, flux_val_losses, flux_best_ep, _ = train_single_task(
            model=flux_model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=nn.MSELoss(),
            device=device,
            target_idx=1,
            model_path=flux_model_path,
            epochs=epochs,
            lr=learning_rate,
            weight_decay=weight_decay,
            patience=patience,
            task_name=f"Flux-{seq_len}",
        )

        # 2. Decoupled Level Model (Multi-label Binary Classification, level_1..4)
        level_model = model_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_size=level_output_size,
            dropout=dropout,
            last_only=True,
        ).to(device)

        level_train_losses, level_val_losses, level_best_ep, _ = train_single_task(
            model=level_model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=nn.BCEWithLogitsLoss(pos_weight=pos_weights),
            device=device,
            target_idx=2,
            model_path=level_model_path,
            epochs=epochs,
            lr=learning_rate,
            weight_decay=weight_decay,
            patience=patience,
            task_name=f"Level-{seq_len}",
        )

        # Plot 2-panel loss curves
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        axes[0].plot(
            np.arange(1, len(flux_train_losses) + 1), flux_train_losses, label="Train MSE"
        )
        axes[0].plot(
            np.arange(1, len(flux_val_losses) + 1), flux_val_losses, label="Val MSE"
        )
        axes[0].axvline(flux_best_ep, color="gray", linestyle="--", alpha=0.6, label=f"Best ({flux_best_ep})")
        axes[0].set_title(f"Flux Model (seq_len={seq_len})")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("MSE Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(
            np.arange(1, len(level_train_losses) + 1), level_train_losses, label="Train BCE"
        )
        axes[1].plot(
            np.arange(1, len(level_val_losses) + 1), level_val_losses, label="Val BCE"
        )
        axes[1].axvline(level_best_ep, color="gray", linestyle="--", alpha=0.6, label=f"Best ({level_best_ep})")
        axes[1].set_title(f"Level Model (seq_len={seq_len})")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Weighted BCE Loss")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(results_dir / "loss_curve.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Evaluation on Test Set using best validation checkpoints
        flux_model.load_state_dict(torch.load(flux_model_path, map_location=device))
        level_model.load_state_dict(torch.load(level_model_path, map_location=device))
        flux_model.eval()
        level_model.eval()

        # Tune per-tank thresholds strictly on validation set (maximizing F1)
        best_thresholds, val_f1s = tune_level_thresholds(level_model, val_loader, device)
        thresholds_dict = {
            name: round(float(thr), 4)
            for name, thr in zip(LEVEL_COLS, best_thresholds)
        }
        with open(results_dir / "level_thresholds.json", "w") as f:
            json.dump(thresholds_dict, f, indent=2)
        print(f"Tuned val thresholds: {thresholds_dict} (val F1s: {np.round(val_f1s, 4)})")

        all_flux_preds, all_flux_true = [], []
        all_level_probs, all_level_true = [], []

        with torch.no_grad():
            for inputs_test, flux_test, level_test in test_loader:
                inputs_test = inputs_test.to(device)

                flux_pred = flux_model(inputs_test).cpu().numpy()
                level_logits = level_model(inputs_test).cpu()
                level_prob = torch.sigmoid(level_logits).numpy()

                all_flux_preds.append(flux_pred)
                all_flux_true.append(flux_test.numpy())
                all_level_probs.append(level_prob)
                all_level_true.append(level_test.int().numpy())

        flux_preds = flux_scaler.inverse_transform(np.concatenate(all_flux_preds, axis=0))
        flux_true = flux_scaler.inverse_transform(np.concatenate(all_flux_true, axis=0))

        level_probs = np.concatenate(all_level_probs, axis=0)
        level_preds = (level_probs >= best_thresholds[None, :]).astype(int)
        level_true = np.concatenate(all_level_true, axis=0)

        # Global metrics (excluding constant level_main)
        mse_flux = mean_squared_error(flux_true, flux_preds)
        acc_level = accuracy_score(level_true.ravel(), level_preds.ravel())
        prec_level = precision_score(level_true.ravel(), level_preds.ravel(), zero_division=0)
        rec_level = recall_score(level_true.ravel(), level_preds.ravel(), zero_division=0)
        f1_level = f1_score(level_true.ravel(), level_preds.ravel(), zero_division=0)
        ap_level = average_precision_score(level_true.ravel(), level_probs.ravel())

        report_lines = [
            "--- Avaliação no Teste (Decoupled + Block Split + Val Threshold Tuning, sem level_main) ---",
            f"Best Epochs | Flux: {flux_best_ep} | Level: {level_best_ep}",
            f"Thresholds  | {thresholds_dict}",
            f"Fluxo       | MSE: {mse_flux:.6f}",
            (
                f"Nível (1-4) | Accuracy: {acc_level:.4f} | Precision: {prec_level:.4f} | "
                f"Recall: {rec_level:.4f} | F1: {f1_level:.4f} | PR-AUC: {ap_level:.4f}"
            ),
            "",
            "MSE por sensor de fluxo:",
        ]
        for i, name in enumerate(FLUX_COLS):
            report_lines.append(
                f"  {name}: {mean_squared_error(flux_true[:, i], flux_preds[:, i]):.6f}"
            )

        report_lines.append("\nMétricas por sensor de nível:")
        for i, name in enumerate(LEVEL_COLS):
            y_true = level_true[:, i]
            y_pred = level_preds[:, i]
            y_prob = level_probs[:, i]

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            ap = average_precision_score(y_true, y_prob) if np.sum(y_true == 1) > 0 else 0.0

            true_1, true_0 = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
            pred_1, pred_0 = int(np.sum(y_pred == 1)), int(np.sum(y_pred == 0))

            report_lines.append(
                f"  {name} (Thr={best_thresholds[i]:.2f}): Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, PR-AUC={ap:.4f} | "
                f"True (1: {true_1}, 0: {true_0}) | Pred (1: {pred_1}, 0: {pred_0})"
            )

        report_text = "\n".join(report_lines) + "\n"
        print(report_text)
        with open(results_dir / "metrics.txt", "w") as txt_file:
            txt_file.write(report_text)


if __name__ == "__main__":
    main()
