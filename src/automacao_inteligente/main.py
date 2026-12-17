import torch
import numpy as np
import pandas as pd
import json
from pathlib import Path
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, mean_squared_error

from automacao_inteligente.data import generate_train_test, CSVDatasetTimeSeries
from automacao_inteligente.model import TimeSeriesGRU, TimeSeriesLSTM

DATA_DIR = Path("data")
TESTE_PADRAO = Path("data/logs/teste_padrao")
TESTE_RANDOMICO = Path("data/logs/teste_randomico")
TESTE_ADAPTATIVO = Path("data/logs/teste_adaptativo")
TESTE_RANDOMICO_1 = TESTE_RANDOMICO / "run_20261212_193246"
TESTE_RANDOMICO_2 = TESTE_RANDOMICO / "run_20261212_200232"

def main():
    # with open(TESTE_PADRAO / 'completed.json', 'r') as f:
    #     csv_files = json.load(f)

    # dataframes = [pd.read_csv((TESTE_PADRAO / file).with_suffix(".csv")) for file in csv_files]

    # if not PADRAO:
    #     random_dataframes = []
    #     random_dataframes.extend(pd.read_csv(file) for file in TESTE_RANDOMICO_1.rglob("*.csv"))
    #     random_dataframes.extend(pd.read_csv(file) for file in TESTE_RANDOMICO_2.rglob("*.csv"))
    #     full_dataframe = pd.concat(random_dataframes, ignore_index=True)
    # else:
    #     full_dataframe = pd.concat(dataframes)

    adaptive_dataframes = [pd.read_csv(file) for file in TESTE_ADAPTATIVO.rglob("*.csv")]
    full_dataframe = pd.concat(adaptive_dataframes, ignore_index=True)
        
    full_dataframe = full_dataframe.loc[full_dataframe['water_pump'] > 0]
    full_dataframe = full_dataframe.sort_values(by='timestamp')
    
    level_cols = ["level_main", "level_1", "level_2", "level_3", "level_4"]

    print("\nDistribuição dos sensores de nível no full_dataframe:")
    for col in level_cols:
        pos = (full_dataframe[col] == 1).sum()
        neg = (full_dataframe[col] == 0).sum()
        pct = (pos / len(full_dataframe)) * 100
        print(f"  {col}: 1 = {pos} ({pct:.1f}%) | 0 = {neg}")

    full_dataframe.to_csv(DATA_DIR / "full_dataset.csv", index=False, header=True)

    # Train and Test Split
    train_path, test_path, min_max_scaler = generate_train_test(full_dataframe, 0.8)

    seq_lens = [20, 50, 70, 100]

    for seq_len in seq_lens:

        train_ds = CSVDatasetTimeSeries(train_path, seq_len)
        test_ds = CSVDatasetTimeSeries(test_path, seq_len)

        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        test_loader = DataLoader(test_ds,batch_size=16, shuffle=False)

        # Model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(device)
        input_size = 5
        output_size = 10
        hidden_size = 64
        num_layers = 2
        dropout = 0.3

        model = TimeSeriesGRU(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            output_size=output_size,
                            dropout=dropout).to(device)

        EPOCHS = 100
        learning_rate = 1e-3
        train_losses = []
        test_losses = []

        # Adding weights in the loss function to compensate inbalanced dataset
        level_cols = ["level_main", "level_1", "level_2", "level_3", "level_4"]
        train_levels = train_ds.dataframe[level_cols]

        pos_counts = (train_levels == 1).sum().values
        neg_counts = (train_levels == 0).sum().values

        valid = (pos_counts > 0) & (neg_counts > 0)
        raw_weights = np.divide(
            neg_counts,
            pos_counts,
            out=np.ones_like(pos_counts, dtype=float),
            where=valid,
        )
        raw_weights = np.sqrt(raw_weights)

        pos_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
        print(f"Cross Entropy Loss Weights: {pos_weights}")

        criterion_level = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
        criterion_flux = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr = learning_rate)

        best_test_loss = float('inf')

        RESULTS_DIR = Path(f"results/{type(model).__name__}_{seq_len}_{type(criterion_level).__name__}_ADAPTATIVO_Weights")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = RESULTS_DIR / "best_model.pth"

        for epoch in tqdm(range(EPOCHS)):
            total_train_loss = 0.0
            model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                predictions = model(inputs)

                loss_valves = criterion_level(predictions[...,5:], labels[...,5:])
                loss_water_pump = criterion_flux(predictions[...,:5], labels[...,:5])

                loss = loss_valves + loss_water_pump

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

            train_losses.append(total_train_loss/len(train_loader))

            model.eval()
            with torch.no_grad():
                total_test_loss = 0.0
                for inputs_test, labels_test in test_loader:
                    inputs_test, labels_test = inputs_test.to(device), labels_test.to(device)

                    predictions_test = model(inputs_test)

                    loss_valves_test = criterion_level(predictions_test[...,5:], labels_test[...,5:])
                    loss_water_pump_test = criterion_flux(predictions_test[...,:5], labels_test[...,:5])

                    loss_test = loss_valves_test + loss_water_pump_test

                    total_test_loss += loss_test.item()

                test_losses.append(total_test_loss / len(test_loader))

            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch + 1}/{EPOCHS}] - Training Loss: {train_losses[-1]:.4f}, Test Loss: {test_losses[-1]:.4f}')

            if test_losses[-1] < best_test_loss:
                best_test_loss = test_losses[-1]
                torch.save(model.state_dict(), model_path)


        RESULTS_DIR = Path(f"results/{type(model).__name__}_{seq_len}_{type(criterion_level).__name__}_ADAPTATIVO_Weights")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        

        x = np.arange(1, EPOCHS + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(x, train_losses, label="Training loss")
        plt.plot(x, test_losses, label="Test loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = RESULTS_DIR / "loss_curve.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()



        # Metrics
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        all_flux_preds, all_flux_true = [], []
        all_level_preds, all_level_true = [], []

        with torch.no_grad():
            for inputs_test, labels_test in test_loader:
                inputs_test = inputs_test.to(device)
                preds = model(inputs_test).cpu()

                # Fluxos (índices 0 a 4) - regressão
                all_flux_preds.append(preds[:, -1, :5].numpy())
                all_flux_true.append(labels_test[:, -1, :5].numpy())

                # Níveis (índices 5 a 9) - classificação binária
                level_probs = torch.sigmoid(preds[:, -1, 5:])
                level_bin = (level_probs >= 0.5).int().numpy()
                all_level_preds.append(level_bin)
                all_level_true.append(labels_test[:,-1, 5:].int().numpy())

        # Junta todos os batches e achata (batch * seq_length, 5)
        flux_preds = np.concatenate(all_flux_preds, axis=0).reshape(-1, 5)
        flux_true = np.concatenate(all_flux_true, axis=0).reshape(-1, 5)

        data_min = min_max_scaler.data_min_[1:]
        data_max  = min_max_scaler.data_max_[1:]

        flux_preds = flux_preds * (data_max - data_min) + data_min
        flux_true = flux_true * (data_max - data_min) + data_min

        level_preds = np.concatenate(all_level_preds, axis=0).reshape(-1, 5)
        level_true = np.concatenate(all_level_true, axis=0).reshape(-1, 5)

        # --- Métricas globais ---
        mse_flux = mean_squared_error(flux_true, flux_preds)
        acc_level = accuracy_score(level_true.ravel(), level_preds.ravel())
        prec_level = precision_score(level_true.ravel(), level_preds.ravel(), zero_division=0)
        rec_level = recall_score(level_true.ravel(), level_preds.ravel(), zero_division=0)

        with open(RESULTS_DIR / "metrics.txt", "w") as txt_file:
            txt_file.write(f"\n--- Avaliação no Teste ---\n")
            txt_file.write(f"Fluxo  | MSE: {mse_flux:.6f}\n")
            txt_file.write(f"Nível  | Accuracy: {acc_level:.4f} | Precision: {prec_level:.4f} | Recall: {rec_level:.4f}\n")

            # --- Métricas por sensor (opcional, útil para diagnosticar qual sensor erra mais) ---
            flux_names = ["flux_main", "flux_1", "flux_2", "flux_3", "flux_4"]
            level_names = ["level_main", "level_1", "level_2", "level_3", "level_4"]

            txt_file.write("\nMSE por sensor de fluxo:\n")
            for i, name in enumerate(flux_names):
                txt_file.write(f"  {name}: {mean_squared_error(flux_true[:, i], flux_preds[:, i]):.6f}\n")

            txt_file.write("\nMétricas por sensor de nível:\n")
            for i, name in enumerate(level_names):
                y_true = level_true[:, i]
                y_pred = level_preds[:, i]

                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)

                true_1, true_0 = np.sum(y_true == 1), np.sum(y_true == 0)
                pred_1, pred_0 = np.sum(y_pred == 1), np.sum(y_pred == 0)

                txt_file.write(
                    f"  {name}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f} | "
                    f"True (1: {true_1}, 0: {true_0}) | Pred (1: {pred_1}, 0: {pred_0})\n"
                )



if __name__ == "__main__":
    main()