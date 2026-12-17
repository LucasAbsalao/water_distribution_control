from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
import torch
import numpy as np
from sklearn.preprocessing import MinMaxScaler

DATA_DIR = Path("data")
ANNOTATION_FILE = DATA_DIR / "teste_padrao/p0_v0001.csv"


class CSVDatasetTimeSeries(Dataset):
    def __init__(self, annotations_file: Path, seq_length:int, transform=None, target_transform=None):
        self.dataframe = pd.read_csv(annotations_file)
        self.seq_length = seq_length
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.dataframe) - self.seq_length

    def __getitem__(self, idx):
        sensors = torch.tensor(self.dataframe.iloc[idx:idx+self.seq_length, 3:8].values, dtype = torch.float32)
        labels = torch.tensor(self.dataframe.iloc[idx:idx+self.seq_length, 8:18].values, dtype=torch.float32)
        if self.transform:
            sensors = self.transform(sensors)
        if self.target_transform:
            labels = self.target_transform(labels)
        return sensors, labels


def generate_train_test(dataframe, train_split:float):
    split_idx = int(train_split * len(dataframe))
    train_dataframe = dataframe.iloc[:split_idx].copy()
    test_dataframe = dataframe.iloc[split_idx:].copy()

    continuos_values_columns = ['water_pump', 'flux_main', 'flux_1', 'flux_2', 'flux_3', 'flux_4']
    min_max_scaler = MinMaxScaler()

    train_dataframe[continuos_values_columns] = min_max_scaler.fit_transform(train_dataframe[continuos_values_columns])
    test_dataframe[continuos_values_columns] = min_max_scaler.transform(test_dataframe[continuos_values_columns]) 

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    train_dataframe.to_csv(train_path, index=False, header=True)
    test_dataframe.to_csv(test_path, index=False, header=True)

    return train_path.resolve(), test_path.resolve(), min_max_scaler




if __name__ == "__main__":
    training_data = CSVDatasetTimeSeries(annotations_file=ANNOTATION_FILE,
                                        seq_length=20)