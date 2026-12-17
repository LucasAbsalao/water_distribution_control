from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

DATA_DIR = Path("data")
ANNOTATION_FILE = DATA_DIR / "teste_padrao/p0_v0001.csv"

INPUT_COLS = ["water_pump", "valve_1", "valve_2", "valve_3", "valve_4", "dt"]
CONTINUOUS_INPUT_COLS = ["water_pump", "dt"]
FLUX_COLS = ["flux_main", "flux_1", "flux_2", "flux_3", "flux_4"]
LEVEL_COLS = ["level_1", "level_2", "level_3", "level_4"]


class CSVDatasetTimeSeries(Dataset):
    def __init__(
        self,
        annotations_file: Path,
        seq_length: int,
        transform=None,
        target_transform=None,
    ):
        self.dataframe = pd.read_csv(annotations_file)
        self.seq_length = seq_length
        self.transform = transform
        self.target_transform = target_transform

        self.inputs = self.dataframe[INPUT_COLS].to_numpy(dtype=np.float32)
        self.flux_targets = self.dataframe[FLUX_COLS].to_numpy(dtype=np.float32)
        self.level_targets = self.dataframe[LEVEL_COLS].to_numpy(dtype=np.float32)

        # Build valid window start indices strictly within each contiguous block_id
        self.valid_starts: list[int] = []
        if "block_id" in self.dataframe.columns:
            block_ids = self.dataframe["block_id"].to_numpy()
            unique_blocks = pd.unique(block_ids)
            for bid in unique_blocks:
                idxs = np.flatnonzero(block_ids == bid)
                if len(idxs) >= self.seq_length:
                    start_pos = int(idxs[0])
                    end_pos = int(idxs[-1])
                    # Ensure block is contiguous in the dataframe
                    if end_pos - start_pos + 1 == len(idxs):
                        self.valid_starts.extend(
                            range(start_pos, end_pos - self.seq_length + 2)
                        )
                    else:
                        # Handle non-contiguous slices safely by splitting into runs
                        breaks = np.where(np.diff(idxs) > 1)[0] + 1
                        for run in np.split(idxs, breaks):
                            if len(run) >= self.seq_length:
                                self.valid_starts.extend(
                                    range(int(run[0]), int(run[-1]) - self.seq_length + 2)
                                )
        else:
            if len(self.dataframe) >= self.seq_length:
                self.valid_starts = list(range(len(self.dataframe) - self.seq_length + 1))

    def __len__(self):
        return len(self.valid_starts)

    def __getitem__(self, idx):
        start = self.valid_starts[idx]
        end = start + self.seq_length

        sensors = torch.from_numpy(self.inputs[start:end])
        flux_label = torch.from_numpy(self.flux_targets[end - 1])
        level_label = torch.from_numpy(self.level_targets[end - 1])

        if self.transform:
            sensors = self.transform(sensors)
        if self.target_transform:
            flux_label, level_label = self.target_transform((flux_label, level_label))

        return sensors, flux_label, level_label


def prepare_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Sort chronologically within each session, keep water_pump == 0 rows, and add dt feature."""
    if "session_id" in dataframe.columns:
        df = (
            dataframe.sort_values(by=["session_id", "timestamp"])
            .reset_index(drop=True)
            .copy()
        )
        df["dt"] = (
            df.groupby("session_id")["elapsed_s"]
            .diff()
            .fillna(0.0)
            .clip(lower=0.0)
        )
    else:
        df = dataframe.sort_values(by="timestamp").reset_index(drop=True).copy()
        df["dt"] = df["elapsed_s"].diff().fillna(0.0).clip(lower=0.0)
    return df


def _assign_session_blocks(sub_df: pd.DataFrame, n_blocks: int, start_block_id: int) -> np.ndarray:
    """Partition a single contiguous session into n_blocks aligned to 'caso' boundaries."""
    n = len(sub_df)
    block_ids = np.full(n, start_block_id, dtype=int)
    if n_blocks <= 1:
        return block_ids

    if "caso" not in sub_df.columns:
        edges = np.linspace(0, n, n_blocks + 1, dtype=int)
        for b in range(n_blocks):
            block_ids[edges[b] : edges[b + 1]] = start_block_id + b
        return block_ids

    casos = sub_df["caso"].to_numpy()
    change_points = np.flatnonzero(casos[1:] != casos[:-1]) + 1
    change_points = np.concatenate(([0], change_points, [n]))

    target_edges = np.linspace(0, n, n_blocks + 1)
    chosen_edges = [0]
    for b in range(1, n_blocks):
        candidates = change_points[change_points > chosen_edges[-1]]
        if len(candidates) == 0:
            break
        nearest = int(candidates[np.argmin(np.abs(candidates - target_edges[b]))])
        if nearest < n:
            chosen_edges.append(nearest)
    chosen_edges.append(n)

    for b in range(len(chosen_edges) - 1):
        block_ids[chosen_edges[b] : chosen_edges[b + 1]] = start_block_id + b

    return block_ids


def _assign_contiguous_blocks(dataframe: pd.DataFrame, n_blocks: int) -> pd.Series:
    """Partition rows into ~n_blocks contiguous blocks without crossing session_id or caso boundaries."""
    if "session_id" not in dataframe.columns:
        ids = _assign_session_blocks(dataframe, n_blocks=n_blocks, start_block_id=0)
        return pd.Series(ids, index=dataframe.index)

    total_len = len(dataframe)
    block_ids = np.zeros(total_len, dtype=int)
    sessions = pd.unique(dataframe["session_id"])

    # Allocate blocks per session proportionally (at least 1 per session)
    session_lens = [int((dataframe["session_id"] == s).sum()) for s in sessions]
    raw_alloc = [max(1, round(n_blocks * (L / total_len))) for L in session_lens]

    next_block_id = 0
    for s, k in zip(sessions, raw_alloc):
        mask = (dataframe["session_id"] == s).to_numpy()
        sub_df = dataframe.loc[mask]
        sub_ids = _assign_session_blocks(sub_df, n_blocks=k, start_block_id=next_block_id)
        block_ids[mask] = sub_ids
        next_block_id = int(sub_ids.max()) + 1

    return pd.Series(block_ids, index=dataframe.index)


def _select_stratified_blocks(
    dataframe: pd.DataFrame,
    n_val_blocks: int,
    n_test_blocks: int,
) -> tuple[list[int], list[int], list[int]]:
    """Select contiguous blocks for val and test so every split covers all active level sensors."""
    blocks = sorted(dataframe["block_id"].unique().tolist())
    n_blocks = len(blocks)
    if n_val_blocks + n_test_blocks >= n_blocks:
        raise ValueError("n_val_blocks + n_test_blocks must be less than total blocks")

    # Compute per-block positive rates for LEVEL_COLS
    block_pos = {
        b: dataframe.loc[dataframe["block_id"] == b, LEVEL_COLS].sum().to_numpy(dtype=float)
        for b in blocks
    }
    block_len = {b: int((dataframe["block_id"] == b).sum()) for b in blocks}
    global_rate = dataframe[LEVEL_COLS].mean().to_numpy(dtype=float)

    from itertools import combinations

    def pick_best_subset(available: list[int], k: int) -> list[int]:
        best_subset = None
        best_score = float("inf")
        for comb in combinations(available, k):
            total_len = sum(block_len[b] for b in comb)
            pos_sum = sum(block_pos[b] for b in comb)
            rate = pos_sum / max(total_len, 1)
            # Heavily penalize missing any active level sensor
            missing_penalty = 100.0 * np.sum((global_rate > 0) & (pos_sum == 0))
            rate_diff = np.sum(np.abs(rate - global_rate))
            score = missing_penalty + rate_diff
            if score < best_score:
                best_score = score
                best_subset = list(comb)
        return best_subset

    # Pick test blocks first, then val blocks from the remaining blocks
    test_ids = pick_best_subset(blocks, n_test_blocks)
    remaining = [b for b in blocks if b not in test_ids]
    val_ids = pick_best_subset(remaining, n_val_blocks)
    train_ids = [b for b in remaining if b not in val_ids]

    return train_ids, val_ids, test_ids


def generate_train_val_test(
    dataframe: pd.DataFrame,
    n_blocks: int = 10,
    n_val_blocks: int = 2,
    n_test_blocks: int = 2,
):
    df = prepare_dataframe(dataframe)
    df["block_id"] = _assign_contiguous_blocks(df, n_blocks=n_blocks)

    train_ids, val_ids, test_ids = _select_stratified_blocks(
        df, n_val_blocks=n_val_blocks, n_test_blocks=n_test_blocks
    )

    train_df = df[df["block_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["block_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["block_id"].isin(test_ids)].reset_index(drop=True)

    # Fit scalers strictly on training data
    input_scaler = MinMaxScaler()
    flux_scaler = MinMaxScaler()

    default_dt = float(train_df["dt"].median())

    train_df[CONTINUOUS_INPUT_COLS] = input_scaler.fit_transform(
        train_df[CONTINUOUS_INPUT_COLS]
    )
    val_df[CONTINUOUS_INPUT_COLS] = input_scaler.transform(val_df[CONTINUOUS_INPUT_COLS])
    test_df[CONTINUOUS_INPUT_COLS] = input_scaler.transform(
        test_df[CONTINUOUS_INPUT_COLS]
    )

    train_df[FLUX_COLS] = flux_scaler.fit_transform(train_df[FLUX_COLS])
    val_df[FLUX_COLS] = flux_scaler.transform(val_df[FLUX_COLS])
    test_df[FLUX_COLS] = flux_scaler.transform(test_df[FLUX_COLS])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "train.csv"
    val_path = DATA_DIR / "val.csv"
    test_path = DATA_DIR / "test.csv"

    train_df.to_csv(train_path, index=False, header=True)
    val_df.to_csv(val_path, index=False, header=True)
    test_df.to_csv(test_path, index=False, header=True)

    split_info = {
        "train_blocks": train_ids,
        "val_blocks": val_ids,
        "test_blocks": test_ids,
        "scalers": {
            "input_cols": CONTINUOUS_INPUT_COLS,
            "input_min": input_scaler.data_min_.tolist(),
            "input_max": input_scaler.data_max_.tolist(),
            "flux_cols": FLUX_COLS,
            "flux_min": flux_scaler.data_min_.tolist(),
            "flux_max": flux_scaler.data_max_.tolist(),
            "default_dt": default_dt,
        },
    }
    return train_path.resolve(), val_path.resolve(), test_path.resolve(), flux_scaler, split_info


if __name__ == "__main__":
    training_data = CSVDatasetTimeSeries(
        annotations_file=ANNOTATION_FILE,
        seq_length=20,
    )
