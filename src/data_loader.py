from pathlib import Path

import pandas as pd

from .config import DATA_DIR


def find_dataset_path(data_dir: Path | None = None) -> Path:
    """Locate the first CSV dataset inside the data folder."""
    search_dir = data_dir or DATA_DIR
    csv_files = sorted(search_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "Dataset not found. Please place the PaySim CSV dataset inside the data/ folder."
        )
    return csv_files[0]


def load_dataset(data_dir: Path | None = None) -> pd.DataFrame:
    """Load the dataset from the first available CSV file."""
    dataset_path = find_dataset_path(data_dir)
    return pd.read_csv(dataset_path)
