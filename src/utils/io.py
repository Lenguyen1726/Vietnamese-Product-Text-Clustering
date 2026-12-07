"""Shared input/output helpers. Coordinate changes with TV1."""
from pathlib import Path
import pandas as pd

def read_listings(path: str | Path) -> pd.DataFrame:
    """Read a listings CSV. Validate required columns in the caller."""
    return pd.read_csv(path)

def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Create parent directories and save a dataframe as CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
