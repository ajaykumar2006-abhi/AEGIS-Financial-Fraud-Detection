"""Reproducible acquisition of the ULB credit-card fraud dataset.

Source: Andrea Dal Pozzolo, Olivier Caelen and Gianluca Bontempi, ULB Machine
Learning Group / Worldline, 2013. Public copy: OpenML dataset 1597.
The script retains all fraud records and a deterministic 50,000-row legitimate
sample so the demonstration runs comfortably on a CPU-only laptop. Run from the
AEGIS project folder: python data/download_data.py
"""
from __future__ import annotations

import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
URL = "https://www.openml.org/data/get_csv/1673544/phpKo8OWT.csv"
DESTINATION = PROJECT / "data" / "creditcard_sample.csv"


def download() -> None:
    print("Downloading the public credit-card transaction dataset...")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (AEGIS dataset acquisition script)"})
    with tempfile.TemporaryDirectory() as tmp:
        raw_path = Path(tmp) / "creditcard.csv"
        with urllib.request.urlopen(request, timeout=240) as response, raw_path.open("wb") as target:
            target.write(response.read())
        df = pd.read_csv(raw_path, dtype={"Class": str})
    df.columns = [str(c).strip() for c in df.columns]
    df["Class"] = df["Class"].astype(str).str.replace(r"[^01]", "", regex=True).astype(int)
    legitimate = df[df["Class"] == 0].sample(n=50_000, random_state=42)
    fraud = df[df["Class"] == 1]
    sample = pd.concat([legitimate, fraud]).sort_values("Time").reset_index(drop=True)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(DESTINATION, index=False)
    print(f"Wrote {len(sample):,} transactions ({sample.Class.sum():,} fraud) to {DESTINATION}")


if __name__ == "__main__":
    download()
