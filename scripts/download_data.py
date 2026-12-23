#!/usr/bin/env python3
"""Download the public 2717-student sample workbook."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_DOWNLOAD_URL, RAW_XLSX  # noqa: E402


def main() -> None:
    RAW_XLSX.parent.mkdir(parents=True, exist_ok=True)
    if RAW_XLSX.exists() and RAW_XLSX.stat().st_size > 100_000:
        print(f"already exists: {RAW_XLSX}")
        return
    print(f"downloading {DATA_DOWNLOAD_URL}")
    urllib.request.urlretrieve(DATA_DOWNLOAD_URL, RAW_XLSX)
    print(f"saved {RAW_XLSX} ({RAW_XLSX.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
