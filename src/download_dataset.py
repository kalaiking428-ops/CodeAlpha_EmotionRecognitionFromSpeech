"""Dataset downloader for RAVDESS and EMO-DB speech emotion corpora."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from src.config import EMODB_URL, RAVDESS_URL, RAW_DATA_DIR


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file with simple progress logging."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=120) as response:
        total = response.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        with open(dest, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = downloaded * 100.0 / total_bytes
                    print(
                        f"\rDownloading {dest.name}: {downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\rDownloading {dest.name}: {downloaded / 1e6:.1f} MB", end="", flush=True)
    print()
    return dest


def download_and_extract(dataset: str, force: bool = False) -> Path:
    """Download and extract the requested speech emotion dataset."""
    dataset = dataset.lower()
    if dataset == "ravdess":
        target_dir = RAW_DATA_DIR / "ravdess"
        url = RAVDESS_URL
        zip_name = "Audio_Speech_Actors_01-24.zip"
    elif dataset == "emodb":
        target_dir = RAW_DATA_DIR / "emodb"
        url = EMODB_URL
        zip_name = "emodb.zip"
    else:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choose 'ravdess' or 'emodb'.")

    existing_wavs = list(target_dir.rglob("*.wav")) if target_dir.exists() else []
    if existing_wavs and not force:
        print(f"Dataset '{dataset}' already present ({len(existing_wavs)} .wav files) at {target_dir}")
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / zip_name

    if force or not zip_path.exists():
        print(f"Fetching {dataset.upper()} dataset from {url} ...")
        download_file(url, zip_path)

    print(f"Extracting {zip_path.name} into {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    zip_path.unlink(missing_ok=True)
    wav_count = len(list(target_dir.rglob("*.wav")))
    print(f"Ready: {wav_count} .wav files extracted to {target_dir}")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download speech emotion dataset (RAVDESS or EMO-DB).")
    parser.add_argument("--dataset", choices=["ravdess", "emodb"], default="ravdess", help="Dataset to download.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = parser.parse_args()
    download_and_extract(args.dataset, force=args.force)


if __name__ == "__main__":
    main()
