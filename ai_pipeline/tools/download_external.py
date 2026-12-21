"""Download and selectively extract external hard-negative datasets (ESC-50 & MUSAN) onto D:\\."""

from __future__ import annotations

import argparse
import csv
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from ai_pipeline.src.audio_io import load_config

ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"
MUSAN_MIRRORS = {
    "openslr": "https://www.openslr.org/resources/17/musan.tar.gz",
    "magicdata": "https://openslr.magicdatatech.com/resources/17/musan.tar.gz",
    "elda": "https://openslr.elda.org/resources/17/musan.tar.gz",
}


def _download_file(url: str, dest: Path, resume: bool = True) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    existing_size = tmp_dest.stat().st_size if (resume and tmp_dest.exists()) else 0

    headers = {"User-Agent": "CryCare-DataPipeline/1.0"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        total_header = resp.headers.get("Content-Length")
        chunk_total = int(total_header) if total_header and total_header.isdigit() else None

        if status == 206 and existing_size > 0:
            mode = "ab"
            initial = existing_size
            total = (existing_size + chunk_total) if chunk_total is not None else None
        else:
            mode = "wb"
            initial = 0
            total = chunk_total

        with tmp_dest.open(mode) as out_f, tqdm(
            total=total,
            initial=initial,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as pbar:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                pbar.update(len(buf))

    tmp_dest.replace(dest)
    return dest


def _check_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024 ** 3)


def download_esc50(external_dir: Path, force: bool = False) -> Path:
    """Download ESC-50, extract audio + meta, verify crying_baby exclusion info, remove ZIP."""
    esc_dir = external_dir / "esc50"
    meta_csv = esc_dir / "meta" / "esc50.csv"
    audio_dir = esc_dir / "audio"
    if meta_csv.exists() and audio_dir.exists() and not force:
        print(f"[ESC-50] Already extracted at {esc_dir}")
        return esc_dir

    free_gb = _check_free_gb(external_dir)
    if free_gb < 2.0:
        raise RuntimeError(f"Insufficient disk space in {external_dir}: {free_gb:.2f} GB free (< 2 GB)")

    zip_path = external_dir / "esc50_master.zip"
    print(f"[ESC-50] Downloading from {ESC50_URL} -> {zip_path}")
    _download_file(ESC50_URL, zip_path, resume=False)

    if esc_dir.exists():
        shutil.rmtree(esc_dir)
    esc_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            for member in tqdm(members, desc="Extracting ESC-50", unit="file"):
                parts = Path(member).parts
                if len(parts) < 2:
                    continue
                sub = Path(*parts[1:])
                if parts[1] not in ("audio", "meta"):
                    continue
                target = esc_dir / sub
                if member.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    finally:
        if zip_path.exists():
            zip_path.unlink()
            print(f"[ESC-50] Deleted archive {zip_path}")

    crying_count = 0
    total_count = 0
    with meta_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total_count += 1
            if row.get("category") == "crying_baby":
                crying_count += 1
    print(f"[ESC-50] Extracted {total_count} entries ({crying_count} crying_baby excluded at ingest).")
    return esc_dir


def download_musan(
    external_dir: Path,
    force: bool = False,
    min_free_gb: float = 25.0,
    mirror: str = "openslr",
) -> Path:
    """
    Download MUSAN onto external_dir (D:\\), selectively extract ONLY musan/music/
    and musan/speech/, and immediately delete musan.tar.gz to save ~11 GB.
    """
    musan_dir = external_dir / "musan"
    music_dir = musan_dir / "music"
    speech_dir = musan_dir / "speech"
    if music_dir.exists() and speech_dir.exists() and not force:
        n_music = sum(1 for _ in music_dir.rglob("*.wav"))
        n_speech = sum(1 for _ in speech_dir.rglob("*.wav"))
        if n_music > 0 and n_speech > 0:
            print(f"[MUSAN] Already extracted at {musan_dir} (music={n_music}, speech={n_speech})")
            return musan_dir

    free_gb = _check_free_gb(external_dir)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient free space in {external_dir}: {free_gb:.2f} GB free "
            f"(requires >= {min_free_gb:.1f} GB for MUSAN download + selective extract)"
        )

    url = MUSAN_MIRRORS.get(mirror, MUSAN_MIRRORS["openslr"])
    tgz_path = external_dir / "musan.tar.gz"
    print(f"[MUSAN] Free space OK ({free_gb:.2f} GB). Downloading {url} -> {tgz_path}")
    _download_file(url, tgz_path, resume=True)

    musan_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    try:
        with tarfile.open(tgz_path, "r:gz") as tf:
            for member in tf:
                norm_name = member.name.lstrip("./")
                if not (
                    norm_name.startswith("musan/music/")
                    or norm_name.startswith("musan/speech/")
                    or norm_name in ("musan/music", "musan/speech")
                ):
                    continue
                rel = Path(norm_name).relative_to("musan")
                target = (musan_dir / rel).resolve()
                if not str(target).startswith(str(musan_dir.resolve())):
                    continue
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        extracted += 1
                        if extracted % 200 == 0:
                            print(f"[MUSAN] Extracted {extracted} files...", flush=True)
    finally:
        if tgz_path.exists():
            tgz_path.unlink()
            print(f"[MUSAN] Deleted archive {tgz_path}")

    print(f"[MUSAN] Selective extraction complete: {extracted} files in {musan_dir}")
    return musan_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download external hard-negative datasets (ESC-50, MUSAN).")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--skip-esc50", action="store_true", help="Skip ESC-50 download")
    parser.add_argument("--skip-musan", action="store_true", help="Skip MUSAN download")
    parser.add_argument(
        "--mirror",
        choices=list(MUSAN_MIRRORS.keys()),
        default="openslr",
        help="MUSAN download mirror",
    )
    parser.add_argument("--force", action="store_true", help="Force re-download and extract")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ext_dir = Path(cfg["paths"]["data_external_dir"])

    if not args.skip_esc50:
        download_esc50(ext_dir, force=args.force)
    if not args.skip_musan:
        download_musan(ext_dir, force=args.force, mirror=args.mirror)


if __name__ == "__main__":
    main()
