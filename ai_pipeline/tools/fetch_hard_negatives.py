"""CLI tool to fetch hard-negative audio via yt-dlp + ffmpeg and slice into 2s 16kHz mono WAVs."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List

from ai_pipeline.src.audio_io import (
    load_audio_mono_16k,
    load_config,
    normalize_window,
    save_wav_16k_pcm16,
    slice_windows,
)

SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _sanitize_id(val: str) -> str:
    return SAFE_ID_RE.sub("_", val).strip("_") or "clip"


def fetch_and_slice_url(
    url: str,
    category: str,
    out_dir: Path,
    yt_dlp_bin: str = "yt-dlp",
    ffmpeg_bin: str = "D:/MSYS2/ucrt64/bin/ffmpeg.exe",
    max_duration: int = 120,
    target_sr: int = 16000,
    window_samples: int = 32000,
    hop_samples: int = 32000,
) -> List[dict]:
    """Download single URL audio using yt-dlp + ffmpeg, slice into 2s WAVs, return manifest rows."""
    ffmpeg_dir = str(Path(ffmpeg_bin).parent)
    rows: List[dict] = []

    with tempfile.TemporaryDirectory(prefix="crycare_hn_") as tmp:
        tmp_dir = Path(tmp)
        id_cmd = [yt_dlp_bin, "--get-id", "--no-playlist", url]
        id_proc = subprocess.run(id_cmd, capture_output=True, text=True, check=False, timeout=45)
        raw_id = (
            id_proc.stdout.strip().splitlines()[0]
            if id_proc.returncode == 0 and id_proc.stdout.strip()
            else "item"
        )
        video_id = _sanitize_id(raw_id)

        out_tmpl = str(tmp_dir / f"{video_id}.%(ext)s")
        base_cmd = [
            yt_dlp_bin,
            "--no-playlist",
            "--extract-audio",
            "--audio-format",
            "wav",
            "--ffmpeg-location",
            ffmpeg_dir,
            "--download-sections",
            f"*0-{int(max_duration)}",
            "--postprocessor-args",
            f"ffmpeg:-ar {target_sr} -ac 1 -c:a pcm_s16le -t {int(max_duration)}",
            "-o",
            out_tmpl,
        ]
        # Try default client first; if YouTube returns 403/JS warning, fallback to android player client
        proc = subprocess.run(base_cmd + [url], capture_output=True, text=True, check=False, timeout=120)
        if proc.returncode != 0:
            fallback_cmd = base_cmd + ["--extractor-args", "youtube:player_client=android", url]
            proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False, timeout=120)
            if proc2.returncode != 0:
                raise RuntimeError(f"yt-dlp failed for {url}: {proc2.stderr.strip() or proc.stderr.strip()}")

        wav_candidates = list(tmp_dir.glob("*.wav"))
        if not wav_candidates:
            raise RuntimeError(f"No WAV output produced for {url}")
        src_wav = wav_candidates[0]

        y, _ = load_audio_mono_16k(src_wav, target_sr=target_sr, ffmpeg_bin=ffmpeg_bin)
        max_samples = int(max_duration) * target_sr
        if len(y) > max_samples:
            y = y[:max_samples]

        windows = slice_windows(y, window_samples=window_samples, hop_samples=hop_samples)
        clip_dir = out_dir / category / video_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        parent_id = f"yt::{category}::{video_id}"

        for idx, win in enumerate(windows):
            y_norm, dbfs, clip_ratio = normalize_window(win, window_samples=window_samples)
            if dbfs < -60.0:
                continue
            win_path = clip_dir / f"{video_id}_{idx:04d}.wav"
            save_wav_16k_pcm16(win_path, y_norm, sr=target_sr)
            rows.append(
                {
                    "window_id": f"{parent_id}::{idx:04d}",
                    "wav_path": str(win_path),
                    "label": 0,
                    "parent_id": parent_id,
                    "source": "hard_negatives",
                    "category": category,
                    "duration_s": round(window_samples / float(target_sr), 3),
                    "dbfs": round(dbfs, 3),
                    "clip_ratio": round(clip_ratio, 4),
                    "url": url,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch hard-negative audio via yt-dlp + ffmpeg.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--urls", type=str, default=None, help="Path to text file with one URL per line")
    parser.add_argument("--url", type=str, action="append", default=[], help="Single URL (repeatable)")
    parser.add_argument("--category", type=str, default="female_high", help="Hard negative category")
    parser.add_argument("--max-duration", type=int, default=120, help="Max seconds per URL")
    parser.add_argument("--out-dir", type=str, default=None, help="Output dir (default: DATA_EXTERNAL_DIR/hard_negatives)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ffmpeg_bin = cfg["paths"]["ffmpeg_bin"]
    target_sr = int(cfg["audio"]["target_sr"])
    window_samples = int(cfg["audio"]["window_samples"])
    out_dir = Path(args.out_dir) if args.out_dir else (Path(cfg["paths"]["data_external_dir"]) / "hard_negatives")
    out_dir.mkdir(parents=True, exist_ok=True)

    urls: List[str] = list(args.url)
    if args.urls:
        with Path(args.urls).open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    urls.append(s)

    if not urls:
        raise SystemExit("Provide --urls <file> or --url <url>.")

    import sys

    yt_dlp_exe = Path(sys.executable).parent / ("yt-dlp.exe" if Path(sys.executable).suffix == ".exe" else "yt-dlp")
    yt_dlp_bin = str(yt_dlp_exe) if yt_dlp_exe.exists() else "yt-dlp"

    all_rows: List[dict] = []
    for url in urls:
        try:
            rows = fetch_and_slice_url(
                url=url,
                category=args.category,
                out_dir=out_dir,
                yt_dlp_bin=yt_dlp_bin,
                ffmpeg_bin=ffmpeg_bin,
                max_duration=args.max_duration,
                target_sr=target_sr,
                window_samples=window_samples,
                hop_samples=window_samples,
            )
            print(f"[fetch_hard_negatives] {url} -> {len(rows)} windows", flush=True)
            all_rows.extend(rows)
        except Exception as exc:
            print(f"[fetch_hard_negatives][WARN] {url} failed: {exc}", flush=True)

    manifest_path = out_dir / "manifest.csv"
    existing_rows: List[dict] = []
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))

    merged_by_id = {r["window_id"]: r for r in existing_rows if "window_id" in r}
    for r in all_rows:
        merged_by_id[r["window_id"]] = r
    merged = list(merged_by_id.values())

    fieldnames = [
        "window_id",
        "wav_path",
        "label",
        "parent_id",
        "source",
        "category",
        "duration_s",
        "dbfs",
        "clip_ratio",
        "url",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in merged:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"[fetch_hard_negatives] Saved {len(all_rows)} new windows; manifest at {manifest_path}")


if __name__ == "__main__":
    main()
