"""Dataset inventory, canonical parent_id grouping, MD5 deduplication & leakage audit."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf

from ai_pipeline.src.audio_io import AUDIO_EXTENSIONS, compute_md5, load_config

UUID_RE = re.compile(r"^([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})")
UUID_SEARCH_RE = re.compile(r"([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})")
ESC50_SRC_RE = re.compile(r"[1-5]-(\d+)-[A-Z]-\d+")
BUTEMBO_AUG_RE = re.compile(
    r"_(?:pitch_shifted|time_stretched|volume_changed|with_noise|vol.*|wit.*|pit.*|tim.*)$",
    flags=re.IGNORECASE,
)
INFANT_NAMED_SPEAKERS = ("sugianto", "yasin", "yudi", "natan")


@dataclass
class AudioRecord:
    path: str
    rel_path: str
    source: str
    label: int
    category: str
    parent_id: str
    ext: str
    size_bytes: int
    is_preaug: bool = False
    has_verified_parent_id: bool = True
    is_positive_cryceleb: bool = False
    split_override: Optional[str] = None
    md5: Optional[str] = None
    duration_s: Optional[float] = None
    samplerate: Optional[int] = None


def _is_audio_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith(".")


def _canonical_crycare_datasets_meta(stem: str) -> tuple[str, str]:
    """
    Derive (category, canonical parent_id) for files inside crycare_datasets/*
    with zero cross-source leakage against 01_audio_cry_sample, 02_donateacry_corpus,
    03_Baby Cry Dataset, and external/esc50.
    """
    low = stem.lower()
    if "__" in stem:
        raw_prefix, rest = stem.split("__", 1)
    else:
        raw_prefix, rest = stem, stem

    pref_low = raw_prefix.lower()
    if pref_low.startswith("vocalset_"):
        category = "vocalset"
    elif pref_low.startswith("ravdess_song"):
        category = "ravdess_song"
    elif pref_low.startswith("ravdess_speech"):
        category = "ravdess_speech"
    elif pref_low.startswith("musdb18_mixture"):
        category = "musdb18_mixture"
    elif pref_low.startswith("musdb18_vocals"):
        category = "musdb18_vocals"
    elif pref_low.startswith("mir1k"):
        category = "mir1k"
    elif pref_low.startswith("hfbaidu"):
        category = "hfbaidu"
    elif pref_low.startswith("donateacry"):
        category = "donateacry"
    elif pref_low.startswith("hfbcc_baby_laugh"):
        category = "hfbcc_baby_laugh"
    elif pref_low.startswith("hfbcc_"):
        category = "hfbcc"
    elif pref_low.startswith("axondata"):
        category = "axondata"
    elif pref_low.startswith("demand"):
        category = "demand"
    elif pref_low.startswith("mssnsd"):
        category = "mssnsd"
    else:
        category = pref_low

    # Canonical parent_id rules (SPEC §4.1)
    if pref_low.startswith("donateacry"):
        m = UUID_SEARCH_RE.search(rest)
        uid = m.group(1).lower() if m else rest.lower()
        return category, f"donateacry::{uid}"

    if pref_low.startswith("esc50_"):
        m = ESC50_SRC_RE.search(rest)
        src_id = m.group(1) if m else rest
        return category, f"esc50::{src_id}"

    if pref_low.startswith("axondata_smartphone"):
        return category, f"01_sample::{rest}"

    if pref_low.startswith("hfbcc_"):
        m_num_c = re.match(r"^(\d+)c$", rest, flags=re.IGNORECASE)
        if m_num_c:
            return category, f"03_babycry::{m_num_c.group(1)}"
        # Remaining hfbcc_* segments e.g. laugh_1.m4a_0 -> hfbcc::laugh_1
        base = re.sub(r"_\d+$", "", rest)
        base = re.sub(r"\.(?:wav|m4a|mp3|ogg|flac)$", "", base, flags=re.IGNORECASE)
        return category, f"hfbcc::{base}"

    if pref_low.startswith("ravdess_"):
        actor_id = rest.rsplit("-", 1)[-1]
        return category, f"ravdess::actor_{actor_id}"

    if pref_low.startswith("vocalset_"):
        m_singer = re.match(r"^([fm]\d+)_", rest, flags=re.IGNORECASE)
        singer = m_singer.group(1).lower() if m_singer else rest.lower()
        return category, f"vocalset::{singer}"

    if pref_low.startswith("musdb18_"):
        last_part = stem.rsplit("__", 1)[-1]
        track = re.sub(r"\.stem_seg\d+.*$", "", last_part, flags=re.IGNORECASE)
        return category, f"musdb18::{track}"

    if pref_low.startswith("mir1k_"):
        parts = rest.split("_")
        singer_song = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else rest
        return category, f"mir1k::{singer_song}"

    if pref_low.startswith("us8k_"):
        fs_id = rest.split("-", 1)[0]
        return category, f"us8k::{fs_id}"

    if pref_low.startswith("demand_"):
        env_name = pref_low[len("demand_") :] or rest.split("_", 1)[0].lower()
        return category, f"demand::{env_name}"

    if low.startswith("mssnsd_"):
        base = re.sub(r"^mssnsd_noise_(?:train|test)_", "", stem, flags=re.IGNORECASE)
        base = re.sub(r"_part\d+$", "", base, flags=re.IGNORECASE)
        return "mssnsd", f"mssnsd::{base}"

    if pref_low.startswith("fsd50k_"):
        base = re.sub(r"_(?:seg|part)\d+$", "", rest, flags=re.IGNORECASE)
        return category, f"fsd50k::{base}"

    if pref_low.startswith("hfbaidu_"):
        base = re.sub(r"_(?:seg|part)\d+$", "", rest, flags=re.IGNORECASE)
        return category, f"hfbaidu::{base}"

    return category, f"cc::{stem}"


def _canonical_04_infants_parent(stem: str) -> str:
    low = stem.lower()
    for speaker in INFANT_NAMED_SPEAKERS:
        if speaker in low:
            return f"04_infants::{speaker}"
    cleaned = re.sub(r"[-_]?\d+$", "", low).strip("_- ")
    return f"04_infants::{cleaned or low}"


def _load_05_audio_metadata(dir_05: Path) -> Dict[str, Dict[str, str]]:
    meta_path = dir_05 / "metadata.csv"
    by_rel: Dict[str, Dict[str, str]] = {}
    by_id: Dict[str, Dict[str, str]] = {}
    if not meta_path.exists():
        return {"by_rel": by_rel, "by_id": by_id}
    with meta_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = (row.get("file_name") or "").replace("\\", "/")
            if fn.startswith("audio/"):
                fn_no_prefix = fn[len("audio/") :]
            else:
                fn_no_prefix = fn
            by_rel[fn_no_prefix] = row
            fid = row.get("file_id") or Path(fn).stem
            by_id[fid] = row
    return {"by_rel": by_rel, "by_id": by_id}


def scan_raw_datasets(raw_dir: Path) -> Dict[str, Any]:
    """Scan read-only DATA_RAW_DIR and return structured AudioRecord entries + audit stats."""
    records: List[AudioRecord] = []
    skipped_files: List[Dict[str, str]] = []

    if not raw_dir.exists():
        raise FileNotFoundError(f"data_raw_dir does not exist: {raw_dir}")

    # 1. 01_audio_cry_sample
    d01 = raw_dir / "01_audio_cry_sample"
    if d01.exists():
        for p in sorted(d01.rglob("*")):
            if _is_audio_file(p):
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="01_audio_cry_sample",
                        label=1,
                        category="cry",
                        parent_id=f"01_sample::{p.stem}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                    )
                )

    # 2. 02_donateacry_corpus
    d02 = raw_dir / "02_donateacry_corpus"
    if d02.exists():
        for p in sorted(d02.rglob("*")):
            if _is_audio_file(p):
                m = UUID_SEARCH_RE.search(p.stem)
                uuid_str = m.group(1).lower() if m else p.stem
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="02_donateacry_corpus",
                        label=1,
                        category=p.parent.name,
                        parent_id=f"donateacry::{uuid_str}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                    )
                )

    # 3. 03_Baby Cry Dataset
    d03 = raw_dir / "03_Baby Cry Dataset"
    if d03.exists():
        for p in sorted(d03.rglob("*")):
            if _is_audio_file(p):
                m = UUID_SEARCH_RE.search(p.stem)
                is_gen_preaug = bool(re.match(r"^generated\d+_", p.stem, flags=re.IGNORECASE))
                if m:
                    pid = f"donateacry::{m.group(1).lower()}"
                else:
                    stem_clean = p.stem[:-1] if p.stem.endswith("c") and p.stem[:-1].isdigit() else p.stem
                    pid = f"03_babycry::{stem_clean}"
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="03_Baby Cry Dataset",
                        label=1,
                        category=p.parent.name,
                        parent_id=pid,
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                        is_preaug=is_gen_preaug,
                    )
                )

    # 4. 04_Infants Cry Sound
    d04 = raw_dir / "04_Infants Cry Sound"
    if d04.exists():
        for p in sorted(d04.rglob("*")):
            if _is_audio_file(p):
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="04_Infants Cry Sound",
                        label=1,
                        category=p.parent.name,
                        parent_id=_canonical_04_infants_parent(p.stem),
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                    )
                )

    # 5. 05_audio (CryCeleb2023)
    d05 = raw_dir / "05_audio"
    if d05.exists():
        meta05 = _load_05_audio_metadata(d05)
        for p in sorted(d05.rglob("*")):
            if _is_audio_file(p):
                rel05 = p.relative_to(d05).as_posix()
                row = meta05["by_rel"].get(rel05) or meta05["by_id"].get(p.stem)
                if row:
                    baby_id = str(row["baby_id"]).strip()
                    period = str(row.get("period") or "cry").strip()
                else:
                    # Fallback path structure: <split>/<baby_id>/<period>/<file>.wav
                    parts = p.relative_to(d05).parts
                    baby_id = parts[1] if len(parts) >= 3 else p.stem.split("_")[0]
                    period = parts[2] if len(parts) >= 4 else "cry"
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="05_audio",
                        label=1,
                        category=f"cryceleb_{period}",
                        parent_id=f"cryceleb::{baby_id}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                    )
                )

    # 6. positive
    dpos = raw_dir / "positive"
    if dpos.exists():
        for p in sorted(dpos.rglob("*")):
            if _is_audio_file(p):
                low = p.name.lower()
                if low.startswith("cryceleb_"):
                    pid = f"pos_cryceleb::{p.stem}"
                    is_pos_cc = True
                    verified = False
                elif low.startswith("enesbabycries_"):
                    pid = f"enes::{p.stem}"
                    is_pos_cc = False
                    verified = False
                elif low.startswith("xunfei_"):
                    pid = f"xunfei::{p.stem}"
                    is_pos_cc = False
                    verified = False
                else:
                    pid = f"positive::{p.stem}"
                    is_pos_cc = False
                    verified = False
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="positive",
                        label=1,
                        category="cry_positive",
                        parent_id=pid,
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                        has_verified_parent_id=verified,
                        is_positive_cryceleb=is_pos_cc,
                    )
                )

    # 7. Butembo-baby-cry-dataset (contains only `autres/` = French "others": music_* & autres_*, Non-Cry label=0)
    dbut = raw_dir / "Butembo-baby-cry-dataset"
    if dbut.exists():
        for p in sorted(dbut.rglob("*")):
            if _is_audio_file(p):
                base_id = BUTEMBO_AUG_RE.sub("", p.stem)
                is_preaug = base_id != p.stem
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="Butembo-baby-cry-dataset",
                        label=0,
                        category=p.parent.name,
                        parent_id=f"butembo::{base_id}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                        is_preaug=is_preaug,
                    )
                )

    # 8. noise/06_noise (Speech Commands v0.02)
    dsc = raw_dir / "noise" / "06_noise"
    if dsc.exists():
        for p in sorted(dsc.rglob("*")):
            if "_background_noise_" in p.parts:
                continue
            if _is_audio_file(p):
                speaker_hash = p.stem.split("_nohash_")[0] if "_nohash_" in p.stem else p.stem
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="speech_commands",
                        label=0,
                        category=p.parent.name,
                        parent_id=f"sc02::{speaker_hash}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                    )
                )

    # 9. noise/_background_noise_
    dbg = raw_dir / "noise" / "_background_noise_"
    if dbg.exists():
        for p in sorted(dbg.rglob("*")):
            if _is_audio_file(p):
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="background_noise",
                        label=0,
                        category="ambient",
                        parent_id=f"bg::{p.stem}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                    )
                )

    # 10. noise_high_db (Golden Stress Test)
    dgold = raw_dir / "noise_high_db"
    if dgold.exists():
        for p in sorted(dgold.rglob("*")):
            if _is_audio_file(p):
                records.append(
                    AudioRecord(
                        path=str(p),
                        rel_path=str(p.relative_to(raw_dir)),
                        source="noise_high_db",
                        label=0,
                        category="golden_stress",
                        parent_id=f"golden::{p.stem}",
                        ext=p.suffix.lower(),
                        size_bytes=p.stat().st_size,
                        split_override="golden_stress",
                    )
                )

    # 11. crycare_datasets (0_hard_neg_vocals_music, 0_room_noise, 1_baby_cry_diverse)
    dcc = raw_dir / "crycare_datasets"
    if dcc.exists():
        cc_subsets = [
            ("0_hard_neg_vocals_music", 0, "crycare_datasets_hard_neg"),
            ("0_room_noise", 0, "crycare_datasets_room_noise"),
            ("1_baby_cry_diverse", 1, "crycare_datasets_cry"),
        ]
        for sub_name, lbl, src_name in cc_subsets:
            sub_dir = dcc / sub_name
            if not sub_dir.exists():
                continue
            for p in sorted(sub_dir.rglob("*")):
                if _is_audio_file(p):
                    cat, pid = _canonical_crycare_datasets_meta(p.stem)
                    records.append(
                        AudioRecord(
                            path=str(p),
                            rel_path=str(p.relative_to(raw_dir)),
                            source=src_name,
                            label=lbl,
                            category=cat,
                            parent_id=pid,
                            ext=p.suffix.lower(),
                            size_bytes=p.stat().st_size,
                        )
                    )

    return {"records": records, "skipped_files": skipped_files}


def scan_external_datasets(external_dir: Path) -> Dict[str, Any]:
    """Scan DATA_EXTERNAL_DIR (ESC-50, MUSAN, fetched hard_negatives)."""
    records: List[AudioRecord] = []
    excluded_esc50_crying = 0
    excluded_musan_infant = 0

    try:
        if not external_dir.exists():
            return {
                "records": records,
                "excluded_esc50_crying": 0,
                "excluded_musan_infant": 0,
                "access_denied": False,
            }

        # 1. ESC-50
        esc_dir = external_dir / "esc50"
        esc_csv = esc_dir / "meta" / "esc50.csv"
        esc_audio_dir = esc_dir / "audio"
        if esc_csv.exists() and esc_audio_dir.exists():
            with esc_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cat = (row.get("category") or "").strip()
                    if cat == "crying_baby":
                        excluded_esc50_crying += 1
                        continue
                    fn = (row.get("filename") or "").strip()
                    p = esc_audio_dir / fn
                    if p.exists() and _is_audio_file(p):
                        src_id = (row.get("src_file") or p.stem).strip()
                        records.append(
                            AudioRecord(
                                path=str(p),
                                rel_path=str(p.relative_to(external_dir)),
                                source="esc50",
                                label=0,
                                category=cat,
                                parent_id=f"esc50::{src_id}",
                                ext=p.suffix.lower(),
                                size_bytes=p.stat().st_size,
                            )
                        )

        # 2. MUSAN (music & speech)
        musan_dir = external_dir / "musan"
        for subset, source_name in [("music", "musan_music"), ("speech", "musan_speech")]:
            sub_dir = musan_dir / subset
            if sub_dir.exists():
                for p in sorted(sub_dir.rglob("*")):
                    if _is_audio_file(p):
                        low_str = str(p).lower()
                        if any(tok in low_str for tok in ("infant", "baby_cry", "crying_baby")):
                            excluded_musan_infant += 1
                            continue
                        records.append(
                            AudioRecord(
                                path=str(p),
                                rel_path=str(p.relative_to(external_dir)),
                                source=source_name,
                                label=0,
                                category=p.parent.name,
                                parent_id=f"musan::{p.stem}",
                                ext=p.suffix.lower(),
                                size_bytes=p.stat().st_size,
                            )
                        )

        # 3. Fetched Hard Negatives (hard_negatives/<category>/<video_id>/*.wav)
        hn_dir = external_dir / "hard_negatives"
        if hn_dir.exists():
            for p in sorted(hn_dir.rglob("*")):
                if _is_audio_file(p):
                    rel_parts = p.relative_to(hn_dir).parts
                    category = rel_parts[0] if len(rel_parts) >= 3 else "hard_negative"
                    video_id = rel_parts[1] if len(rel_parts) >= 3 else p.stem
                    records.append(
                        AudioRecord(
                            path=str(p),
                            rel_path=str(p.relative_to(external_dir)),
                            source="hard_negatives",
                            label=0,
                            category=category,
                            parent_id=f"yt::{category}::{video_id}",
                            ext=p.suffix.lower(),
                            size_bytes=p.stat().st_size,
                        )
                    )
    except PermissionError:
        return {
            "records": [],
            "excluded_esc50_crying": 0,
            "excluded_musan_infant": 0,
            "access_denied": True,
        }

    return {
        "records": records,
        "excluded_esc50_crying": excluded_esc50_crying,
        "excluded_musan_infant": excluded_musan_infant,
        "access_denied": False,
    }


def _enrich_md5_and_header(rec: AudioRecord, inspect_header: bool = True) -> AudioRecord:
    p = Path(rec.path)
    rec.md5 = compute_md5(p)
    if inspect_header and rec.ext in {".wav", ".flac", ".ogg"}:
        try:
            info = sf.info(str(p))
            rec.duration_s = round(float(info.duration), 4)
            rec.samplerate = int(info.samplerate)
        except Exception:
            pass
    return rec


def run_audit(
    config_path: str | Path | None = None,
    skip_md5: bool = False,
    workers: int = 8,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["data_raw_dir"])
    ext_dir = Path(cfg["paths"]["data_external_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_scan = scan_raw_datasets(raw_dir)
    ext_scan = scan_external_datasets(ext_dir)
    records: List[AudioRecord] = raw_scan["records"] + ext_scan["records"]

    json_path = out_dir / "dataset_audit_report.json"
    prior_report: Optional[Dict[str, Any]] = None
    if ext_scan.get("access_denied") and json_path.exists():
        try:
            prior_report = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            prior_report = None

    if not skip_md5 and records:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            records = list(ex.map(_enrich_md5_and_header, records))

    # Summarize per source
    source_summary: Dict[str, Dict[str, Any]] = {}
    by_source: Dict[str, List[AudioRecord]] = defaultdict(list)
    for r in records:
        by_source[r.source].append(r)

    for src, recs in sorted(by_source.items()):
        fmt_counts = dict(Counter(r.ext for r in recs))
        sr_counts = dict(Counter(str(r.samplerate) for r in recs if r.samplerate is not None))
        durs = [r.duration_s for r in recs if r.duration_s is not None]
        source_summary[src] = {
            "count": len(recs),
            "label": recs[0].label,
            "unique_parent_ids": len({r.parent_id for r in recs}),
            "preaug_count": sum(1 for r in recs if r.is_preaug),
            "positive_cryceleb_count": sum(1 for r in recs if r.is_positive_cryceleb),
            "unmapped_parent_count": sum(1 for r in recs if not r.has_verified_parent_id),
            "formats": fmt_counts,
            "sample_rates": sr_counts,
            "duration_min_s": min(durs) if durs else None,
            "duration_max_s": max(durs) if durs else None,
            "total_bytes": sum(r.size_bytes for r in recs),
        }

    # MD5 duplication & cross-class collision analysis
    md5_groups: Dict[str, List[AudioRecord]] = defaultdict(list)
    for r in records:
        if r.md5:
            md5_groups[r.md5].append(r)

    exact_dup_groups = [g for g in md5_groups.values() if len(g) > 1]
    exact_dup_extra_files = sum(len(g) - 1 for g in exact_dup_groups)
    cross_source_dups = [
        g for g in exact_dup_groups if len({r.source for r in g}) > 1
    ]
    cross_class_collisions = [
        g for g in exact_dup_groups if len({r.label for r in g}) > 1
    ]

    # Check shared parent_id across sources (e.g. DonateACry UUIDs in 02 & 03)
    parent_sources: Dict[str, set] = defaultdict(set)
    for r in records:
        parent_sources[r.parent_id].add(r.source)
    shared_parents_cross_source = {
        pid: sorted(srcs) for pid, srcs in parent_sources.items() if len(srcs) > 1
    }

    external_preserved = False
    preserved_ext_files = 0
    preserved_ext_non_cry = 0
    preserved_esc50_excluded = ext_scan["excluded_esc50_crying"]
    preserved_musan_excluded = ext_scan["excluded_musan_infant"]
    if ext_scan.get("access_denied") and prior_report is not None:
        ext_sources = {"esc50", "musan_music", "musan_speech", "hard_negatives"}
        for src_name, src_info in prior_report.get("sources", {}).items():
            if src_name in ext_sources and src_name not in source_summary:
                source_summary[src_name] = src_info
                preserved_ext_files += int(src_info.get("count", 0))
                if int(src_info.get("label", 0)) == 0:
                    preserved_ext_non_cry += int(src_info.get("count", 0))
        source_summary = dict(sorted(source_summary.items()))
        preserved_esc50_excluded = int(prior_report.get("totals", {}).get("excluded_esc50_crying_baby", 0))
        preserved_musan_excluded = int(prior_report.get("totals", {}).get("excluded_musan_infant", 0))
        external_preserved = True

    report = {
        "config": {
            "data_raw_dir": str(raw_dir),
            "data_external_dir": str(ext_dir),
            "exclude_positive_cryceleb": cfg["prep"]["exclude_positive_cryceleb"],
            "restrict_unmapped_positive_to_train": cfg["prep"]["restrict_unmapped_positive_to_train"],
            "external_scan_preserved_from_prior": external_preserved,
        },
        "totals": {
            "total_files": len(records) + preserved_ext_files,
            "raw_files": len(raw_scan["records"]),
            "external_files": len(ext_scan["records"]) + preserved_ext_files,
            "cry_files": sum(1 for r in records if r.label == 1),
            "non_cry_files": sum(1 for r in records if r.label == 0) + preserved_ext_non_cry,
            "excluded_esc50_crying_baby": preserved_esc50_excluded,
            "excluded_musan_infant": preserved_musan_excluded,
        },
        "dedup_and_leakage": {
            "unique_md5": len(md5_groups),
            "duplicate_md5_groups": len(exact_dup_groups),
            "duplicate_extra_files": exact_dup_extra_files,
            "cross_source_md5_duplicates": len(cross_source_dups),
            "cross_class_md5_collisions": len(cross_class_collisions),
            "cross_source_shared_parent_ids": len(shared_parents_cross_source),
            "sample_cross_source_dups": [
                [{"source": r.source, "rel_path": r.rel_path} for r in g[:4]]
                for g in cross_source_dups[:10]
            ],
            "sample_cross_class_collisions": [
                [{"source": r.source, "label": r.label, "rel_path": r.rel_path} for r in g[:4]]
                for g in cross_class_collisions[:10]
            ],
        },
        "sources": source_summary,
    }

    md_path = out_dir / "dataset_audit_report.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ext_note = (
        " *(preserved from prior full audit; external dir inaccessible in sandbox)*"
        if external_preserved
        else ""
    )

    md_lines = [
        "# CryCare Dataset Audit Report",
        "",
        f"- **Raw Data Root (Read-Only):** `{raw_dir}`",
        f"- **External Data Root:** `{ext_dir}`{ext_note}",
        f"- **Total Audio Files Scanned:** `{report['totals']['total_files']}` "
        f"(Raw: `{report['totals']['raw_files']}`, External: `{report['totals']['external_files']}`)",
        f"- **Class Balance (Files):** Cry (`1`): `{report['totals']['cry_files']}`, "
        f"Non-Cry (`0`): `{report['totals']['non_cry_files']}`",
        f"- **Excluded ESC-50 `crying_baby`:** `{report['totals']['excluded_esc50_crying_baby']}`",
        "",
        "## Deduplication & Leakage Checks",
        f"- Unique MD5 hashes: `{report['dedup_and_leakage']['unique_md5']}`",
        f"- Exact duplicate groups: `{report['dedup_and_leakage']['duplicate_md5_groups']}` "
        f"(`{report['dedup_and_leakage']['duplicate_extra_files']}` extra files)",
        f"- Cross-source MD5 duplicate groups: `{report['dedup_and_leakage']['cross_source_md5_duplicates']}`",
        f"- Cross-class MD5 collisions: `{report['dedup_and_leakage']['cross_class_md5_collisions']}`",
        f"- Shared canonical `parent_id` across sources (e.g., DonateACry UUIDs in `02` & `03`): "
        f"`{report['dedup_and_leakage']['cross_source_shared_parent_ids']}`",
        "",
        "## Per-Source Inventory",
        "",
        "| Source | Class | Files | Unique `parent_id` | Pre-Aug | CryCeleb Pos | Formats | Duration (s) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for src, info in source_summary.items():
        dur_str = (
            f"{info['duration_min_s']:.2f}–{info['duration_max_s']:.2f}"
            if info["duration_min_s"] is not None
            else "n/a"
        )
        md_lines.append(
            f"| `{src}` | `{info['label']}` | {info['count']} | {info['unique_parent_ids']} | "
            f"{info['preaug_count']} | {info['positive_cryceleb_count']} | "
            f"`{info['formats']}` | {dur_str} |"
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CryCare raw and external datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--skip-md5", action="store_true", help="Skip MD5 hashing for fast dry scan")
    parser.add_argument("--workers", type=int, default=8, help="Thread count for MD5 hashing")
    args = parser.parse_args()

    report = run_audit(config_path=args.config, skip_md5=args.skip_md5, workers=args.workers)
    print(json.dumps(report["totals"], indent=2))
    print(json.dumps(report["dedup_and_leakage"], indent=2))


if __name__ == "__main__":
    main()
