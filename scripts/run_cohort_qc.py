"""Run GrandQC over an IDC slide microscopy cohort.

Canonical committed-run example:

    python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --require-hematoxylin --diagnostic-only --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --force

Notes
-----
The validated path in this repository is direct DICOM via the GrandQC-compatible
DicomSlide shim in ``modules.grandqc_qc``. This script builds around that path
without modifying the inference code. Each worker loads the GrandQC models once
and calls ``score_slide`` for each assigned slide, saving the same mask and tile
parquet layout as ``run_grandqc``.

For GPU runs, keep ``--workers 1`` unless you know the GPU has enough memory for
multiple model copies. Process-level parallelism is usually most useful on CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import stat
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.dicom_to_tiff import convert_dicom_to_tiff, download_idc_series
from modules import grandqc_qc


LOGGER = logging.getLogger("run_cohort_qc")
DEFAULT_COLLECTIONS = ("tcga_kirc", "tcga_luad", "tcga_prad")
DEFAULT_MAX_SLIDES_PER_COLLECTION = 3
CANONICAL_COMMAND = "python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --require-hematoxylin --diagnostic-only --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --force"
ARTIFACT_OVERALL_FLAG_THRESHOLD = 0.90
GRANDQC_ARTIFACT_RECORD_ID = "14041538"
GRANDQC_TISSUE_RECORD_ID = "14507273"

ARTIFACT_FRACTION_COLUMNS = [
    "fold_fraction",
    "darkspot_foreign_object_fraction",
    "pen_marking_fraction",
    "edge_air_bubble_fraction",
    "out_of_focus_fraction",
]

CLASS_LABELS = {
    "fold_fraction": "Fold",
    "darkspot_foreign_object_fraction": "Darkspot/foreign",
    "pen_marking_fraction": "Pen marking",
    "edge_air_bubble_fraction": "Edge/air bubble",
    "out_of_focus_fraction": "Out of focus",
}

MODEL_CACHE: dict[tuple[float, str], tuple[Any, Any, Any]] = {}


@dataclass(frozen=True)
class SlideTask:
    row: dict[str, Any]
    out_dir: str
    slides_dir: str
    tiff_dir: str
    artifact_mpp: float
    usability_threshold: float
    device: str | None
    tiff_fallback: bool
    keep_slides: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--collection",
        "--collections",
        nargs="+",
        default=list(DEFAULT_COLLECTIONS),
        dest="collections",
        help="IDC collection IDs. Canonical committed run: tcga_kirc tcga_luad tcga_prad.",
    )
    parser.add_argument("--modality", default="SM", help="DICOM modality filter. Default: SM.")
    parser.add_argument("--stain", default="hematoxylin", help="Stain CodeMeaning substring filter.")
    parser.add_argument(
        "--require-hematoxylin",
        dest="require_hematoxylin",
        action="store_true",
        default=True,
        help="Require hematoxylin in staining_usingSubstance_CodeMeaning. Default.",
    )
    parser.add_argument(
        "--no-require-hematoxylin",
        dest="require_hematoxylin",
        action="store_false",
        help="Disable hematoxylin stain filtering.",
    )
    parser.add_argument(
        "--diagnostic-only",
        action="store_true",
        help="Keep only diagnostic DX slide series and drop frozen-section TS/BS series. Default: off.",
    )
    parser.add_argument(
        "--max-slides",
        "--max-slides-per-collection",
        type=int,
        default=DEFAULT_MAX_SLIDES_PER_COLLECTION,
        dest="max_slides_per_collection",
        help="Maximum slides per collection. Default: 3.",
    )
    parser.add_argument(
        "--out-dir",
        "--output-dir",
        default=str(REPO_ROOT / "notebooks" / "idc_grandqc_demo_data" / "cohort_run"),
        dest="out_dir",
        help="Output directory for manifest, masks, parquet files, report, and figures.",
    )
    parser.add_argument("--artifact-mpp", type=float, default=1.5, help="GrandQC artifact model MPP. Default: 1.5.")
    parser.add_argument(
        "--usability-threshold",
        type=float,
        default=grandqc_qc.DEFAULT_USABILITY_ARTIFACT_THRESHOLD,
        help="Maximum artifact fraction of tissue for usable=True. Default: 0.20.",
    )
    parser.add_argument(
        "--single-class-flag-threshold",
        type=float,
        default=0.60,
        help="Flag slides for manual review when any single artifact class exceeds this fraction of tissue. Default: 0.60.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Process workers. Default: 1.")
    parser.add_argument("--tiff-fallback", action="store_true", help="Retry a failed DICOM slide via DICOM-to-TIFF.")
    parser.add_argument(
        "--keep-slides",
        action="store_true",
        help="Keep downloaded DICOM/TIFF inputs after QC. By default inputs are deleted after each slide.",
    )
    parser.add_argument("--force", action="store_true", help="Re-run slides even if outputs already exist.")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip slides with existing non-empty mask and tile parquet. Default.",
    )
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Do not skip existing outputs.")
    parser.add_argument("--download-weights", action="store_true", help="Download official GrandQC weights if missing.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Inference device. Default: auto.")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s - %(levelname)s - %(message)s")

    started = datetime.now(timezone.utc)
    start_time = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.force:
        for child in ("mask_qc", "tiles", "summaries", "figures", "slides", "tiff"):
            target = out_dir / child
            if target.exists():
                remove_tree(target)
    for child in ("mask_qc", "tiles", "slides", "tiff", "figures", "summaries"):
        (out_dir / child).mkdir(parents=True, exist_ok=True)

    if args.download_weights:
        grandqc_qc.download_weights(artifact_mpp=args.artifact_mpp)
    grandqc_qc.check_weights(artifact_mpp=args.artifact_mpp)

    client, idc_version, idc_index_version = make_idc_client()
    manifest, selection_stats = select_cohort(
        client,
        collections=args.collections,
        modality=args.modality,
        stain=args.stain,
        require_hematoxylin=args.require_hematoxylin,
        diagnostic_only=args.diagnostic_only,
        max_slides_per_collection=args.max_slides_per_collection,
    )
    manifest = add_slim_urls(client, manifest)
    manifest_path = out_dir / "cohort_manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)
    LOGGER.info("Wrote cohort manifest: %s", relpath_for_log(manifest_path))

    tasks, skipped = build_tasks(manifest, args, out_dir)
    LOGGER.info("Slides selected=%s skipped=%s queued=%s", len(manifest), len(skipped), len(tasks))

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if tasks:
        if args.workers <= 1:
            for task in tasks:
                collect_worker_result(process_slide(task), results, failures)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(process_slide, task) for task in tasks]
                for future in as_completed(futures):
                    collect_worker_result(future.result(), results, failures)

    summary_df = aggregate_summary(out_dir, manifest, results, skipped)
    summary_df = add_review_flags(summary_df, threshold=args.single_class_flag_threshold)
    tiles_df = aggregate_tiles(out_dir, summary_df)
    failures_df = pd.DataFrame(failures)

    summary_path = out_dir / "cohort_qc_summary.parquet"
    tiles_path = out_dir / "cohort_qc_tiles.parquet"
    failures_path = out_dir / "failures.parquet"
    summary_df.to_parquet(summary_path, index=False)
    tiles_df.to_parquet(tiles_path, index=False)
    failures_df.to_parquet(failures_path, index=False)

    finished = datetime.now(timezone.utc)
    metadata = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "run_started_utc": started.isoformat(),
        "run_finished_utc": finished.isoformat(),
        "requested_collections": list(args.collections),
        "collections": sorted(summary_df["collection_id"].dropna().astype(str).unique().tolist()) if not summary_df.empty else [],
        "manifest_collections": sorted(manifest["collection_id"].dropna().astype(str).unique().tolist()) if not manifest.empty else [],
        "collections_with_no_slides": selection_stats["collections_with_no_slides"],
        "selection_counts": selection_stats["selection_counts"],
        "modality": args.modality,
        "stain": args.stain,
        "require_hematoxylin": args.require_hematoxylin,
        "diagnostic_only": args.diagnostic_only,
        "max_slides_per_collection": args.max_slides_per_collection,
        "artifact_mpp": args.artifact_mpp,
        "usability_threshold": args.usability_threshold,
        "single_class_flag_threshold": args.single_class_flag_threshold,
        "overall_artifact_flag_threshold": ARTIFACT_OVERALL_FLAG_THRESHOLD,
        "idc_version": idc_version,
        "idc_index_version": idc_index_version,
        "grandqc_artifact_weights_record_id": GRANDQC_ARTIFACT_RECORD_ID,
        "grandqc_tissue_weights_record_id": GRANDQC_TISSUE_RECORD_ID,
        "n_total": int(len(manifest)),
        "n_processed": int(len(summary_df)),
        "n_processed_this_run": int(len(results)),
        "n_failed": int(len(failures_df)),
        "n_skipped": int(len(skipped)),
        "n_tiff_fallback": int(summary_df.get("reader_path_used", pd.Series(dtype=str)).eq("tiff_fallback").sum()),
        "n_flagged_for_review": int(summary_df.get("qc_flag_review", pd.Series(dtype=bool)).sum()) if not summary_df.empty else 0,
        "manifest_slide_ids": sorted(manifest["slide_id"].astype(str).tolist()) if not manifest.empty else [],
        "summary_slide_ids": sorted(summary_df["slide_id"].astype(str).tolist()) if not summary_df.empty else [],
        "resume": bool(args.resume and not args.force),
        "tiff_fallback": bool(args.tiff_fallback),
        "keep_slides": bool(args.keep_slides),
        "workers": int(args.workers),
        "total_runtime_seconds": round(time.perf_counter() - start_time, 3),
        "command_to_resume": build_resume_command(args),
        "canonical_command": CANONICAL_COMMAND,
        "command_to_reproduce": build_resume_command(args, force=True),
    }
    metadata_path = out_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_report(out_dir, summary_df, failures_df, metadata)
    assert_outputs_consistent(out_dir, metadata)
    print_results_summary(summary_df, failures_df)
    LOGGER.info("Done. Summary=%s Tiles=%s Metadata=%s", relpath_for_log(summary_path), relpath_for_log(tiles_path), relpath_for_log(metadata_path))
    return 0 if failures_df.empty else 2


def remove_tree(path: Path) -> None:
    def onerror(function, item, exc_info):
        try:
            os.chmod(item, stat.S_IWRITE)
            function(item)
        except Exception:
            raise

    shutil.rmtree(path, onerror=onerror)


def make_idc_client():
    try:
        import idc_index
        from idc_index import IDCClient
    except ImportError as exc:
        raise ImportError("Install IDC access support with: pip install --upgrade idc-index") from exc

    client = IDCClient()
    idc_version = client.get_idc_version()
    client.fetch_index("sm_index")
    LOGGER.info("IDC data version: %s; idc-index: %s", idc_version, getattr(idc_index, "__version__", "unknown"))
    return client, idc_version, getattr(idc_index, "__version__", "unknown")


def select_cohort(
    client,
    *,
    collections: list[str],
    modality: str,
    stain: str,
    require_hematoxylin: bool,
    diagnostic_only: bool,
    max_slides_per_collection: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    collection_sql = ", ".join(sql_quote(value) for value in collections)
    query = f"""
        SELECT
            i.collection_id,
            i.StudyInstanceUID,
            i.SeriesInstanceUID,
            i.PatientID,
            s.ContainerIdentifier,
            s.primaryAnatomicStructureModifier_CodeMeaning AS tissue_type,
            s.max_TotalPixelMatrixColumns AS width_px,
            s.max_TotalPixelMatrixRows AS height_px,
            s.min_PixelSpacing_2sf AS pixel_spacing_mm,
            s.ObjectiveLensPower AS objective_power,
            array_to_string(s.staining_usingSubstance_CodeMeaning, ', ') AS stain_text,
            ROUND(i.series_size_MB, 1) AS size_MB,
            i.license_short_name
        FROM index i
        JOIN sm_index s ON i.SeriesInstanceUID = s.SeriesInstanceUID
        WHERE i.collection_id IN ({collection_sql})
          AND i.Modality = {sql_quote(modality)}
        ORDER BY i.collection_id, i.series_size_MB ASC
    """
    candidates = client.sql_query(query).drop_duplicates(subset=["SeriesInstanceUID"]).reset_index(drop=True)
    if candidates.empty:
        raise ValueError("IDC cohort query returned no slides for the requested collections and modality.")

    candidates["slide_id"] = candidates["ContainerIdentifier"].fillna(candidates["SeriesInstanceUID"]).astype(str)
    filtered = candidates.copy()
    base_counts = count_by_requested_collection(candidates, collections)

    if require_hematoxylin:
        stain_mask = filtered["stain_text"].fillna("").str.contains(stain, case=False, regex=False)
        filtered = filtered[stain_mask].copy()
    stain_counts = count_by_requested_collection(filtered, collections)

    if diagnostic_only:
        diagnostic_mask = filtered["slide_id"].str.contains("-DX", case=False, regex=False)
        filtered = filtered[diagnostic_mask].copy()
    diagnostic_counts = count_by_requested_collection(filtered, collections)

    selected_frames = []
    stats_rows = []
    no_slides = []
    for collection in collections:
        collection_df = filtered[filtered["collection_id"] == collection].copy()
        selected_count = min(len(collection_df), max_slides_per_collection)
        row = {
            "collection_id": collection,
            "candidate_count": int(base_counts.get(collection, 0)),
            "after_stain_filter_count": int(stain_counts.get(collection, 0)),
            "after_diagnostic_filter_count": int(diagnostic_counts.get(collection, 0)),
            "selected_count": int(selected_count),
        }
        stats_rows.append(row)
        if collection_df.empty:
            no_slides.append(collection)
            LOGGER.warning(
                "Requested collection %s contributed zero slides after filters: candidates=%s after_stain=%s after_diagnostic=%s",
                collection,
                row["candidate_count"],
                row["after_stain_filter_count"],
                row["after_diagnostic_filter_count"],
            )
        else:
            selected_frames.append(collection_df.head(max_slides_per_collection))
            LOGGER.info(
                "Collection %s: candidates=%s after_stain=%s after_diagnostic=%s selected=%s",
                collection,
                row["candidate_count"],
                row["after_stain_filter_count"],
                row["after_diagnostic_filter_count"],
                row["selected_count"],
            )

    if not selected_frames:
        raise ValueError("All requested collections returned zero slides after filtering; no substitute collections were used.")

    selected = pd.concat(selected_frames, ignore_index=True)
    selected = selected.sort_values(["collection_id", "size_MB", "slide_id"], kind="stable").reset_index(drop=True)
    selected["selection_rank_in_collection"] = selected.groupby("collection_id").cumcount() + 1
    selected = selected.drop(columns=["stain_text"])
    return selected, {
        "requested_collections": list(collections),
        "collections_with_no_slides": no_slides,
        "selection_counts": stats_rows,
    }


def count_by_requested_collection(df: pd.DataFrame, collections: list[str]) -> dict[str, int]:
    counts = df.groupby("collection_id").size().to_dict() if not df.empty else {}
    return {collection: int(counts.get(collection, 0)) for collection in collections}

def add_slim_urls(client, manifest: pd.DataFrame) -> pd.DataFrame:
    urls = []
    for series_uid in manifest["SeriesInstanceUID"]:
        try:
            urls.append(client.get_viewer_URL(seriesInstanceUID=series_uid))
        except Exception as exc:
            LOGGER.warning("Could not build SLIM URL for %s: %s", series_uid, exc)
            urls.append("")
    out = manifest.copy()
    out["slim_url"] = urls
    return out


def build_tasks(manifest: pd.DataFrame, args: argparse.Namespace, out_dir: Path) -> tuple[list[SlideTask], list[str]]:
    tasks: list[SlideTask] = []
    skipped: list[str] = []
    for row in manifest.to_dict(orient="records"):
        slide_id = str(row["slide_id"])
        done = slide_done(out_dir, slide_id)
        if done and args.resume and not args.force:
            skipped.append(slide_id)
            continue
        tasks.append(
            SlideTask(
                row=row,
                out_dir=str(out_dir),
                slides_dir=str(out_dir / "slides"),
                tiff_dir=str(out_dir / "tiff"),
                artifact_mpp=float(args.artifact_mpp),
                usability_threshold=float(args.usability_threshold),
                device=None if args.device == "auto" else args.device,
                tiff_fallback=bool(args.tiff_fallback),
                keep_slides=bool(args.keep_slides),
            )
        )
    return tasks, skipped


def slide_done(out_dir: Path, slide_id: str) -> bool:
    mask_path = out_dir / "mask_qc" / f"{slide_id}_mask.png"
    tile_path = out_dir / "tiles" / f"{slide_id}_tiles.parquet"
    return mask_path.exists() and mask_path.stat().st_size > 0 and tile_path.exists() and tile_path.stat().st_size > 0


def process_slide(task: SlideTask) -> dict[str, Any]:
    started = time.perf_counter()
    row = task.row
    slide_id = str(row["slide_id"])
    series_uid = str(row["SeriesInstanceUID"])
    series_dir: Path | None = None
    tiff_path: Path | None = None
    try:
        manifest = download_idc_series(series_uid, download_dir=task.slides_dir)
        series_dir = Path(manifest.iloc[0]["series_dir"])
        try:
            payload = score_and_save(
                source=series_dir,
                input_type="dicom",
                slide_id=slide_id,
                task=task,
                reader_path_used="dicom",
                runtime_start=started,
            )
        except Exception:
            if not task.tiff_fallback:
                raise
            LOGGER.exception("DICOM scoring failed for %s; retrying TIFF fallback.", slide_id)
            tiff_path = Path(task.tiff_dir) / f"{slide_id}.tif"
            convert_dicom_to_tiff(series_dir, tiff_path)
            payload = score_and_save(
                source=tiff_path,
                input_type="tiff",
                slide_id=slide_id,
                task=task,
                reader_path_used="tiff_fallback",
                runtime_start=started,
            )
        return {"ok": True, **payload}
    except Exception as exc:
        return {
            "ok": False,
            "slide_id": slide_id,
            "SeriesInstanceUID": series_uid,
            "collection_id": row.get("collection_id"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "runtime_seconds": round(time.perf_counter() - started, 3),
        }
    finally:
        if not task.keep_slides:
            cleanup_slide_inputs(slide_id=slide_id, series_dir=series_dir, tiff_path=tiff_path)


def score_and_save(
    *,
    source: Path,
    input_type: str,
    slide_id: str,
    task: SlideTask,
    reader_path_used: str,
    runtime_start: float,
) -> dict[str, Any]:
    device = task.device or grandqc_qc._default_device()
    tissue_model, artifact_model, preprocessing_fn = get_model_bundle(task.artifact_mpp, device)
    slide = grandqc_qc.open_slide(source, input_type=input_type, slide_id=slide_id)
    try:
        result = grandqc_qc.score_slide(
            slide,
            tissue_model=tissue_model,
            artifact_model=artifact_model,
            preprocessing_fn=preprocessing_fn,
            artifact_mpp=task.artifact_mpp,
            device=device,
            usability_artifact_threshold=task.usability_threshold,
        )
    finally:
        close = getattr(slide, "close", None)
        if close is not None:
            close()

    out_dir = Path(task.out_dir)
    mask_path = out_dir / "mask_qc" / f"{result.slide_id}_mask.png"
    tile_path = out_dir / "tiles" / f"{result.slide_id}_tiles.parquet"
    save_mask(result.mask, mask_path)
    result.tile_scores.to_parquet(tile_path, index=False)
    summary = result.summary.copy()
    for key, value in task.row.items():
        if key not in summary.columns:
            summary[key] = value
    summary["mask_path"] = output_relpath(mask_path, out_dir)
    summary["tile_parquet_path"] = output_relpath(tile_path, out_dir)
    summary["input_source_kind"] = input_type
    summary["reader_path_used"] = reader_path_used
    summary["runtime_seconds"] = round(time.perf_counter() - runtime_start, 3)
    summary["input_files_retained"] = bool(task.keep_slides)
    summary_path = out_dir / "summaries"
    summary_path.mkdir(exist_ok=True)
    per_slide_summary = summary_path / f"{result.slide_id}_summary.parquet"
    summary["per_slide_summary_path"] = output_relpath(per_slide_summary, out_dir)
    summary.to_parquet(per_slide_summary, index=False)
    return {
        "slide_id": result.slide_id,
        "summary_path": output_relpath(per_slide_summary, out_dir),
        "tile_path": output_relpath(tile_path, out_dir),
        "mask_path": output_relpath(mask_path, out_dir),
        "reader_path_used": reader_path_used,
        "runtime_seconds": float(summary["runtime_seconds"].iloc[0]),
    }


def cleanup_slide_inputs(*, slide_id: str, series_dir: Path | None, tiff_path: Path | None) -> None:
    if series_dir is not None and series_dir.exists():
        try:
            remove_tree(series_dir)
            LOGGER.info("Deleted temporary DICOM input for %s", slide_id)
        except Exception:
            LOGGER.exception("Could not delete temporary DICOM input for %s: %s", slide_id, series_dir)
    if tiff_path is not None and tiff_path.exists():
        try:
            tiff_path.unlink()
            LOGGER.info("Deleted temporary TIFF fallback input for %s: %s", slide_id, tiff_path)
        except Exception:
            LOGGER.exception("Could not delete temporary TIFF fallback input for %s: %s", slide_id, tiff_path)


def get_model_bundle(artifact_mpp: float, device: str):
    key = (artifact_mpp, device)
    if key not in MODEL_CACHE:
        grandqc_qc.check_weights(artifact_mpp=artifact_mpp)
        MODEL_CACHE[key] = grandqc_qc._load_models(artifact_mpp, device)
    return MODEL_CACHE[key]


def save_mask(mask: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(path)


def collect_worker_result(payload: dict[str, Any], results: list[dict[str, Any]], failures: list[dict[str, Any]]) -> None:
    if payload.get("ok"):
        results.append(payload)
        LOGGER.info("Processed %s via %s in %.1fs", payload["slide_id"], payload["reader_path_used"], payload["runtime_seconds"])
    else:
        failures.append(payload)
        LOGGER.error("Failed %s: %s: %s", payload.get("slide_id"), payload.get("error_type"), payload.get("error"))


def aggregate_summary(out_dir: Path, manifest: pd.DataFrame, results: list[dict[str, Any]], skipped: list[str]) -> pd.DataFrame:
    summary_files = sorted((out_dir / "summaries").glob("*_summary.parquet"))
    frames = [pd.read_parquet(path) for path in summary_files if path.stat().st_size > 0]
    if frames:
        summary = pd.concat(frames, ignore_index=True)
    else:
        summary = pd.DataFrame()

    if summary.empty:
        return summary

    manifest_cols = [
        "slide_id",
        "collection_id",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "PatientID",
        "ContainerIdentifier",
        "tissue_type",
        "pixel_spacing_mm",
        "objective_power",
        "size_MB",
        "license_short_name",
        "slim_url",
        "selection_rank_in_collection",
    ]
    manifest_small = manifest[[col for col in manifest_cols if col in manifest.columns]].drop_duplicates("slide_id")
    for col in manifest_small.columns:
        if col != "slide_id" and col in summary.columns:
            summary = summary.drop(columns=[col])
    summary = summary.merge(manifest_small, on="slide_id", how="left")
    summary["was_skipped_existing"] = summary["slide_id"].isin(skipped)
    sort_cols = [col for col in ["collection_id", "selection_rank_in_collection", "slide_id"] if col in summary.columns]
    return summary.sort_values(sort_cols, kind="stable").reset_index(drop=True) if sort_cols else summary


def add_review_flags(summary: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    if summary.empty:
        summary["qc_flag_review"] = pd.Series(dtype=bool)
        summary["qc_flag_reason"] = pd.Series(dtype=str)
        return summary
    out = summary.copy()
    reasons = []
    for _, row in out.iterrows():
        row_reasons = []
        artifact_total = float(row.get("artifact_percentage_of_tissue", 0.0) or 0.0)
        if artifact_total > ARTIFACT_OVERALL_FLAG_THRESHOLD:
            row_reasons.append(f"total artifact fraction {artifact_total:.3f} > {ARTIFACT_OVERALL_FLAG_THRESHOLD:.2f}")
        class_values = {col: float(row.get(col, 0.0) or 0.0) for col in ARTIFACT_FRACTION_COLUMNS}
        dominant_col, dominant_value = max(class_values.items(), key=lambda item: item[1])
        if dominant_value > threshold:
            row_reasons.append(f"{CLASS_LABELS[dominant_col]} fraction {dominant_value:.3f} > {threshold:.2f}")
        reasons.append("; ".join(row_reasons))
    out["qc_flag_reason"] = reasons
    out["qc_flag_review"] = out["qc_flag_reason"].astype(bool)
    return out


def aggregate_tiles(out_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    frames = []
    for _, row in summary.iterrows():
        tile_path = resolve_output_path(out_dir, row.get("tile_parquet_path") or f"tiles/{row['slide_id']}_tiles.parquet")
        if not tile_path.exists() or tile_path.stat().st_size == 0:
            continue
        tiles = pd.read_parquet(tile_path)
        for col in ("collection_id", "PatientID", "SeriesInstanceUID", "ContainerIdentifier"):
            if col in row:
                tiles[col] = row[col]
        frames.append(tiles)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_report(out_dir: Path, summary: pd.DataFrame, failures: pd.DataFrame, metadata: dict[str, Any]) -> None:
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    figure_paths = make_figures(summary, figures_dir)
    report_path = out_dir / "cohort_qc_report.md"

    lines = [
        "# GrandQC IDC Cohort QC Report",
        "",
        "## Validation Context",
        "",
        "This cohort run uses the direct-DICOM GrandQC path. In prior validation in this repository, "
        "the direct-DICOM path reached mean Dice 0.999 against the Zenodo reference masks "
        "(DOI 10.5281/zenodo.14041578). TIFF fallback is recorded separately when used.",
        "",
        "## Run Summary",
        "",
        f"- Requested collections: {', '.join(metadata['requested_collections'])}",
        f"- Collections represented in summary: {', '.join(metadata['collections']) if metadata['collections'] else 'none'}",
        f"- Collections with no selected slides: {', '.join(metadata['collections_with_no_slides']) if metadata['collections_with_no_slides'] else 'none'}",
        f"- IDC data version: {metadata['idc_version']}",
        f"- Slides in manifest: {metadata['n_total']}",
        f"- Slides summarized: {metadata['n_processed']}",
        f"- Slides processed this invocation: {metadata['n_processed_this_run']}",
        f"- Slides skipped from existing outputs: {metadata['n_skipped']}",
        f"- Failed slides: {metadata['n_failed']}",
        f"- TIFF fallback slides: {metadata['n_tiff_fallback']}",
        f"- Hematoxylin filter active: {metadata['require_hematoxylin']}",
        f"- Diagnostic-only filter active: {metadata['diagnostic_only']}",
        f"- Per-collection cap: {metadata['max_slides_per_collection']}",
        f"- Artifact model MPP: {metadata['artifact_mpp']}",
        f"- Manual-review flags: {metadata['n_flagged_for_review']}",
        f"- Total runtime seconds: {metadata['total_runtime_seconds']}",
        "",
        "## Selection Counts",
        "",
        dataframe_to_markdown(pd.DataFrame(metadata["selection_counts"])),
        "",
    ]
    if not summary.empty:
        per_collection = (
            summary.groupby("collection_id", dropna=False)
            .agg(
                n_slides=("slide_id", "count"),
                median_tissue_percentage=("tissue_percentage", "median"),
                median_artifact_percentage=("artifact_percentage_of_tissue", "median"),
                mean_artifact_percentage=("artifact_percentage_of_tissue", "mean"),
                n_usable=("usable", "sum"),
                n_flagged=("qc_flag_review", "sum"),
            )
            .reset_index()
        )
        lines += ["## Per-Collection Summary", "", dataframe_to_markdown(per_collection), ""]
        prevalence = summary[ARTIFACT_FRACTION_COLUMNS].mean(numeric_only=True).rename(CLASS_LABELS).sort_values(ascending=False)
        prevalence_df = prevalence.reset_index()
        prevalence_df.columns = ["artifact", "mean_fraction_of_tissue"]
        lines += ["## Dominant Artifact Classes", "", dataframe_to_markdown(prevalence_df), ""]
        lines += ["## Slides Flagged For Manual Review", ""]
        lines += [
            "Very high single-class burden, notably darkspot/foreign-object, may reflect a model edge case rather than true slide quality and should be visually confirmed in the SLIM viewer.",
            "",
        ]
        flagged = summary[summary["qc_flag_review"]].copy()
        if flagged.empty:
            lines += ["_No slides crossed the manual-review thresholds._", ""]
        else:
            flagged["dominant_artifact_class"] = flagged.apply(dominant_artifact_label, axis=1)
            flag_cols = ["slide_id", "collection_id", "dominant_artifact_class", "artifact_percentage_of_tissue", "qc_flag_reason", "slim_url"]
            lines += [dataframe_to_markdown(flagged[[c for c in flag_cols if c in flagged.columns]]), ""]
        worst_cols = ["slide_id", "collection_id", "PatientID", "artifact_percentage_of_tissue", "tissue_percentage", "usable", "qc_flag_review", "slim_url"]
        worst = summary.sort_values("artifact_percentage_of_tissue", ascending=False).head(10)
        lines += ["## Highest Artifact Burden Slides", "", dataframe_to_markdown(worst[[c for c in worst_cols if c in worst.columns]]), ""]
        lines += ["## Correlation Note", "", correlation_note(summary), ""]
    else:
        lines += ["No slides were successfully summarized.", ""]

    if not failures.empty:
        fail_cols = ["slide_id", "collection_id", "error_type", "error"]
        lines += ["## Failures", "", dataframe_to_markdown(failures[[c for c in fail_cols if c in failures.columns]]), ""]

    if figure_paths:
        lines += ["## Figures", ""]
        for path in figure_paths:
            lines += [f"![{path.stem}]({output_relpath(path, out_dir)})", ""]

    lines += [
        "## Reproduce This Run",
        "",
        "```bash",
        metadata["command_to_reproduce"],
        "```",
        "",
        "## Resume Command",
        "",
        "```bash",
        metadata["command_to_resume"],
        "```",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

def make_figures(summary: pd.DataFrame, figures_dir: Path) -> list[Path]:
    if summary.empty:
        return []
    paths: list[Path] = []

    path = figures_dir / "artifact_histogram.png"
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(summary["artifact_percentage_of_tissue"].dropna() * 100, bins=20, color="#4C78A8", edgecolor="white")
    ax.set_xlabel("Artifact burden (% of tissue)")
    ax.set_ylabel("Slides")
    ax.set_title("Artifact Burden Distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    path = figures_dir / "artifact_boxplot_by_collection.png"
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [group["artifact_percentage_of_tissue"].dropna() * 100 for _, group in summary.groupby("collection_id")]
    labels = [str(name) for name, _ in summary.groupby("collection_id")]
    if groups:
        ax.boxplot(groups, tick_labels=labels, patch_artist=True)
    ax.set_ylabel("Artifact burden (% of tissue)")
    ax.set_title("Artifact Burden by Collection")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    path = figures_dir / "artifact_prevalence.png"
    prevalence = summary[ARTIFACT_FRACTION_COLUMNS].mean(numeric_only=True).rename(CLASS_LABELS).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(prevalence.index, prevalence.values * 100, color="#F58518")
    ax.set_xlabel("Mean fraction of tissue (%)")
    ax.set_title("Artifact Class Prevalence")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    path = figures_dir / "usable_by_collection.png"
    counts = summary.groupby(["collection_id", "usable"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", stacked=True, ax=ax, color={False: "#E45756", True: "#54A24B"})
    ax.set_xlabel("")
    ax.set_ylabel("Slides")
    ax.set_title("Usable vs Not Usable")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    display_df = df.copy()
    for col in display_df.columns:
        if pd.api.types.is_float_dtype(display_df[col]):
            display_df[col] = display_df[col].map(lambda value: f"{value:.4f}" if pd.notna(value) else "")
    headers = [str(col) for col in display_df.columns]
    rows = [[str(value) for value in row] for row in display_df.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell.replace("\n", " ") for cell in row) + " |")
    return "\n".join(lines)


def correlation_note(summary: pd.DataFrame) -> str:
    notes = []
    target = summary["artifact_percentage_of_tissue"]
    for col in ("size_MB", "objective_power"):
        if col not in summary.columns:
            continue
        values = pd.to_numeric(summary[col], errors="coerce")
        valid = values.notna() & target.notna()
        if valid.sum() < 3:
            continue
        corr = values[valid].rank().corr(target[valid].rank())
        if pd.notna(corr):
            notes.append(f"Spearman artifact burden vs {col}: {corr:.3f}.")
    return " ".join(notes) if notes else "Not enough numeric data to estimate a stable correlation."


def print_results_summary(summary: pd.DataFrame, failures: pd.DataFrame) -> None:
    print("\nGrandQC cohort result summary")
    if summary.empty:
        print("No slides processed successfully.")
        if not failures.empty:
            print(f"Failures: {len(failures)}")
        return
    usable_pct = summary["usable"].mean() * 100
    print(f"Slides summarized: {len(summary)}")
    print(f"Usable: {usable_pct:.1f}%")
    per_collection = (
        summary.groupby("collection_id")
        .agg(
            mean_artifact=("artifact_percentage_of_tissue", "mean"),
            median_artifact=("artifact_percentage_of_tissue", "median"),
            n=("slide_id", "count"),
            flagged=("qc_flag_review", "sum"),
        )
        .reset_index()
    )
    print("\nArtifact burden by collection:")
    print(per_collection.to_string(index=False))
    print(f"Flagged for manual review: {int(summary['qc_flag_review'].sum())}")
    print("\nHighest artifact burden slides:")
    cols = ["slide_id", "collection_id", "artifact_percentage_of_tissue", "qc_flag_review", "usable"]
    print(summary.sort_values("artifact_percentage_of_tissue", ascending=False)[cols].head(5).to_string(index=False))
    if not failures.empty:
        print(f"\nFailures: {len(failures)}")


def build_resume_command(args: argparse.Namespace, *, force: bool = False) -> str:
    collections = " ".join(args.collections)
    command = [
        "python scripts/run_cohort_qc.py",
        f"--collection {collections}",
        f"--max-slides {args.max_slides_per_collection}",
        f"--artifact-mpp {args.artifact_mpp}",
        f"--workers {args.workers}",
        f"--out-dir {path_for_command(Path(args.out_dir))}",
    ]
    command.append("--require-hematoxylin" if args.require_hematoxylin else "--no-require-hematoxylin")
    if args.diagnostic_only:
        command.append("--diagnostic-only")
    if args.tiff_fallback:
        command.append("--tiff-fallback")
    if args.keep_slides:
        command.append("--keep-slides")
    if force:
        command.append("--force")
    return " ".join(command)


def output_relpath(path: Path, out_dir: Path) -> str:
    return path.relative_to(out_dir).as_posix()


def resolve_output_path(out_dir: Path, value: Any) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return out_dir / path


def path_for_command(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def relpath_for_log(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def dominant_artifact_label(row: pd.Series) -> str:
    values = {col: float(row.get(col, 0.0) or 0.0) for col in ARTIFACT_FRACTION_COLUMNS}
    dominant_col, dominant_value = max(values.items(), key=lambda item: item[1])
    return f"{CLASS_LABELS[dominant_col]} ({dominant_value:.3f})"


def assert_outputs_consistent(out_dir: Path, metadata: dict[str, Any]) -> None:
    summary = pd.read_parquet(out_dir / "cohort_qc_summary.parquet")
    metadata_slide_ids = sorted(metadata["summary_slide_ids"])
    parquet_slide_ids = sorted(summary["slide_id"].astype(str).tolist()) if not summary.empty else []
    metadata_collections = sorted(metadata["collections"])
    parquet_collections = sorted(summary["collection_id"].dropna().astype(str).unique().tolist()) if not summary.empty else []
    if metadata_slide_ids != parquet_slide_ids:
        raise AssertionError("run_metadata.json summary_slide_ids do not match cohort_qc_summary.parquet slide_id values")
    if metadata_collections != parquet_collections:
        raise AssertionError("run_metadata.json collections do not match cohort_qc_summary.parquet collection_id values")
    LOGGER.info("Consistency check passed: metadata and summary parquet contain the same collections and slide IDs.")

def sql_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


if __name__ == "__main__":
    raise SystemExit(main())
