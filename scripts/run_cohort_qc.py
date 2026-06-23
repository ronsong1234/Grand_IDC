"""Run GrandQC over an IDC slide microscopy cohort.

Ready-to-run example:

    python scripts/run_cohort_qc.py ^
      --collection tcga_brca tcga_prad tcga_luad ^
      --require-hematoxylin --max-slides 50 ^
      --artifact-mpp 1.5 --workers 1 ^
      --out-dir notebooks/idc_grandqc_demo_data/cohort_run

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
DEFAULT_COLLECTIONS = ("tcga_brca", "tcga_prad", "tcga_luad")
DEFAULT_MAX_SLIDES_PER_COLLECTION = 50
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
        help="IDC collection IDs, e.g. tcga_brca tcga_prad tcga_luad.",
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
        "--max-slides",
        "--max-slides-per-collection",
        type=int,
        default=DEFAULT_MAX_SLIDES_PER_COLLECTION,
        dest="max_slides_per_collection",
        help="Maximum slides per collection. Default: 50.",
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
    for child in ("mask_qc", "tiles", "slides", "tiff", "figures"):
        (out_dir / child).mkdir(parents=True, exist_ok=True)

    if args.download_weights:
        grandqc_qc.download_weights(artifact_mpp=args.artifact_mpp)
    grandqc_qc.check_weights(artifact_mpp=args.artifact_mpp)

    client, idc_version, idc_index_version = make_idc_client()
    manifest = select_cohort(
        client,
        collections=args.collections,
        modality=args.modality,
        stain=args.stain,
        require_hematoxylin=args.require_hematoxylin,
        max_slides_per_collection=args.max_slides_per_collection,
    )
    manifest = add_slim_urls(client, manifest)
    manifest_path = out_dir / "cohort_manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)
    LOGGER.info("Wrote cohort manifest: %s", manifest_path.resolve())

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
        "collections": list(args.collections),
        "modality": args.modality,
        "stain": args.stain,
        "require_hematoxylin": args.require_hematoxylin,
        "max_slides_per_collection": args.max_slides_per_collection,
        "artifact_mpp": args.artifact_mpp,
        "usability_threshold": args.usability_threshold,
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
        "resume": bool(args.resume and not args.force),
        "tiff_fallback": bool(args.tiff_fallback),
        "keep_slides": bool(args.keep_slides),
        "workers": int(args.workers),
        "total_runtime_seconds": round(time.perf_counter() - start_time, 3),
        "command_to_resume": build_resume_command(args),
        "command_to_extend_default_cap": build_resume_command(args, max_slides=DEFAULT_MAX_SLIDES_PER_COLLECTION),
    }
    metadata_path = out_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_report(out_dir, summary_df, failures_df, metadata)
    print_results_summary(summary_df, failures_df)
    LOGGER.info("Done. Summary=%s Tiles=%s Metadata=%s", summary_path.resolve(), tiles_path.resolve(), metadata_path.resolve())
    return 0 if failures_df.empty else 2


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
    max_slides_per_collection: int,
) -> pd.DataFrame:
    collection_sql = ", ".join(sql_quote(value) for value in collections)
    where = [f"i.collection_id IN ({collection_sql})", f"i.Modality = {sql_quote(modality)}"]
    if require_hematoxylin:
        where.append(f"array_to_string(s.staining_usingSubstance_CodeMeaning, ', ') LIKE {sql_quote('%' + stain + '%')}")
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
            ROUND(i.series_size_MB, 1) AS size_MB,
            i.license_short_name
        FROM index i
        JOIN sm_index s ON i.SeriesInstanceUID = s.SeriesInstanceUID
        WHERE {" AND ".join(where)}
        ORDER BY i.collection_id, i.series_size_MB ASC
    """
    candidates = client.sql_query(query)
    if candidates.empty:
        raise ValueError("IDC cohort query returned no slides.")
    selected = (
        candidates.drop_duplicates(subset=["SeriesInstanceUID"])
        .groupby("collection_id", group_keys=False)
        .head(max_slides_per_collection)
        .reset_index(drop=True)
    )
    selected["slide_id"] = selected["ContainerIdentifier"].fillna(selected["SeriesInstanceUID"])
    return selected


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
    summary["mask_path"] = str(mask_path.resolve())
    summary["tile_parquet_path"] = str(tile_path.resolve())
    summary["source_path"] = str(Path(source).resolve())
    summary["reader_path_used"] = reader_path_used
    summary["runtime_seconds"] = round(time.perf_counter() - runtime_start, 3)
    summary["input_files_retained"] = bool(task.keep_slides)
    summary_path = out_dir / "summaries"
    summary_path.mkdir(exist_ok=True)
    per_slide_summary = summary_path / f"{result.slide_id}_summary.parquet"
    summary.to_parquet(per_slide_summary, index=False)
    return {
        "slide_id": result.slide_id,
        "summary_path": str(per_slide_summary),
        "tile_path": str(tile_path),
        "mask_path": str(mask_path),
        "reader_path_used": reader_path_used,
        "runtime_seconds": float(summary["runtime_seconds"].iloc[0]),
    }


def cleanup_slide_inputs(*, slide_id: str, series_dir: Path | None, tiff_path: Path | None) -> None:
    if series_dir is not None and series_dir.exists():
        try:
            shutil.rmtree(series_dir)
            LOGGER.info("Deleted temporary DICOM input for %s: %s", slide_id, series_dir)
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
    ]
    manifest_small = manifest[[col for col in manifest_cols if col in manifest.columns]].drop_duplicates("slide_id")
    for col in manifest_small.columns:
        if col != "slide_id" and col in summary.columns:
            summary = summary.drop(columns=[col])
    summary = summary.merge(manifest_small, on="slide_id", how="left")
    summary["was_skipped_existing"] = summary["slide_id"].isin(skipped)
    return summary


def aggregate_tiles(out_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    frames = []
    for _, row in summary.iterrows():
        tile_path = Path(row.get("tile_parquet_path") or out_dir / "tiles" / f"{row['slide_id']}_tiles.parquet")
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
        f"- Collections: {', '.join(metadata['collections'])}",
        f"- IDC data version: {metadata['idc_version']}",
        f"- Slides in manifest: {metadata['n_total']}",
        f"- Slides summarized: {metadata['n_processed']}",
        f"- Slides processed this invocation: {metadata['n_processed_this_run']}",
        f"- Slides skipped from existing outputs: {metadata['n_skipped']}",
        f"- Failed slides: {metadata['n_failed']}",
        f"- TIFF fallback slides: {metadata['n_tiff_fallback']}",
        f"- Artifact model MPP: {metadata['artifact_mpp']}",
        f"- Total runtime seconds: {metadata['total_runtime_seconds']}",
        "",
    ]
    if not summary.empty:
        if int(metadata.get("max_slides_per_collection", 0)) < DEFAULT_MAX_SLIDES_PER_COLLECTION:
            lines += [
                "## Partial Run Note",
                "",
                "This is a deterministic partial cohort run because the per-collection cap is "
                f"{metadata['max_slides_per_collection']} rather than {DEFAULT_MAX_SLIDES_PER_COLLECTION}. "
                "Existing slide outputs are resumable; use the command below to extend the run:",
                "",
                "```bash",
                metadata["command_to_extend_default_cap"],
                "```",
                "",
            ]
        per_collection = (
            summary.groupby("collection_id", dropna=False)
            .agg(
                n_slides=("slide_id", "count"),
                median_tissue_percentage=("tissue_percentage", "median"),
                median_artifact_percentage=("artifact_percentage_of_tissue", "median"),
                mean_artifact_percentage=("artifact_percentage_of_tissue", "mean"),
                n_usable=("usable", "sum"),
            )
            .reset_index()
        )
        lines += ["## Per-Collection Summary", "", dataframe_to_markdown(per_collection), ""]
        prevalence = summary[ARTIFACT_FRACTION_COLUMNS].mean(numeric_only=True).rename(CLASS_LABELS).sort_values(ascending=False)
        prevalence_df = prevalence.reset_index()
        prevalence_df.columns = ["artifact", "mean_fraction_of_tissue"]
        lines += ["## Dominant Artifact Classes", "", dataframe_to_markdown(prevalence_df), ""]
        worst_cols = ["slide_id", "collection_id", "PatientID", "artifact_percentage_of_tissue", "tissue_percentage", "usable", "slim_url"]
        worst = summary.sort_values("artifact_percentage_of_tissue", ascending=False).head(10)
        lines += ["## Top Worst Slides", "", dataframe_to_markdown(worst[[c for c in worst_cols if c in worst.columns]]), ""]
        lines += ["## Correlation Note", "", correlation_note(summary), ""]
    else:
        lines += ["No slides were successfully summarized.", ""]

    if not failures.empty:
        fail_cols = ["slide_id", "collection_id", "error_type", "error"]
        lines += ["## Failures", "", dataframe_to_markdown(failures[[c for c in fail_cols if c in failures.columns]]), ""]

    if figure_paths:
        lines += ["## Figures", ""]
        for path in figure_paths:
            rel = path.relative_to(out_dir).as_posix()
            lines += [f"![{path.stem}]({rel})", ""]

    lines += ["## Resume Command", "", f"```bash\n{metadata['command_to_resume']}\n```", ""]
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
        )
        .reset_index()
    )
    print("\nArtifact burden by collection:")
    print(per_collection.to_string(index=False))
    print("\nWorst 5 slides:")
    cols = ["slide_id", "collection_id", "artifact_percentage_of_tissue", "usable"]
    print(summary.sort_values("artifact_percentage_of_tissue", ascending=False)[cols].head(5).to_string(index=False))
    if not failures.empty:
        print(f"\nFailures: {len(failures)}")


def build_resume_command(args: argparse.Namespace, max_slides: int | None = None) -> str:
    collections = " ".join(args.collections)
    slide_cap = args.max_slides_per_collection if max_slides is None else max_slides
    command = [
        "python scripts/run_cohort_qc.py",
        f"--collection {collections}",
        f"--max-slides {slide_cap}",
        f"--artifact-mpp {args.artifact_mpp}",
        f"--workers {args.workers}",
        f"--out-dir {args.out_dir}",
    ]
    if args.require_hematoxylin:
        command.append("--require-hematoxylin")
    else:
        command.append("--no-require-hematoxylin")
    if args.tiff_fallback:
        command.append("--tiff-fallback")
    if args.keep_slides:
        command.append("--keep-slides")
    return " ".join(command)


def sql_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


if __name__ == "__main__":
    raise SystemExit(main())
