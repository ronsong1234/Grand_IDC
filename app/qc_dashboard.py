"""Interactive GrandQC cohort dashboard.

Ready-to-run command:

    streamlit run app/qc_dashboard.py

Set ``GRANDQC_COHORT_DIR`` or use the sidebar path input to point the dashboard at
a directory containing ``cohort_qc_summary.parquet`` and ``cohort_qc_tiles.parquet``.
The dashboard is offline-only: it does not run GrandQC and does not query IDC.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COHORT_DIR = REPO_ROOT / "notebooks" / "idc_grandqc_demo_data" / "cohort_run"
ARTIFACT_COLUMNS = {
    "fold_fraction": "Fold",
    "darkspot_foreign_object_fraction": "Darkspot / foreign object",
    "pen_marking_fraction": "Pen marking",
    "edge_air_bubble_fraction": "Edge / air bubble",
    "out_of_focus_fraction": "Out of focus",
}
CLASS_COLORS = {
    1: (128, 128, 128),
    2: (255, 99, 71),
    3: (0, 255, 0),
    4: (255, 0, 0),
    5: (255, 0, 255),
    6: (75, 0, 130),
    7: (255, 255, 255),
}


st.set_page_config(page_title="GrandQC IDC Cohort Dashboard", layout="wide")


def main() -> None:
    st.title("GrandQC IDC Cohort Dashboard")
    cohort_dir = sidebar_cohort_dir()
    summary, tiles = load_data(cohort_dir)
    if summary is None or tiles is None:
        return

    filtered = apply_sidebar_filters(summary)
    render_summary_panel(filtered)
    render_slide_table(filtered)
    render_drilldown(filtered, tiles, cohort_dir)


def sidebar_cohort_dir() -> Path:
    default = os.environ.get("GRANDQC_COHORT_DIR", str(DEFAULT_COHORT_DIR))
    value = st.sidebar.text_input("Cohort output directory", value=default)
    return Path(value).expanduser()


@st.cache_data(show_spinner=False)
def read_parquets(cohort_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(cohort_dir)
    return pd.read_parquet(root / "cohort_qc_summary.parquet"), pd.read_parquet(root / "cohort_qc_tiles.parquet")


def load_data(cohort_dir: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    summary_path = cohort_dir / "cohort_qc_summary.parquet"
    tiles_path = cohort_dir / "cohort_qc_tiles.parquet"
    if not summary_path.exists() or not tiles_path.exists():
        st.info(
            "Cohort outputs are missing. Run `python scripts/run_cohort_qc.py ...` first, "
            "then point this dashboard at that output directory."
        )
        st.code(f"Expected:\n{summary_path}\n{tiles_path}", language="text")
        return None, None
    try:
        summary, tiles = read_parquets(str(cohort_dir))
    except Exception as exc:
        st.error(f"Could not load cohort parquet files: {exc}")
        return None, None
    if summary.empty:
        st.warning("The cohort summary is empty.")
    return normalize_summary(summary), tiles


def normalize_summary(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    for col in ["collection_id", "license_short_name", "PatientID", "slide_id", "qc_flag_reason"]:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
    for col in ["tissue_percentage", "artifact_percentage_of_tissue", *ARTIFACT_COLUMNS]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    if "usable" in out.columns:
        out["usable"] = out["usable"].astype(bool)
    if "qc_flag_review" in out.columns:
        out["qc_flag_review"] = out["qc_flag_review"].astype(bool)
    else:
        out["qc_flag_review"] = False
        out["qc_flag_reason"] = ""
    return out


def apply_sidebar_filters(summary: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    mask = pd.Series(True, index=summary.index)

    if "collection_id" in summary.columns:
        collections = sorted([value for value in summary["collection_id"].unique() if value])
        selected = st.sidebar.multiselect("Collection", collections, default=collections)
        if selected:
            mask &= summary["collection_id"].isin(selected)

    if "license_short_name" in summary.columns:
        licenses = sorted([value for value in summary["license_short_name"].unique() if value])
        selected = st.sidebar.multiselect("License", licenses, default=licenses)
        if selected:
            mask &= summary["license_short_name"].isin(selected)

    outcome = st.sidebar.radio("QC outcome", ["All", "Usable", "Not usable"], horizontal=True)
    if outcome == "Usable":
        mask &= summary["usable"]
    elif outcome == "Not usable":
        mask &= ~summary["usable"]

    review_filter = st.sidebar.radio("Manual review flag", ["All", "Flagged", "Not flagged"], horizontal=True)
    if review_filter == "Flagged":
        mask &= summary["qc_flag_review"]
    elif review_filter == "Not flagged":
        mask &= ~summary["qc_flag_review"]

    artifact_range = percent_range_slider(summary, "artifact_percentage_of_tissue", "Total artifact %")
    tissue_range = percent_range_slider(summary, "tissue_percentage", "Tissue %")
    mask &= between_percent(summary["artifact_percentage_of_tissue"], artifact_range)
    mask &= between_percent(summary["tissue_percentage"], tissue_range)

    st.sidebar.header("Artifact Requirements")
    for col, label in ARTIFACT_COLUMNS.items():
        if col not in summary.columns:
            continue
        require = st.sidebar.checkbox(f"Require {label}", value=False)
        min_value = st.sidebar.slider(f"Minimum {label} %", 0.0, 100.0, 0.0, 0.5)
        if require or min_value > 0:
            mask &= summary[col] * 100 >= min_value

    return summary[mask].copy()


def percent_range_slider(summary: pd.DataFrame, column: str, label: str) -> tuple[float, float]:
    values = summary[column] * 100 if column in summary.columns else pd.Series([0.0])
    max_value = float(max(1.0, np.ceil(values.max())))
    return st.sidebar.slider(label, 0.0, max_value, (0.0, max_value), 0.5)


def between_percent(values: pd.Series, selected: tuple[float, float]) -> pd.Series:
    pct = values * 100
    return (pct >= selected[0]) & (pct <= selected[1])


def render_summary_panel(filtered: pd.DataFrame) -> None:
    st.subheader("Current Subset")
    col1, col2, col3, col4 = st.columns(4)
    count = len(filtered)
    col1.metric("Slides", f"{count:,}")
    col2.metric("Usable", f"{filtered['usable'].mean() * 100:.1f}%" if count else "n/a")
    col3.metric(
        "Mean artifact burden",
        f"{filtered['artifact_percentage_of_tissue'].mean() * 100:.2f}%" if count else "n/a",
    )
    col4.metric("Flagged", f"{int(filtered['qc_flag_review'].sum()):,}" if count else "n/a")

    if filtered.empty:
        st.info("No slides match the current filters.")
        return

    prevalence = (
        filtered[list(ARTIFACT_COLUMNS)]
        .mean()
        .rename(index=ARTIFACT_COLUMNS)
        .reset_index(name="fraction")
        .rename(columns={"index": "artifact"})
    )
    prevalence["percent"] = prevalence["fraction"] * 100
    fig = px.bar(prevalence, x="artifact", y="percent", labels={"percent": "% of tissue", "artifact": ""})
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_slide_table(filtered: pd.DataFrame) -> None:
    st.subheader("Filtered Slides")
    table_cols = [
        "slide_id",
        "collection_id",
        "PatientID",
        "tissue_percentage",
        "artifact_percentage_of_tissue",
        *ARTIFACT_COLUMNS,
        "usable",
        "qc_flag_review",
        "qc_flag_reason",
        "license_short_name",
        "slim_url",
    ]
    table = filtered[[col for col in table_cols if col in filtered.columns]].copy()
    percent_cols = ["tissue_percentage", "artifact_percentage_of_tissue", *ARTIFACT_COLUMNS]
    for col in percent_cols:
        if col in table.columns:
            table[col] = (table[col] * 100).round(3)
    if "qc_flag_review" in table.columns:
        table["Review"] = table["qc_flag_review"].apply(lambda value: "FLAG" if value else "")
        table = table.drop(columns=["qc_flag_review"])
    if "slim_url" in table.columns:
        table["IDC SLIM"] = table["slim_url"].apply(lambda url: f'<a href="{url}" target="_blank">Open</a>' if url else "")
        table = table.drop(columns=["slim_url"])
        st.write(table.to_html(escape=False, index=False), unsafe_allow_html=True)
    else:
        st.dataframe(table, use_container_width=True, hide_index=True)

    st.download_button(
        "Download filtered slides as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="grandqc_filtered_slides.csv",
        mime="text/csv",
    )


def render_drilldown(filtered: pd.DataFrame, tiles: pd.DataFrame, cohort_dir: Path) -> None:
    st.subheader("Per-Slide Drill-Down")
    if filtered.empty:
        return
    slide_id = st.selectbox("Slide", filtered["slide_id"].tolist())
    row = filtered[filtered["slide_id"] == slide_id].iloc[0]

    if bool(row.get("qc_flag_review", False)):
        st.warning(f"Manual review flag: {row.get('qc_flag_reason', '')}")

    left, right = st.columns([1, 1])
    with left:
        st.caption("GrandQC artifact map")
        mask_path = resolve_mask_path(row, cohort_dir)
        if mask_path and mask_path.exists():
            mask_rgb = colorize_mask(np.array(Image.open(mask_path)))
            show_large = st.checkbox("Large mask preview", value=False)
            render_mask_viewer(mask_rgb, max_height=820 if show_large else 520)
            st.caption(f"Mask size: {mask_rgb.shape[1]} x {mask_rgb.shape[0]} px")
            render_legend()
        else:
            st.info("No mask PNG found for this slide.")

    with right:
        fractions = pd.DataFrame(
            {
                "artifact": [label for label in ARTIFACT_COLUMNS.values()],
                "percent": [float(row.get(col, 0.0)) * 100 for col in ARTIFACT_COLUMNS],
            }
        )
        fig = px.bar(fractions, x="artifact", y="percent", labels={"percent": "% of tissue", "artifact": ""})
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

        slide_tiles = tiles[tiles["slide_id"] == slide_id].copy() if "slide_id" in tiles.columns else pd.DataFrame()
        if not slide_tiles.empty:
            slide_tiles["artifact_percent"] = slide_tiles["artifact_fraction_of_tissue"] * 100
            fig_tiles = px.scatter(
                slide_tiles,
                x="tile_x",
                y="tile_y",
                color="artifact_percent",
                size="tissue_px",
                color_continuous_scale="Reds",
                labels={"artifact_percent": "Artifact %"},
            )
            fig_tiles.update_yaxes(autorange="reversed")
            fig_tiles.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_tiles, use_container_width=True)


def resolve_mask_path(row: pd.Series, cohort_dir: Path) -> Path | None:
    value = row.get("mask_path")
    if isinstance(value, str) and value:
        path = Path(value)
        if not path.is_absolute():
            path = cohort_dir / path
        if path.exists():
            return path
    fallback = cohort_dir / "mask_qc" / f"{row['slide_id']}_mask.png"
    return fallback if fallback.exists() else None


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in CLASS_COLORS.items():
        rgb[mask == cls] = color
    return rgb


def render_mask_viewer(rgb: np.ndarray, *, max_height: int) -> None:
    image = Image.fromarray(rgb)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    components.html(
        f"""
        <div style="
            width: 100%;
            height: {max_height}px;
            overflow: auto;
            border: 1px solid #e5e7eb;
            background: #ffffff;
            display: flex;
            align-items: flex-start;
            justify-content: center;
        ">
            <img src="{data_uri}" alt="GrandQC artifact mask" style="
                display: block;
                max-width: 100%;
                max-height: {max_height - 8}px;
                width: auto;
                height: auto;
                object-fit: contain;
                image-rendering: pixelated;
            " />
        </div>
        """,
        height=max_height + 18,
        scrolling=False,
    )


def render_legend() -> None:
    labels = [
        "1 Normal tissue",
        "2 Fold",
        "3 Darkspot / foreign object",
        "4 Pen marking",
        "5 Edge / air bubble",
        "6 Out of focus",
        "7 Background",
    ]
    st.caption(" | ".join(labels))


if __name__ == "__main__":
    main()
