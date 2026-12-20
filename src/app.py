from __future__ import annotations

from pathlib import Path
import subprocess
import osxphotos
from PIL import Image, ImageOps
import streamlit as st

from src.db import get_connection
from src.embedder import ClipEmbedder

st.set_page_config(page_title="Photo Search", layout="wide")


@st.cache_resource
def load_embedder() -> ClipEmbedder:
    return ClipEmbedder()


@st.cache_resource
def load_photos_db() -> osxphotos.PhotosDB:
    return osxphotos.PhotosDB()


def resolve_photo_file(photo: osxphotos.PhotoInfo) -> tuple[Path, str] | None:
    if photo.path and Path(photo.path).is_file():
        return Path(photo.path), "original"
    for deriv in photo.path_derivatives or []:
        if deriv and Path(deriv).is_file():
            return Path(deriv), "derivative"
    return None


def resolve_photo_path(photo: osxphotos.PhotoInfo) -> Path | None:
    resolved = resolve_photo_file(photo)
    return resolved[0] if resolved else None


def run_ingest_ui() -> None:
    load_photos_db.clear()
    photosdb = load_photos_db()
    still_photos = [p for p in photosdb.photos() if not p.ismovie]

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT photo_uuid FROM images")
            existing = {row[0] for row in cur.fetchall()}

        to_index = [p for p in still_photos if p.uuid not in existing]
        if not to_index:
            st.toast("No new photos to index.")
            return

        embedder = load_embedder()
        progress = st.progress(0.0, text=f"Indexing 0 / {len(to_index)} new photos...")
        indexed = 0
        skipped = 0
        failed = 0

        for i, photo in enumerate(to_index, start=1):
            resolved = resolve_photo_file(photo)
            if resolved is None:
                skipped += 1
            else:
                path, source = resolved
                try:
                    vec = embedder.embed_image(path)
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO images (photo_uuid, embedding, model, source, taken_at)
                            VALUES (%s, %s, %s, %s, %s)
                            ON CONFLICT (photo_uuid) DO NOTHING
                            """,
                            (photo.uuid, vec, embedder.model_id, source, photo.date),
                        )
                    conn.commit()
                    indexed += 1
                except Exception:
                    conn.rollback()
                    failed += 1
            progress.progress(
                i / len(to_index),
                text=f"Indexing {i} / {len(to_index)} (indexed={indexed}, skipped={skipped}, failed={failed})",
            )

    progress.empty()
    st.toast(f"Done: indexed {indexed}, skipped {skipped}, failed {failed}")
    st.rerun()


def get_indexed_count() -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM images")
            return int(cur.fetchone()[0])


def get_available_years() -> list[int]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT EXTRACT(YEAR FROM taken_at)::int AS year
                FROM images
                WHERE taken_at IS NOT NULL
                ORDER BY year DESC
                """
            )
            return [row[0] for row in cur.fetchall()]


def search_photos(query: str, top_k: int, year: int | None = None) -> list[tuple[str, float, object]]:
    embedder = load_embedder()
    query_vec = embedder.embed_text(query)
    with get_connection() as conn:
        with conn.cursor() as cur:
            if year is not None:
                cur.execute(
                    """
                    SELECT photo_uuid, 1 - (embedding <=> %s) AS similarity, taken_at
                    FROM images
                    WHERE EXTRACT(YEAR FROM taken_at) = %s
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (query_vec, year, query_vec, top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT photo_uuid, 1 - (embedding <=> %s) AS similarity, taken_at
                    FROM images
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (query_vec, query_vec, top_k),
                )
            return cur.fetchall()


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem !important;
    }
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        gap: 0 !important;
    }
    [data-testid="stForm"] [data-testid="stTextInput"] > div > div {
        border-top-right-radius: 0 !important;
        border-bottom-right-radius: 0 !important;
    }
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] button {
        border-top-left-radius: 0 !important;
        border-bottom-left-radius: 0 !important;
        border-left: none !important;
        height: 40px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Apple Photos Search")
cols_per_row = 4

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Results", min_value=1, max_value=20, value=8)

    try:
        years = get_available_years()
        indexed_count = get_indexed_count()
    except Exception as exc:
        years = []
        indexed_count = None
        st.error(f"Database error: {exc}")

    year_choice = st.selectbox("Year", options=["All", *years])
    selected_year = None if year_choice == "All" else int(year_choice)

    st.divider()
    if indexed_count is not None:
        st.metric("Indexed Photos", indexed_count)
    if st.button("Index New Photos", width="stretch"):
        st.session_state["run_ingest"] = True
    if st.button("Refresh Photos Library", width="stretch"):
        load_photos_db.clear()
        st.toast("Photos library refreshed.")
        st.rerun()

if st.session_state.pop("run_ingest", False):
    run_ingest_ui()

with st.form("search_form", border=False):
    input_col, btn_col = st.columns([18, 1], vertical_alignment="bottom")
    with input_col:
        query = st.text_input(
            "Describe what you're looking for",
            placeholder="e.g. picture of two people in front of a christmas tree",
            label_visibility="collapsed",
        )
    with btn_col:
        st.form_submit_button("→", width="stretch")

if query.strip():
    with st.spinner("Searching..."):
        rows = search_photos(query.strip(), top_k, year=selected_year)

    if not rows:
        st.info("No indexed photos yet. Run `uv run python -m src.ingest` first.")
    else:
        photosdb = load_photos_db()
        by_uuid = {p.uuid: p for p in photosdb.photos(uuid=[r[0] for r in rows])}

        for start in range(0, len(rows), cols_per_row):
            cols = st.columns(cols_per_row)
            for col, (uuid, score, taken_at) in zip(cols, rows[start : start + cols_per_row]):
                photo = by_uuid.get(uuid)
                path = resolve_photo_path(photo) if photo else None
                filename = photo.original_filename if photo else uuid
                date_str = taken_at.strftime("%b %-d, %Y") if taken_at else "Unknown date"

                with col:
                    if path:
                        with Image.open(path) as img:
                            st.image(ImageOps.exif_transpose(img), width="stretch")
                    else:
                        st.warning("Image file not found locally.")
                    st.caption(f"**{score:.4f}** · {date_str} · `{filename}`")
                    if path and st.button("Open in Preview", key=f"open_{uuid}"):
                        subprocess.run(["open", str(path)], check=False)
