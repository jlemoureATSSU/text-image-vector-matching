from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import osxphotos

from src.db import get_connection
from src.embedder import ClipEmbedder


def resolve_photo_path(photo: osxphotos.PhotoInfo) -> Path | None:
    if photo.path and Path(photo.path).is_file():
        return Path(photo.path)
    for deriv in photo.path_derivatives or []:
        if deriv and Path(deriv).is_file():
            return Path(deriv)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed Apple Photos by text.")
    parser.add_argument("query", type=str, help="Natural language description to search for")
    parser.add_argument("--top", type=int, default=5, help="Number of results to return")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open matching photos in macOS Preview",
    )
    parser.add_argument(
        "--paths",
        action="store_true",
        help="Show full file paths in output",
    )
    args = parser.parse_args()

    embedder = ClipEmbedder()
    query_vec = embedder.embed_text(args.query)

    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT photo_uuid, 1 - (embedding <=> %s) AS similarity, taken_at, source
            FROM images
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_vec, query_vec, args.top),
        )
        rows = cur.fetchall()
    conn.close()

    if not rows:
        print("No images indexed yet. Run: uv run python -m src.ingest")
        return

    photosdb = osxphotos.PhotosDB()
    by_uuid = {p.uuid: p for p in photosdb.photos(uuid=[r[0] for r in rows])}

    paths_to_open: list[str] = []
    print(f'\nQuery: "{args.query}" (top {len(rows)})\n')
    print(f"{'#':<3} {'Cosine':>8}   {'Date':<10}  {'Filename'}")
    print("-" * 52)
    for rank, (uuid, score, taken_at, _source) in enumerate(rows, start=1):
        photo = by_uuid.get(uuid)
        path = resolve_photo_path(photo) if photo else None
        filename = photo.original_filename if photo else uuid
        date_str = taken_at.strftime("%Y-%m-%d") if taken_at else "unknown"
        print(f"{rank:<3} {score:>8.4f}   {date_str:<10}  {filename}")
        if args.paths and path:
            print(f"    {path}")
        if path:
            paths_to_open.append(str(path))
    print()

    if args.open and paths_to_open:
        subprocess.run(["open", *paths_to_open], check=False)


if __name__ == "__main__":
    main()
