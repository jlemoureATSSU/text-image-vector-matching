from __future__ import annotations

import argparse
from pathlib import Path
import osxphotos

from src.db import get_connection
from src.embedder import ClipEmbedder


def resolve_photo_file(photo: osxphotos.PhotoInfo) -> tuple[Path, str] | None:
    if photo.path and Path(photo.path).is_file():
        return Path(photo.path), "original"
    for deriv in photo.path_derivatives or []:
        if deriv and Path(deriv).is_file():
            return Path(deriv), "derivative"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Apple Photos into pgvector.")
    parser.add_argument("--limit", type=int, default=None, help="Max new photos to index")
    args = parser.parse_args()

    print("Loading Apple Photos library...")
    photosdb = osxphotos.PhotosDB()
    still_photos = [p for p in photosdb.photos() if not p.ismovie]
    print(f"Found {len(still_photos)} still photos in Apple Photos.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT photo_uuid FROM images")
            existing = {row[0] for row in cur.fetchall()}

        to_index = [p for p in still_photos if p.uuid not in existing]
        if args.limit is not None:
            to_index = to_index[: args.limit]

        if not to_index:
            print("Nothing new to index.")
            return

        print("Loading OpenCLIP model (first run downloads ~605MB weights)...")
        embedder = ClipEmbedder()
        print(f"Using {embedder.model_id} on {embedder.device}. Indexing {len(to_index)} photos...")

        indexed = 0
        skipped = 0
        failed = 0

        for i, photo in enumerate(to_index, start=1):
            resolved = resolve_photo_file(photo)
            if resolved is None:
                skipped += 1
                continue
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
                if indexed % 25 == 0 or i == len(to_index):
                    print(f"  [{i}/{len(to_index)}] indexed={indexed} skipped={skipped} failed={failed}")
            except Exception as exc:
                conn.rollback()
                failed += 1
                print(f"  [error] {photo.uuid} ({path.name}): {exc}")

    print(f"Done. Indexed={indexed}, Skipped={skipped}, Failed={failed}")


if __name__ == "__main__":
    main()
