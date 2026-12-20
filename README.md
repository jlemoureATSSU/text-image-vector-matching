# text-image-vector-matching

Local text-to-image search for a macOS Apple Photos library. Type a description like `"picture of a ring on a hand"` and get back the closest matching photos using OpenCLIP and Postgres (`pgvector`).

Everything runs locally on your Mac. Photos are read directly from your Apple Photos library (read-only via `osxphotos`) so nothing gets duplicated or uploaded.

## Requirements

- macOS (Apple Silicon recommended for MPS GPU support)
- [Homebrew](https://brew.sh)
- [OrbStack](https://orbstack.dev) or Docker Desktop
- `uv`

## Setup

Install OrbStack and `uv` if you don't have them:

```bash
brew install --cask orbstack
brew install uv
```

Open OrbStack once (`open -a OrbStack`) to finish setup, then install the Python dependencies and start Postgres:

```bash
uv sync
docker compose up -d
```

### Full Disk Access

macOS blocks terminal apps from reading `~/Pictures/Photos Library.photoslibrary` by default.

1. Open **System Settings > Privacy & Security > Full Disk Access**
2. Enable your terminal or IDE (Terminal, iTerm, Cursor, etc.)
3. Fully quit (`Cmd+Q`) and reopen the app

## Usage

### Ingest photos

Index a small batch first to test (the first run downloads the ~605 MB OpenCLIP weights to your local cache):

```bash
uv run python -m src.ingest --limit 50
```

Index the rest of your library:

```bash
uv run python -m src.ingest
```

Ingest is incremental — re-running it skips photos that are already in Postgres and only embeds new ones. Videos are skipped. If you have iCloud "Optimize Mac Storage" enabled, it falls back to Apple Photos' local preview image when the original isn't on disk.

### Web UI (Streamlit)

Start the local web interface:

```bash
uv run python -m streamlit run src/app.py
```

This opens `http://localhost:8501` in your browser. It keeps the OpenCLIP model loaded in memory so searches return immediately, shows results with dates and cosine scores, and lets you filter by year or index new photos from the sidebar.

### Search (CLI)

```bash
uv run python -m src.search "picture of a ring on a hand"
```

Useful flags:

```bash
# Return top 10 matches and open them in Preview
uv run python -m src.search "two people in front of a christmas tree" --top 10 --open

# Print full file paths
uv run python -m src.search "dog on the beach" --paths
```

## Database commands

Start or stop Postgres (stopping keeps your data in the `pgdata` Docker volume):

```bash
docker compose up -d
docker compose down
```

Check how many photos are indexed:

```bash
docker exec -it photo-search-db psql -U photos -d photos -c 'SELECT count(*) FROM images;'
```

Wipe and recreate the database from scratch:

```bash
docker compose down -v && docker compose up -d
```

## Notes

- **PermissionError on `Photos.sqlite`:** Make sure your terminal/IDE has Full Disk Access and was fully quit (`Cmd+Q`) and reopened.
- **Cosine scores look low (e.g. `0.25–0.35`):** That's normal for CLIP text-to-image similarity. Go by the ranking rather than expecting numbers near `1.0`.
- **Hugging Face token warning:** You can ignore it. Hugging Face is only used once to download the model weights; all embedding and search runs locally.
