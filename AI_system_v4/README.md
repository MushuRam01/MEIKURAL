# V4 dataset preparation

This is the data-preparation layer for the supplied V4 specification. It builds no CNN, agents or VLM and does not modify V1–V3 or source recordings. Use the existing root CUDA environment; no package upgrades are required.

```bash
# Build/resume validation and publish the input dataset.
.venv/bin/python3 AI_system_v4/scripts/prepare_dataset.py

# Verify published files, source links, checksums and database integrity.
.venv/bin/python3 AI_system_v4/scripts/prepare_dataset.py --verify

# Initialise/check the textbook intake database.
.venv/bin/python3 AI_system_v4/scripts/ingest_books.py
```

Everything consumed by V4 is reachable under `data/v4/`: neutral audio links, original sidecars, normalized metadata, exact 22,050-Hz sample/chunk indexes and masks, inherited roles, SQLite registries and textbook intake. Large generated data remain ignored by Git. The scripts/config/tests are versioned here and linked into the data folder for convenience.

The input snapshot includes all 2,068 canonical corpus assets and the separate 20 protected handpicked external recordings. Fitting uses only the corrected admitted fitting role, never recursive discovery over all audio links. Source splits and experiment roles are separate. Current combined-development roles are preserved; unresolved HF artists prevent an artist-disjoint claim. Existing final/OOD and external recordings remain nonlearning. Metadata and annotations are retained for every asset, including unlabelled/quarantined/sealed material.

Published version: `data/v4/versions/v4_dataset_001/`. Full checksum and decode checks passed for all 2,088 audio assets. The registry includes 108 Saraga recordings, 1,960 HF excerpts, 20 protected external performances, 17,030 chunk intervals, 669 Saraga sidecars and 2,068 provided tonic values. There are 82 catalogue concepts across all roles; the inherited fitting subset has 1,450 assets, 332 parent groups and 61 concepts. It contains 9,051 fitting chunk intervals. All 777 Saraga per-recording audio/sidecar files are retained; OS files and the redundant top-level path catalogue remain in the original tree.

See [the exact preparation report](docs/dataset_preparation.json) for role counts and limitations and [textbook intake](docs/textbook_intake.md) for book preparation. The 3,305 structurally parsed annotation rows remain unreviewed; 2,480 review entries preserve unknown flags, malformed input and timing overruns.

Provided tonic/pitch data are diagnostic/silver evidence. `provided_tonic` and `estimated_tonic_hz` are separate; the latter is null until V4 runs its own audio-only preprocessing. The query-safe export/view hides labels, original filenames and provided tonic. Source manual annotations retain original flags and review status; structural parsing does not establish musical correctness. No auxiliary label is automatically expert-reviewed.

Chunks start at every 15-second tick, including partial tails with at least five real seconds, with a 30-second padded shape. Exact samples come from continuous arithmetic-mean mono decoding at 22,050 Hz. Masks are compact intervals. Overlap-corrected duration weights sum to the covered performance duration. These are source/chunk indexes, not precomputed STFT arrays: V4 feature extraction, global estimated Sa and model training are later stages. The JSON configuration pins their intended processing settings; RMS scaling and tonic-relative STFT have not been applied to source audio.

Textbook PDFs go in `data/v4/knowledge/inbox/`. Register one with its supplied bibliographic information:

```bash
.venv/bin/python3 data/v4/ingest_books.py \
  --pdf data/v4/knowledge/inbox/book.pdf \
  --title "Actual book title" --author "Actual author" --source-id my_book_edition
```

The helper copies the exact PDF into a content-addressed local source store, extracts pages with the installed Poppler tools, and builds SQLite FTS5 search blocks with source/page IDs. Unknown rights/edition/year remain null. Scanned pages require OCR; all pages require visual/notation review. No musical rules or relationships are invented. Source images can be rendered from the preserved PDF when V4's page tool is built. No books are downloaded by preparation.
