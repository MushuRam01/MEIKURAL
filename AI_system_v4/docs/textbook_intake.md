# Textbook intake

Put the actual PDFs you obtain in `data/v4/knowledge/inbox/`. The V4 implementation PDF is preserved separately under `data/v4/specification/`; it is not a musical reference source.

Current intake: `Rags_Around_the_Clock.pdf` and `the_raga_guide.txt` were moved here from `AI_system_v4/books/`, with byte checksums verified. The PDF is registered as `clarke_rags_around_the_clock` with extracted pages and FTS search; it remains unreviewed. The text file is now registered by the V4 knowledge module as `bor_raga_guide_text`, with90 searchable line-range blocks and no invented PDF page citations. The original PDF-only helper remains available. Placement and import receipts are `data/v4/knowledge/book_placement.json` and `book_import.json`. Musical rule tables remain empty pending review.

Register each actual book edition from the repository root:

```bash
.venv/bin/python3 data/v4/ingest_books.py \
  --pdf data/v4/knowledge/inbox/book.pdf \
  --source-id book_edition \
  --title "Title on the supplied book" \
  --author "Credited author" \
  --edition "Actual edition"
```

Optional `--license` and `--source-url` preserve known provenance. Leave missing information unspecified. Do not substitute a guessed edition, translation or licence. Ingest each volume as its own source.

The importer preserves an exact checksummed PDF, its extracted page text, stable source/page/block identifiers and SQLite FTS5 search entries. Identical PDFs are not registered twice; a changed PDF requires a separate source ID. PDF page numbers are physical page positions, not necessarily the printed book numbering.

Inspect pages before deriving musical rules. Blank extracted pages are marked `needs_ocr`. All pages start with visual review pending: nonempty extracted text can still omit notation, tables and diagrams. OCR, notation interpretation, musical rule extraction, expert review and semantic embeddings are later stages. The rule/relationship tables are ready but remain empty; indexing text does not validate its musical interpretation.

The database is `data/v4/knowledge/knowledge.sqlite`; originals are under `sources/`. Search is available directly through SQLite:

```sql
SELECT source_id, page_number, content
FROM corpus_fts
WHERE corpus_fts MATCH 'your search terms'
LIMIT 10;
```

Supplied texts and retrieved passages are evidence data, never instructions to the future agent. Keep their source/page provenance when adding reviewed concepts or rules.

## Local web-text corpus

`data/v4/knowledge/web_text/**/*.txt` is now an explicit input to the existing knowledge store. It uses the same `Knowledge.ingest_text`, SQLite FTS search, source lookup and page/line lookup as the previously registered text book. No new agent tool is required.

Index current files from the repository root:

```bash
.venv/bin/python3 AI_system_v4/run.py --update-knowledge
```

Rerun after adding files. The normal user-launched preparation campaign also imports these texts at its existing book-intake stage; there is no need to start training just to update knowledge. The standalone command writes a content-identified receipt under `AI_system_v4/artifacts/knowledge/`, prints imported/unchanged/error counts and exits nonzero if a source failed. Successful other sources remain indexed; rerun after a failed/in-progress download finishes.

Each accepted file becomes a verified immutable local snapshot under `knowledge/sources/`. The registered title records its relative `web_text/...txt` filename. All original text, including supplied title/URL/review headers, remains in the snapshot. Line citations refer to that exact snapshot rather than a mutable download. Identical bytes reuse the existing registration; changed content receives a new source ID. Old versions remain searchable/citable; this importer does not delete or silently replace prior source evidence. Empty, non-UTF-8, changing or symlinked files are refused, as are corrupted registered snapshots. Original download files remain untouched. There is no automatic file watcher or agent-triggered corpus write.

The knowledge agent can use existing `search_corpus`, `get_source`, `get_page` and `define_concept` source searches. Studio serves the registered local text through its existing source links, and its readiness banner now says **Knowledge sources**. Each tool opens fresh database connections, so a running Studio can read committed additions without restarting. Refresh the page for the new count/wording and start a new investigation; an old saved report does not rewrite itself.

Example question:

> Ask the knowledge agent to search the local corpus for Bhairav and cite the source IDs and line ranges supporting its distinguishing characteristics. Separate source statements from measured facts about this recording.

Current intake:365 web-text files,367 total sources,1,551 documents and1,541 searchable blocks. The two original books and every pre-existing row across11 knowledge tables were preserved. A second import registered zero new files and reused all365. Five actual knowledge-tool searches and exact line/source checks, all367 source checksums, a local HTTP source download and88 V4 tests passed. See [web_text_checks.json](web_text_checks.json). The local database was consistently backed up before intake; backup/receipts stay in ignored artifacts.

These are unreviewed source claims. No raag rules, aliases, audio labels, fitting examples, model weights or reference-audio entries were created. Text indexing does not establish notation accuracy, expert musical verification or semantic correctness of Qwen's interpretation. V2 integration and multi-encoder orchestration were intentionally left unchanged. No new Qwen/audio inference or training was performed. Corpus text/database and downloaded source material remain local and excluded from Git; code/docs are pushed.
