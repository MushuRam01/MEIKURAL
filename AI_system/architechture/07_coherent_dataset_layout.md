# Coherent dataset directory: data/AI_sys

Created and verified 2026-11-23. Storage choice: **relative symbolic links to immutable raw sources**, not copied audio or hard links. This saves another multi-gigabyte audio/annotation copy and gives downstream decoders ordinary file paths. The originals remain the authoritative stored bytes.

## Layout

```text
data/AI_sys/
  _dataset.json                  # layout version, source registry/config/manifest hashes
  manifest.jsonl                 # authoritative per-audio view paths and eligibility
  jog/
    youtube_<video-id>/
      train_[<video-id>]_chunk0.mp3  # relative symlink to original
      ...
      performance.json           # all excerpt rows, provenance, roles and annotations
    saraga_<title>_<asset-id>/
      <original audio>.mp3.mp3    # relative symlink; original names preserved
      <original metadata>.json
      <pitch/tonic/other annotations>.txt
      performance.json
  _unlabelled/
    saraga_<title>_<asset-id>/
      ...
```

Actual example: `jog/youtube_-4Kx_UwbUwg/train_[-4Kx_UwbUwg]_chunk0.mp3`.

## Verified content

- 2,068 audio assets: 108 full Saraga recordings and 1,960 HF excerpts.
- 520 source-performance folders: 108 Saraga assets and 412 parent YouTube videos. These are source groups, not a claim of 520 independent performances; suspected alternate uploads remain separate folders linked by leakage metadata.
- 93 label folders, including `_unlabelled` for the 15 unlabelled Saraga recordings. Other folders represent 92 provisional label identities, including unresolved aliases; do not report them as 92 verified distinct raags.
- 2,737 relative links: 2,068 audio files and all 669 recording-level Saraga sidecars. Dotfiles/filesystem metadata and dataset-wide indexes were excluded.
- HF row-specific metadata, supplied tonic, source split, video identity and licence distinctions are embedded in each generated `performance.json`; dataset-wide source README/LICENSE/metadata.csv remain in the original HF root.
- All linked related files were checked against original bytes; every audio checksum agrees with the audited registry. No source was renamed, edited, concatenated or deleted, and no audio bytes were copied.
- 1,918 candidate learning-pool assets and 150 evaluation-only assets; all fitting/reference eligibility flags remain false until experiment review/splits are finalised. Folder labels do not override this.
- Source registry SHA-256: `4f9d19987c082ff4a58d61852dd9677e5d80cb42d8227ed52875f201f7b01935`.
- View manifest SHA-256: `e5833c88255be2783c3e4451948cb9050664199e5ee706036607302424c8f3e8`.

## Downstream contract

Use `AI_system/configs/dataset_view.json` for the coherent root, and enumerate `data/AI_sys/manifest.jsonl`. Resolve each `audio_path` relative to `data/AI_sys`. Use `performance.json` for the original full metadata, and retain `parent_recording_id`, `leakage_group`, roles and source splits throughout chunking/caching.

Never ingest both this view and its raw backing directories into the same experiment. That would register the same audio twice. Do not concatenate separate YouTube excerpts into a fabricated continuous performance, infer artist identity from a folder, or convert a held-out clip into a training sample because it sits beneath a raag name.

**Keep both original raw directories. Deleting or moving them independently breaks this view. Treat links as read-only: writing through one changes the original.** Derived audio and features belong in separate artifacts. Relative symlinks continue working when the whole repository/raw/view tree is relocated together; historical absolute provenance paths in metadata remain audit records.

## Reproduce or verify

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
source .venv/bin/activate
python3 AI_system/audit_misc_tmp_scripts/build_dataset_view.py
python3 -m pytest -q AI_system/tests
```

The builder validates the completed registry and source audio hashes before an initial build, creates the layout in a sibling staging directory, verifies every link/checksum, then publishes by rename. Rerunning with the same registry/config verifies the existing view. Changed/mismatching nonempty destinations are refused rather than overwritten. Configuration/registry changes require an explicitly new destination or a reviewed rebuild policy.

Ten focused tests pass, covering grouping, relative link resolution, preserved evaluation status, source-change refusal, and idempotent verification as well as earlier foundation/integration checks. No training, resampling, feature extraction or split reassignment was performed in this step.
