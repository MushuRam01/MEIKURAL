# Additional source assessment: hindustani-raag-small

Inspected 2026-11-23. Source: https://huggingface.co/datasets/neerajaabhyankar/hindustani-raag-small
Pinned revision: `8011b282187167c37c17ea548280e39518674103`.

## Measured metadata

- 1,960 clip records across 50 raag labels: 1,810 train clips from 362 video IDs and 150 test clips from 50 video IDs.
- Source filenames preserve video identity and chunk index. No shared video IDs between supplied train and test filenames were found. This does not establish artist disjointness or exclude the same performance uploaded under different video IDs.
- Metadata columns: `file_name`, `label`, `tonic_hz`. Artist, absolute clip offsets, authoritative performance IDs and label-source evidence are not supplied as fields.
- Dataset card describes 20–60-second excerpts. The rows endpoint's first 100 train rows are an ordered preview, not a random or complete sample.
- Curated annotations/organisation use CC BY-NC-SA 4.0; the curator explicitly grants no licence to underlying third-party audio. Retain separate rights/provenance fields, never a blanket audio licence inferred from the card.

## Integration decision

Eligible candidate source for a **logical registry merge**, not physical concatenation or automatic training inclusion. Download one representation (individual MP3 assets or Parquet), not both. Keep the source separate from Saraga, pin the revision, and preserve original split plus proposed experiment role separately.

1. Register each video as a source group and each excerpt as an asset, preserving original labels and tonic annotations.
2. Review UUID-backed raag aliases; do not equate broad names (`Malhar`, `Sarang`, `Yaman`) with more specific Saraga raags automatically.
3. Recover/review performer identities where possible; otherwise mark artist-disjoint eligibility unresolved. Split by parent source video and identified performance/artist groups, never randomly by clip.
4. Compare excerpts against Saraga and future YouTube evaluation material. The current similar-duration whole-recording duplicate screen is insufficient for short excerpts inside long Saraga recordings; implement subclip-aware fingerprint matching before claiming cross-source independence.
5. Feed clips through identical raw-audio preprocessing. Split longer excerpts into configured windows; retain shorter clips with valid-duration handling. Do not join separated chunk indices into a continuous temporal trajectory without verified source offsets/continuity.
6. Preserve `tonic_hz` as annotation/diagnostic evidence. The production raw-audio path must estimate tonic itself; supplied annotations cannot be required at inference or silently replace estimates.
7. Keep supplied test clips protected initially. Any promoted-to-learning asset receives an explicit versioned role change and is excluded from subsequent independent evaluation claims.

Useful first for frozen-encoder retrieval/reference diversity and supervised small-model learning after review. Less suitable for full-performance temporal development without original recordings and verified offsets. More clips do not automatically imply more independent performances or trusted labels.

## Scope of this assessment

Metadata and documentation downloaded only to ignored `AI_system/artifacts/audit/hindustani_raag_small_metadata/`. No audio download, decode audit, cross-corpus duplicate search, registry merge, training, or feature extraction was performed. Source label correctness and audio rights are not independently verified.
