# Additional source incorporated: unified inventory

Completed 2026-11-23. Source revision `8011b282187167c37c17ea548280e39518674103`.

## Result

| Item | Measured count |
|---|---:|
| Saraga original recordings, referenced in place | 108 |
| Hugging Face excerpt assets | 1,960 |
| Hugging Face parent video IDs | 412 |
| Combined registered audio assets | 2,068 |
| Added excerpt duration | 11.685465 hours |
| Added audio bytes | 644,951,262 |
| Successful full HF decodes | 1,960 / 1,960 |
| Supplied HF train clips | 1,810 |
| Supplied HF protected test clips | 150 |
| Candidate learning-pool assets, including Saraga | 1,918 |
| HF decoder warning clips | 0 |

Downloaded exactly one audio representation: individual MP3 assets under `data/raw/hindustani_raag_small/8011b282187167c37c17ea548280e39518674103/`. No Parquet audio payload was downloaded. Saraga is unchanged; merged manifests reference both source directories. Added audio: 1,947 stereo 48-kHz files and 13 stereo 44.1-kHz files. Do not interpret summed excerpt duration as non-overlapping independent music time.

## Unified registry

Local machine-readable registry: `AI_system/artifacts/registry/merged_v1/assets.jsonl`, `assets.parquet`, `assets.csv`. Manifest SHA-256: `4f9d19987c082ff4a58d61852dd9677e5d80cb42d8227ed52875f201f7b01935`; completion marker verified. Configuration: `AI_system/configs/merge_sources.json`. Source-specific full decode records and raw fingerprints are cached alongside the registry.

Every HF asset retains parent-video identity, clip index, original split, file checksum, source revision, supplied raag and tonic annotation. Artist and absolute source offsets remain unknown. Saraga asset IDs and original metadata are retained; no physical audio concatenation or reconstruction of absent full performances was attempted.

`data_role=learning_pool` is a candidate role, not approval to train. All assets have `eligible_for_fitting=false` and `eligible_for_reference_index=false` until experiment splits/review are finalised. The 150 supplied test clips are `evaluation_only` with a protected external-test split. Do not promote them through an alternative encode or source. No validation split, OOD class reservation, retrieval index, training or model feature extraction was created by this integration.

## Labels

The 50 HF labels include 19 unique exact-normalised matches to Saraga names. Those share the supplied Saraga UUID, with the original HF spelling and mapping rule preserved. The other 31 retain source-specific concept IDs: ten have proposed spelling aliases and the remainder are unmapped; review `merged_inventory/label_mapping.csv`. There are currently 92 **provisional registered concept IDs**, not a claim of 92 distinct musicologically verified raags. `Malhar`, `Sarang`, and `Yaman` were not collapsed into narrower existing identities.

All confidence values remain null; source annotation is provenance, not independent musical verification. Supplied `tonic_hz` is diagnostic evidence only and does not become a production inference dependency. Curated-layer CC BY-NC-SA 4.0 and unlicensed-by-curator audio rights remain separate fields.

## Duplicate and leakage controls

The new candidate search compares short HF fingerprints at arbitrary offsets in longer references. It also searches internal HF re-use, so different video IDs do not automatically mean different performances.

- 58 total candidate passage matches; 38 cross-parent-video passage matches across 9 video-ID pairs.
- 0 cross-source Saraga/HF candidates detected by this algorithm.
- 20 candidate matches already share a parent video and may reflect overlapping excerpts.
- 511 conservative connected leakage groups after combining parent video groups and candidate links; these are not certified independent performances.
- No supplied train/test video-ID overlap; no detected candidate link required holding back an additional learning-pool asset. Protected-test role would propagate to an entire linked component if a later match is found.

Candidates are retained for review, conservatively grouped, and **not deleted or declared confirmed duplicates**. See `merged_inventory/duplicate_candidates.csv`. The search uses 32 anchors, overlapping 16-bit bands, top-20 offset-vote candidates, at least 100 fingerprint frames, at least 80% query coverage and at most 0.15 mean bit error. Overly common anchors are skipped. This bounded heuristic can miss pitch/time modifications, low-information audio, alignment differences, partial overlaps below the configured coverage, or candidates displaced from the shortlist. Zero cross-source matches does not establish independence.

## Verification and rerun

- Eight focused tests pass, including arbitrary-offset subclip detection with bit errors, parent grouping, test protection propagation, malformed paths, and the original encoder/media tests.
- JSONL/CSV/Parquet row counts agree; manifest/completion hashes agree; 2,068 unique IDs; every audio/fingerprint path exists; original Saraga manifest unchanged.
- Role homogeneity verified across parent and leakage groups; all candidate links share a group; all supplied test clips remain protected.
- Ruff, pip dependency check, and git whitespace check pass. No new dependencies were installed for this integration.

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
source .venv/bin/activate
# Resumes pinned download, reuses checksum/config/source-validated decode records:
python3 AI_system/audit_misc_tmp_scripts/merge_sources.py
# When all raw files are already present:
python3 AI_system/audit_misc_tmp_scripts/merge_sources.py --skip-download
python3 -m pytest -q AI_system/tests
```

The output directory is a discovery registry snapshot. Freeze a new version before referencing it from experiments; rerunning the command regenerates derived manifests. Audio remains separate and unchanged. Canonical performance review, artist-disjoint split assignment, alias decisions and final experiment eligibility are the next block.
