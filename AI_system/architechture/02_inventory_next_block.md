# Dataset inventory: finalising the first block

The completed audit is a discovery snapshot. Its asset IDs combine metadata MBID (or relative path) with file SHA-256, so an alternate encoding receives a different asset identity. **Do not call these final canonical performance IDs.** The next registry block will relate multiple file assets to one provenance/fingerprint-backed recording identity and preserve that mapping in a versioned store.

## Proposed registry interfaces

- `register_source(config)`: enumerate technical metadata and retain source provenance; no raw changes.
- `review_metadata(inventory_id, patch, provenance)`: append a reviewed correction; never overwrite the supplied JSON.
- `group_duplicates(version)`: exact evidence plus reviewed robust fingerprint matches; ambiguous matches remain review items.
- `propose_splits(policy, seed, registry_version)`: artist/duplicate-group-aware candidate manifests with coverage and exclusion reasons.
- `audit_leakage(split_manifest)`: refuse duplicate, performance, artist-policy, and role crossings before any chunk index is accepted.
- `set_data_role(recording_id, role, provenance)`: versioned role events; evaluation-to-learning promotion never erases historic results.

## What needs review first

1. `inventory/review_queue.csv`: 15 missing raag annotations, 46 missing lead flags, 12 duration discrepancies, and decoder warnings. Issues overlap; do not sum them as separate recordings. Do not auto-remove files based on titles.
2. `inventory/artist_candidates.csv`: explicit lead vs sole credited vocal/album identity; confirm the intended grouping policy. Accompanist overlap is retained and reported separately.
3. `inventory/raag_coverage.csv`: 40 singleton classes and 42 classes with only one candidate principal artist mean class coverage must be reported per fold.
4. Dataset-level licence/source attribution and canonical alias dictionary. UUID identities govern mappings; spelling similarity is not sufficient.

## Split/evaluation proposal

- Do not select a final 61-class training/test configuration yet.
- First benchmark supported known classes with leave-one-principal-artist-out folds; each fold lists unseen classes separately rather than claiming they were known in training.
- Primary-vocalist-disjoint and all-credited-artist-disjoint results are different experiments. The latter has seven connected groups, including one with 75 recordings, so a balanced three-way split is severely constrained.
- Singleton raags can support exploratory reference memory or predeclared withheld-raag tests, but cannot simultaneously support independent known training and known testing.
- Reserve validation folds for representation/layer selection and calibration. External YouTube material is not a replacement for validation once repeatedly inspected to tune the system.
- New external recordings get checksums, fingerprint comparisons, trusted label provenance and explicit roles before any evaluation. A folder/YouTube title is an unverified label proposal unless reviewed.
- Protect a final evaluation manifest. Use recording-level bootstrap intervals; overlapping windows do not increase independent sample counts.

## Block acceptance criteria

- Every asset links to raw provenance and immutable checksum, and every canonical recording links to its assets.
- Missing fields and review state remain explicit; no unapproved pseudo-labels.
- No duplicate group, recording, or artist group crosses a split contrary to its named policy.
- No evaluation-only episode can enter the learning/retrieval index.
- Reviewed role/label changes are reversible events with user/source attribution.
- Unit fixtures cover alternate encodes, shared accompanists, missing lead flags, missing labels and corrupt media. Full schema/role enforcement is a next-block implementation, not yet complete.
