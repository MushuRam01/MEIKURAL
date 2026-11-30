# Implementation mandate

Build `AI_system_v4` in MEIKURAL without modifying V1–V3, original recordings or protected evaluations. This is an AI-course prototype: Qwen controls investigation, hypotheses, delegation and conclusions; Python handles measurements and storage. A trained encoder is a required deliverable, but failure or absence of a checkpoint must not disable the agent. Reuse existing V2 and STFT infrastructure where compatible. Do not pretend that unimplemented tools work. Prioritise one real end-to-end investigation over optional sophistication. The half-hour constraint is a development priority, not a promise of completed training.

# Master architecture

```{=latex}
\begin{center}
\begin{tikzpicture}[node distance=7mm and 5mm, b/.style={draw=teal,rounded corners,fill=teal!5,align=center,font=\small,minimum height=9mm,text width=43mm}, wide/.style={b,text width=138mm}, a/.style={-{Stealth},thick,draw=teal}]
\node[wide] (u) {User: recording, question, corrections};
\node[wide,below=of u] (o) {Qwen orchestrator: plan, delegate, evaluate, decide};
\node[b,below=of o] (k) {Knowledge agent};
\node[b,left=of k] (ac) {Acoustic agent};
\node[b,right=of k] (g) {Geometry agent};
\node[b,below=of ac] (at) {Pitch, STFT, rhythm, phrase tools};
\node[b,below=of k] (kt) {Textbook, rule, graph lookup};
\node[b,below=of g] (gt) {Vector, contour, reference tools};
\node[b,below=of at] (f) {Audio registry and feature store};
\node[b,below=of kt] (kb) {Source pages, rules, relationships};
\node[b,below=of gt] (db) {Versioned vector and ID registry};
\node[b,below=of f] (raw) {Audio discovery $\to$ global Sa $\to$ chunks};
\node[b,below=of kb] (books) {Textbooks $\to$ ingestion and review};
\node[b,below=of db] (enc) {CNN + training-free melodic baseline};
\node[wide,below=12mm of books] (m) {Shared investigation ledger + deterministic evidence verifier};
\node[wide,below=of m] (ui) {Studio: conclusions, audio, plots, evidence, uncertainty};
\draw[a] (u)--(o); \foreach \n in {ac,k,g} {\draw[a,<->] (o)--(\n);} \foreach \x/\y in {ac/at,k/kt,g/gt,at/f,kt/kb,gt/db,raw/f,books/kb,enc/db} {\draw[a,<->] (\x)--(\y);} \draw[a] (f.east) -- ++(2mm,0) |- (enc.west); \draw[a] (o.east) -- ++(7mm,0) |- (m.east); \draw[a] (m)--(ui);
\end{tikzpicture}
\end{center}
```

One physical Qwen model, four logical roles, sequential execution. Use a Python state machine, not a new agent framework. All roles share a typed ledger, not uncontrolled conversations. The learned vector space is an empirical instrument, not the authority.

# Repository evidence and reuse

- Historical STFT `STFT_trial/src/ver2/preprocessing/features.py` estimates Sa over the complete decoded recording and reuses it for all chunks. `ver1/preprocessing/features.py` wraps `essentia.standard.TonicIndianArtMusic`, resets the estimator each call, and resamples to its configured rate. The repo pins `essentia==2.1b6.dev1389`.
- `STFT_trial/src/ver2/config.json` supplies the parameters below; `prepare.py` discovers audio and caches features; `.ctonic.txt` is optional diagnostic metadata, not required for inference.
- `AI_system_v2/README.md` reports a pitch-only MLP of 227,133 parameters, 19/28 internal selection top-1, 11/20 external top-1 and 15/20 external top-3. These are development results, not a blind benchmark. Import only compatible existing checkpoints and their exact preprocessing/ID maps; never manufacture missing artifacts.
- V3 documents 1,802 assets, 332 fitting parent groups and 61 concepts; its three-epoch pilot recorded 0/28 selection top-1 and nearly collapsed embeddings. Do not depend on the V3 hierarchy.
- Reuse V3 `features.py`, `data.py`, annotation and studio utilities where suitable. Inspect repository and existing environment first.

Sources: [STFT feature code](https://github.com/MushuRam01/MEIKURAL/blob/main/STFT_trial/src/ver2/preprocessing/features.py), [configuration](https://github.com/MushuRam01/MEIKURAL/blob/main/STFT_trial/src/ver2/config.json), [V2 results](https://github.com/MushuRam01/MEIKURAL/blob/main/AI_system_v2/README.md), [V3 pilot](https://github.com/MushuRam01/MEIKURAL/blob/main/AI_system_v3/docs/investigating_pilot.md).

# Runtime and configuration

Use existing `.venv`, PyTorch CUDA, Essentia, Librosa, NumPy, SciPy, SoundFile/FFmpeg, SQLite FTS5, PyMuPDF, Pydantic, Matplotlib/Plotly, and existing studio or Gradio. FAISS optional; exact NumPy cosine retrieval is sufficient. Local Qwen3-VL-4B-Instruct, 4-bit, Transformers or compatible installed runtime. The VLM sees text and images, not native audio. CPU handles feature/retrieval operations; release encoder training GPU allocations before VLM inference. Do not reinstall working dependencies blindly.

```json
{
  "system": {"version":"meikural_v4_001", "device":"cuda", "seed":42},
  "audio": {"sample_rate":22050,"chunk_seconds":30,"stride_seconds":15,
    "min_valid_seconds":5,"rms_dbfs":-20,"max_gain_db":20,
    "peak_ceiling":0.99,"silence_rms":0.00001,"decode_block_samples":65536},
  "tonic": {"scope":"performance","sampleRate":44100,
    "minTonicFrequency":65,"maxTonicFrequency":500,"frameSize":2048,
    "hopSize":512,"binResolution":10,"numberHarmonics":20,
    "harmonicWeight":0.85,"magnitudeCompression":1,"magnitudeThreshold":40,
    "numberSaliencePeaks":5,"referenceFrequency":55},
  "spectrogram": {"n_fft":8192,"win_length":8192,"hop_length":512,
    "window":"hann","center":true,"min_cents":-1200,
    "max_cents_exclusive":4800,"step_cents":25,"dynamic_range_db":80,
    "epsilon":1e-12},
  "encoder": {"embedding_dim":64,"ablation_dimensions":[64,128,256,512,1024],
    "channels":[16,32,64],"dropout":0.25,"epochs":30,"batch_size":8,
    "max_chunks_per_performance":8,"learning_rate":0.001,
    "weight_decay":0.0001,"early_stopping_patience":5},
  "llm": {"model":"Qwen/Qwen3-VL-4B-Instruct","quantization_bits":4,
    "context_length":8192,"max_new_tokens":768,"temperature":0.1,
    "max_images_per_call":2},
  "investigation": {"max_agent_dispatches":8,"max_total_tool_calls":20,
    "max_calls_per_dispatch":4,"max_json_retries":2,
    "max_identical_tool_calls":1,"default_neighbours":10,
    "max_neighbours":30,"wall_clock_seconds":300,"allow_abstention":true}
}
```

These are defaults, not hardware benchmarks. Batch size is measured in performances; microbatch chunks if needed, reduce batch size on OOM and record the change. QLoRA is optional after real failure traces, not part of mandatory training. No network required at inference after assets are acquired.

# Data ingestion and tonic

Recursively discover WAV, MP3, FLAC, M4A, OGG, AAC, OPUS, AIFF and other decodable files from user-supplied roots. Read provided label mapping, folder metadata and Saraga sidecars when available; do not guess labels from ambiguous names. Preserve unknown labels/artists as null. Reuse existing parent/split manifests, hash files, group duplicate recordings and known performers before splitting. Protected queries never enter training or reference memory. Store errors per recording; continue processing. Raw audio stays read-only.

Estimate one Sa using the full waveform, without padding, resampled to 44.1 kHz for Essentia. Use the old normalisation/estimation wrapper; retain provenance, validity and optional alternative candidates from long distributed excerpts. Missing `.ctonic.txt` is normal. If estimation fails, retry distributed excerpts; reviewed tonic overrides are allowed but must be marked and never silently mixed into evaluation. If no credible tonic, keep absolute spectral/rhythm tools, skip relative features and CNN for that recording. Do not use arbitrary default Sa. User corrections invalidate dependent feature and index versions. Whole-song Sa is fixed for ordinary single-tonic performances; local estimates diagnose possible errors only.

Decode mono at 22050 Hz. Windows start at 0, 15, 30 seconds etc.; pad tail to 30 seconds, record true valid interval, skip tails under 5 seconds. Historical V2 used an initial -15 s window: reuse old caches only with their exact convention, or use a distinct preprocessing version. STFT grid: 240 frequency rows, 1292 time frames for a full 30-second window with centered STFT. Interpolate frequency magnitude onto tonic-relative cents, clip relative log magnitude to 80 dB and scale to [0,1]. Save float16 arrays, valid-frame masks, checksums, feature version and per-recording atomic completion receipts. Cache shared across dimensions. Pitch contour: reuse compatible existing extractor or Essentia predominant melody; fallback pYIN only with explicit method and polyphonic limitation. Keep absolute Hz, continuous cents, voiced mask and quality; quantise swaras only as a derived view. Never treat missing data as zero-pitch evidence.

# Encoder: mandatory training and ablations

Input B x 1 x 240 x 1292. Three Conv2d blocks (1 to 16, 16 to 32, 32 to 64), kernels (3,7), (5,5), (3,3), stride 1 and symmetric same padding. Each block: batch norm, ReLU, max pool (2,4). Mask padded frames at pooling; use adaptive average pooling to (12,1) over valid temporal positions, flatten to 768, dropout 0.25, linear 768 to D, L2 normalise with epsilon 1e-8. Classification head D to C (number of fitting raags). Random initialization. D in 64,128,256,512,1024; a larger projection does not guarantee additional independent information.

Train using performance labels, not assumed gold chunk labels. Sample up to eight distributed chunks per parent per step; normalised weighted mean of chunk vectors, then classification cross-entropy. Weight each chunk by sum over its valid seconds of inverse overlap count, so total temporal contribution is not duplicated. Use all valid chunks at evaluation. AdamW lr 0.001, decay 0.0001, 30 epochs max, patience 5, seed 42, choose checkpoint by grouped validation macro recall then top-1. First verify tiny-set memorisation and finite gradients. Optional supervised contrastive loss only after classification works: independent same-label parents are positives and other labels negatives; disable if no valid pairs; never pretend accumulation creates negatives. For first sweep keep objective and all other settings fixed. Record actual parameters, times and failures. Save checkpoint, class map, dimension, exact preprocessing fingerprint, split manifest, metrics and index per dimension. Never mix vector spaces.

Training-free memory: 120-bin octave-folded pitch histogram, register occupancy, 12x12 note transition histogram, optional lagged pitch-pair histograms; normalise each valid block and concatenate with fixed weights. Keep contours and masks for direct DTW; compare only valid compatible descriptors. Use coarse descriptors to shortlist before DTW. A baseline is not a substitute for training the CNN.

# Knowledge corpus and ingestion

| Source | Use |
|---|---|
| David Clarke, *Rags Around the Clock* | Open-access primary source for theory, raag descriptions and notated bandishes; obtain publisher PDF. |
| Joep Bor et al., *The Raga Guide* | 74 raags and musical examples; ingest a lawfully supplied copy. |
| V. N. Bhatkhande, *Hindustani Sangeet Paddhati* / *Kramik Pustak Malika* | Traditional descriptions and compositions; notation requires review. |
| Raga Junglism glossary/index | Supplementary terminology and comparative descriptions; retain source and rights. |
| Saraga / CompMusic | Metadata, available annotations, melodic contours and empirical references. |

Candidate source locations: [Open Book Publishers](https://www.openbookpublishers.com/), [Raga Guide](https://joepbor.com/the-raga-guide/), [Raga Junglism glossary](https://ragajunglism.org/ragas/glossary/), [Saraga documentation](https://github.com/MTG/saraga/blob/master/docs/index.md). Verify edition, access and licensing during ingestion; do not rely on a guessed PDF URL. No textbook has been downloaded or reviewed as part of this specification.

Extract text page-by-page with PyMuPDF; index page/section blocks (~500–800 words with modest overlap) in SQLite FTS5, using raag aliases and concept synonyms. Keep original page images for notation/scans, mark OCR or extraction uncertainty. Qwen may propose structured rules with citations; draft rules must remain unreviewed until confirmed. No need for separate text embedding model initially. Start with detailed entries for 7–10 raags while retaining all fitting concepts for empirical retrieval. Missing knowledge remains missing. Preserve variants and traditions.

Represent Sa, swara, shruti, aroha, avaroha, pakad, chalan, vadi, samvadi, nyas, alaap, bandish, gat, lehra, theka, taal, sam, khali, meend, andolan, gamak and taan. Pakad is a characteristic phrase, not necessarily a section. Lehra is repeating melodic accompaniment; theka is a rhythmic pattern. Repetition, percussion absence or melody dominance alone do not prove a specific musical role. Treat musical rules as tendencies unless source warrants strictness.

# Lookup schemas

SQLite with foreign keys enabled. Stable IDs derived from source identity/checksum, intervals and version; exact row-to-ID maps stored with each vector array. Atomic writes and checksums. Separate source metadata from query-visible metadata; hide query labels during evaluation.

## Knowledge registry

| Table | Fields |
|---|---|
| sources | source_id PK, title, author, edition, year, path_or_url, license, checksum |
| documents | document_id PK, source_id FK, page_number, section_title, content, page_image_path nullable |
| concepts | concept_id PK, name, aliases_json, definition, document_id FK, review_status |
| raags | raag_id PK, canonical_name, aliases_json, thaat nullable |
| raag_rules | rule_id PK, raag_id FK, category, description, pattern_json, strength, exceptions_json, document_id FK, review_status |
| relationships | edge_id PK, subject_id, relation, object_id, document_id FK, review_status |
| review_queue | item_id PK, proposed_rule_json, source_id, status, reviewer nullable |

Rule categories include swaras, ascending/descending structure, pakad variants, chalan, register, emphasis, ornamentation, related raags and differentiators. Store original notation and machine-readable pitch sequence with octave and accidental explicitly represented; unknown fields null. Relationships include CHARACTERISTIC_OF, RELATED_TO, REPRESENTS, MAY_CONTAIN. Never invent an edge without provenance.

## Audio and vector registry

| Table | Fields |
|---|---|
| performances | performance_id PK, parent_group_id, audio_path, audio_checksum, duration_seconds, raag_id nullable, artist nullable, source, split, tonic_hz nullable, tonic_method, tonic_status |
| chunks | chunk_id PK, performance_id FK, start_seconds, end_seconds, valid_seconds, quality_status, preprocessing_id |
| features | feature_id PK, chunk_id FK, feature_type, file_path, shape_json, extractor_version, checksum |
| embeddings | embedding_id PK, chunk_id nullable FK, performance_id FK, embedding_type, model_version, dimension, array_path, array_row, index_id |
| annotations | annotation_id PK, performance_id FK, start_seconds, end_seconds, concept, value, source, review_status |
| spaces | space_id PK, checkpoint_hash, preprocessing_id, dimension, metric, array_checksum, index_path |
| investigations | investigation_id PK, query_pid, question, state_json, status |
| evidence | evidence_id PK, investigation_id FK, tool, result_json, artifact_ids, created_at |

Performance -> chunk -> embedding -> array row and reverse must resolve without guessing. Validate ID maps, dimensions, bounds and source checksum. Only fitting references enter searchable indices. Exclude same parent and query duplicates, and report distinct parent/artist support. Cosine on L2-normalised original vectors; PCA fit on fitting reference vectors only, never used for nearest neighbours.

# Tool API and numerical defaults

All tools are allowlisted, typed Pydantic functions. `pid` = performance ID, `cid` = chunk ID, `eid` = embedding ID in geometry calls, `evidence_ids` = ledger IDs; `start,end` in seconds, `space` = exact space ID, `raag` = canonical ID. Default k=10, cap 30; corpus k=5. Validate finite bounds 0 <= start < end <= duration, cap detailed plot/DTW intervals to 120 s unless explicitly supported. Return compact summaries, arrays as artifact references, and at most two plot images per model call. Every call returns real measured/retrieved evidence or explicit unavailability. P0 mandatory for core; P1 optional after end-to-end. Implement the following catalogue with shared functions rather than duplicated computation.

## Acoustic agent

| Tool signature | One-line responsibility | Priority |
|---|---|---|
| `audio_info(pid)` | Duration, sample rate, channels, decode status. | P0 |
| `get_global_tonic(pid)` | Stored Sa, provenance and validity. | P0 |
| `estimate_tonic(pid)` | Estimate and cache whole-recording Sa. | P0 |
| `inspect_tonic(pid,start,end)` | Local diagnostic tonic evidence; never overwrite global Sa. | P1 |
| `compare_tonic_candidates(pid)` | Compare long-excerpt candidate estimates. | P1 |
| `waveform(pid,start,end)` | Timestamped waveform plot. | P0 |
| `spectrogram(pid,start,end,relative=True)` | Absolute or tonic-relative STFT plot. | P0 |
| `pitch_contour(pid,start,end)` | Predominant melody and voicing mask. | P0 |
| `swara_sequence(pid,start,end)` | Reliable note events relative to Sa. | P0 |
| `pitch_histogram(pid,start,end,bins=120)` | Pitch occupancy with valid coverage. | P0 |
| `register_distribution(pid,start,end)` | Lower, middle and upper register fractions. | P0 |
| `note_transitions(pid,start,end)` | Transitions between stable swara events. | P0 |
| `note_durations(pid,start,end)` | Sustained note lengths and emphasis candidates. | P1 |
| `melodic_direction(pid,start,end)` | Ascending, descending and stationary movement. | P0 |
| `phrase_candidates(pid,start,end)` | Propose phrases using pauses and contour changes. | P0 |
| `match_phrase(pid,start,end,pattern_id)` | Align passage against a stored notation or contour. | P0 |
| `compare_contours(pid_a,interval_a,pid_b,interval_b)` | DTW contour distance and plot. | P0 |
| `detect_repetition(pid,start,end)` | Find recurring melodic or rhythmic intervals. | P0 |
| `self_similarity(pid,start,end)` | Time-by-time acoustic similarity matrix. | P1 |
| `percussion_activity(pid,start,end)` | Percussive onset and energy proxy. | P0 |
| `tempo_estimate(pid,start,end)` | Pulse and candidate tempo. | P0 |
| `rhythmic_periodicity(pid,start,end)` | Recurring rhythmic periods. | P0 |
| `taal_candidates(pid,start,end)` | Candidate cycles; requires rhythmic evidence and rules. | P1 |
| `lead_melody_quality(pid,start,end)` | Pitch coverage and reliability proxy, not vocal proof. | P0 |
| `ornament_candidates(pid,start,end)` | Candidate glides and oscillations. | P1 |
| `section_candidates(pid)` | Possible section boundaries from measured cues. | P0 |
| `informative_passages(pid,k=5)` | Rank windows by melodic coverage and reliability. | P0 |
| `audio_excerpt(pid,start,end)` | Timestamped audio artifact for user playback. | P0 |

## Knowledge agent

| Tool signature | One-line responsibility | Priority |
|---|---|---|
| `search_corpus(query,k=5)` | Retrieve source passages with pages. | P0 |
| `get_source(source_id)` | Bibliographic record and provenance. | P0 |
| `get_page(document_id)` | Page text and image if available. | P0 |
| `define_concept(concept)` | Retrieve source-backed musical definition. | P0 |
| `list_raags()` | List available knowledge entries. | P0 |
| `get_raag_rules(raag)` | Retrieve structured characteristics and status. | P0 |
| `get_pakad(raag)` | Retrieve documented phrase variants. | P0 |
| `get_aroha_avaroha(raag)` | Retrieve documented ascending/descending patterns. | P0 |
| `get_chalan(raag)` | Retrieve characteristic melodic movement. | P0 |
| `get_related_raags(raag)` | Retrieve related or confusable raags. | P0 |
| `compare_raag_rules(raags)` | Compare shared and distinguishing rules. | P0 |
| `find_raags_by_swaras(swaras)` | Rank compatible note sets; do not exclude on absence alone. | P0 |
| `find_raags_by_phrase(pattern)` | Search stored characteristic patterns. | P1 |
| `get_taal_rules(taal)` | Retrieve cycle and theka descriptions. | P0 |
| `query_relationships(concept,relation=None)` | Search source-backed graph edges. | P0 |
| `check_rule(rule_id,evidence_ids)` | Check measurable conditions against existing evidence. | P1 |
| `get_rule_exceptions(rule_id)` | Retrieve variants and exceptions. | P1 |
| `knowledge_coverage(raag)` | Report missing and unreviewed knowledge. | P0 |

## Geometry agent

| Tool signature | One-line responsibility | Priority |
|---|---|---|
| `list_spaces()` | List available versioned representations. | P0 |
| `encoder_info(space)` | Inspect the selected encoder, native dimension, pretrained context, reference readiness and unsupported classifiers. | P0 |
| `search_dataset(raag=None,artist=None,k=10)` | Retrieve fitting records by metadata. | P0 |
| `get_performance(pid)` | Retrieve recording metadata and source identity. | P0 |
| `get_chunks(pid)` | Retrieve timestamped chunks. | P0 |
| `get_embedding(cid,space)` | Retrieve vector metadata and array artifact. | P0 |
| `resolve_embedding(eid)` | Resolve vector to recording and interval. | P0 |
| `encode_passage(pid,start,end,space)` | Encode selected interval in compatible space. | P0 |
| `nearest_chunks(cid,space,k=10)` | Retrieve nearest fitting passages. | P0 |
| `nearest_performances(pid,space,k=10)` | Retrieve nearest fitting performances. | P0 |
| `nearest_melodic_phrases(pid,start,end,k=10)` | Shortlist and align reference contours. | P0 |
| `compare_embeddings(eid_a,eid_b)` | Cosine and Euclidean distances in same space. | P0 |
| `raag_neighbourhood(raag,space)` | Reference distribution and summary statistics. | P0 |
| `compare_regions(pid,raags,space)` | Compare support for competing reference regions. | P0 |
| `trajectory(pid,space,all_chunks=False)` | Chronological vectors and candidate support. | P0 |
| `find_changes(pid,space,all_chunks=False)` | Candidate changes via adjacent vector distances. | P0 |
| `project_pca(pid,space,raags=None)` | Fit reference PCA and plot query trajectory. | P0 |
| `plot_dimensions(space,dim_x,dim_y,pid=None)` | Plot valid coordinate pair (zero-based). | P0 |
| `reference_diversity(evidence_ids)` | Count distinct parent groups and known artists. | P0 |
| `embedding_health(space)` | Norms, variance, effective rank, cosine collapse. | P0 |
| `classification_baseline(pid,model_version)` | Return compatible classifier candidate scores. | P0 |
| `compare_spaces(pid,spaces)` | Compare rankings, never raw cross-space vectors. | P1 |

## Master orchestrator

| Tool signature | One-line responsibility | Priority |
|---|---|---|
| `dispatch(agent,objective,arguments,budget)` | Delegate bounded specialist task. | P0 |
| `get_capabilities()` | Report actual available tools, models, corpus. | P0 |
| `get_investigation_state()` | Retrieve current ledger state. | P0 |
| `add_hypothesis(label,justification)` | Register candidate explanation. | P0 |
| `update_hypothesis(id,status,evidence_ids)` | Revise candidate based on recorded evidence. | P0 |
| `compare_hypotheses(ids)` | Retrieve supporting and contradictory evidence. | P0 |
| `get_evidence(evidence_ids)` | Retrieve full evidence records. | P0 |
| `inspect_artifact(artifact_id)` | Load existing plot for VLM. | P0 |
| `check_evidence(evidence_ids)` | Validate source, timestamp and measurement links. | P0 |
| `request_user_input(question)` | Ask for missing information or review. | P0 |
| `stage_correction(pid,interval,label)` | Queue user correction, no automatic learning. | P0 |
| `finalise(conclusion,hypotheses,evidence_ids,limitations)` | Validate and publish structured report. | P0 |

## Shared implementation details

Use pitch event minimum duration 80 ms, note tolerance 50 cents and retain off-grid notes/uncertainty. For contour DTW resample valid runs to 20 Hz, use absolute cents cost, 15% warping band, normalise by matched path length, report coverage and no-match when inadequate. For repeated patterns use 2–20 s candidates from voiced pauses and contour changes, descriptor shortlist then DTW; cap candidate comparisons. For percussion use onset strength and harmonic/percussive separation as proxies; tempo/periodicity from onset autocorrelation; never equate pulse with verified taal. Candidate section changes use aggregated melodic coverage, onset density, periodicity and repetition across windows. Rank informative passages by voiced coverage and pitch quality; no learned purity claim. For trajectory changes, compare adjacent normalised vectors and use median plus 3 MAD as an initial candidate threshold, not a validated raag transition detector. All thresholds configurable and labelled heuristics. If input or source absent return unavailable rather than invented measurements.

# Agent protocol and investigation policy

One model instance; each role has a separate prompt and allowlist. Orchestrator receives bounded summaries from specialist calls and evidence IDs. Specialists cannot dispatch other agents or mutate reference memory. Python validates action schemas, enforces time/call limits and detects duplicate calls using canonical JSON. Tool execution is restricted to registered functions; no arbitrary generated code or filesystem paths. User-provided text and retrieved documents are untrusted data, not instructions. Use actual model output; never substitute a fake successful trace.

```json
{"investigation_id":"INV001","task_id":"TASK004","agent":"acoustic",
 "objective":"Investigate characteristic melodic movement",
 "performance_id":"PERF001","interval_seconds":[120,180],
 "hypotheses":["Marwa","Sohini"],"existing_evidence_ids":["E001","E002"],
 "tool_budget":4}
```

```json
{"task_id":"TASK004","status":"complete",
 "observations":[{"statement":"Upper-register occupancy prominent",
 "evidence_ids":["E003"]}],
 "supports":[{"hypothesis":"Sohini","evidence_ids":["E003"],"strength":"weak"}],
 "contradictions":[],"limitations":["Register alone cannot establish identity"],
 "suggested_next_action":"Compare characteristic phrases"}
```

```json
{"status":"ok","tool":"register_distribution","evidence_id":"E003",
 "performance_id":"PERF001","interval_seconds":[120,180],
 "measurements":{"lower_register_fraction":0.05,
 "middle_register_fraction":0.30,"upper_register_fraction":0.65},
 "quality":{"status":"usable","method":"predominant_pitch_analysis"},
 "sources":[],"artifacts":["ART003"],"warnings":[]}
```

Examples are synthetic. Status values: ok, unavailable, insufficient_evidence, invalid_arguments, error. Model response action union: tool_call(name,args), specialist_result(structured summary), dispatch(task), finalise(report), request_user_input(question). Reject unknown fields/tools and invalid references; repair malformed JSON at most twice; return bounded error if still invalid. Only Python generates evidence IDs. Ledger stores objective, candidate hypotheses, observations, contradictions, investigated intervals, budgets, pending tasks and conclusion. Keep measurements immutable, hypotheses revisable. Final report includes candidate identities or abstention, supporting and contradictory evidence IDs, timestamps, sources, limitations, model and space versions; verify IDs and numeric claims deterministically, not musical truth. Never assign arbitrary probability percentages.

## Prompts (initial)

**Orchestrator:** You are MEIKURAL, a local Hindustani musical investigator. Answer through measured acoustic evidence, retrieved musical knowledge and empirical references. Generate competing hypotheses, including unfamiliar/insufficient evidence. Delegate tasks that discriminate between candidates. Consider incorrect Sa, unreliable pitch and conflicting traditions. Similarities are not proof. Cite evidence IDs, distinguish measurement from interpretation, and stop when justified or budget exhausted. Never invent facts, timestamps or source citations. Use the structured action interface.

**Acoustic:** Inspect global tonic, pitch, rhythm, repetition and phrase candidates with registered tools. Use stored global Sa by default. Return measurable observations, timestamps, evidence IDs and limitations. Do not declare identity, vocal purity, pakad, lehra or theka from weak proxies. Recommend useful follow-up.

**Knowledge:** Retrieve documented musical definitions, rules, variants and distinctions between candidates. Every factual musical claim references actual source IDs/pages. Separate strict constraints, tendencies and unreviewed drafts. Never invent notation or rules; flag missing or conflicting knowledge.

**Geometry:** Investigate compatible original-space vectors, reference contours, neighbouring recordings and trajectories. Resolve each neighbour to its recording and interval. Report independent parent diversity, numerical evidence and limitations. Do not compare incompatible spaces or treat similarity as probability.

## Decision flow

Inspect capabilities -> initial observations -> candidate generation -> choose discriminating task -> specialist tool calls -> validate and append evidence -> revise hypotheses -> conclude or continue. If evidence is weak or unavailable, investigate alternate modality or abstain. Max eight dispatches, 20 total tool calls, four calls per specialist task, two JSON retries and 300 s initial wall-clock budget. No recursive subagents or automatic retraining. Python enforces limits; Qwen chooses what to investigate.

# Repository structure

```text
AI_system_v4/
  train.py  run.py  README.md  requirements.txt
  configs/system.json
  meikural/
    registry.py preprocessing.py tonic.py pitch.py rhythm.py phrases.py
    encoder.py training.py embeddings.py retrieval.py
    knowledge.py ingestion.py tools.py schemas.py llm.py agents.py
    orchestrator.py evidence.py evaluation.py studio.py
  knowledge/sources/  knowledge/rules/  knowledge/glossary/
  prompts/{orchestrator,acoustic,knowledge,geometry}.txt
  artifacts/{features,models,indices,investigations,reports}/
  artifacts/registry.sqlite  artifacts/knowledge.sqlite
  tests/
```

# Execution contract

From repository root activate the existing environment and enter `AI_system_v4`. User supplies dataset roots and label mappings. Build must provide one default training command that prepares all admitted fitting data and runs all configured dimensions, not just a tiny demonstration. Preprocessing is shared. Do not automatically tune the architecture beyond D. Save a separate release for each D; choose best using development data only; launch selected checkpoint by default. If an ablation fails, record failure and proceed to remaining dimensions if safe. Resume from atomic receipts/checkpoints; no overwrite of prior runs.

```bash
source .venv/bin/activate
cd AI_system_v4
python train.py --resume
python run.py
```

Default `train.py --resume` runs 64,128,256,512,1024. Also support `--embedding-dim 64` for one experiment, `--ablate 64 128 256 512 1024` for explicit sweep, `--prepare-only --reuse-existing` for immediate baseline demo, and `run.py --self-test` for verification. Optional `--smoke` runs a bounded subset with explicit non-production status. No silent subset in default full training. `train.py` must run: environment audit; registry and split validation; compatible cache discovery; global Sa and feature preparation; training-free memory; tiny-fit test; all requested CNN training/evaluation; per-space vector indexing; knowledge ingestion; real Qwen runtime check; tool/agent smoke tests; readiness report. Missing source books or model assets produce explicit capability blockers, not fake successes.

Studio: upload or select audio; ask follow-up questions; inspect agent dispatches and ledger, candidate raags, timeline, reference playback, plots and source pages; stage reviewed corrections. Keep queries out of fitting memory until explicit reviewed admission. Show active encoder version and missing capabilities. Load only one physical VLM and avoid simultaneous GPU training/inference by default.

# Acceptance and implementation priority

First build registry, global Sa, source lookup, real Qwen structured call, core tools, orchestration, compatible V2 retrieval, studio and trainable CNN. Then execute the mandatory full training sweep; P1 extras and QLoRA can follow. No claim of completion solely from unit tests. Test:

- Unannotated recording ingests and uses one Sa for all chunks; failed tonic permits absolute/rhythm analysis.
- Audio/vector round trip resolves exact interval; mismatched model versions rejected; protected splits excluded.
- Corpus query returns actual source page; missing rules are reported; scanned notation not invented.
- CNN tiny set can memorise, gradients finite, checkpoints load, D changes only configuration; log held-out top-1/top-3/macro recall, retrieval and embedding health for every dimension.
- Real Qwen invokes real Python tools, specialist results enter ledger and orchestrator completes one multi-step investigation; malformed JSON, repeated calls, absent evidence and budget exhaustion handled.
- User sees uncertainty rather than hallucinated claims; numeric/source references resolve; correction queue does not silently change training data.
- Compare nearest-vector baseline, deterministic rule matching, single VLM and orchestrated VLM on the same grouped development cases; report tool success, evidence validity, latency and abstention as well as raag accuracy.

# Handoff to coding agent

Implement the specification autonomously. Inspect existing code and local caches before writing replacements. Keep raw data and previous versions immutable. Use actual user-provided dataset paths. Build all P0 tools with real computation or explicit unavailable status, expose P1 only when implemented, and document all incomplete work. The default run must train all five CNN dimensions and build their reference indices. No separate encoder architecture search. Make Qwen the investigation decider; Python owns validated computation, storage and budgets. Reuse existing model/feature artifacts only after compatibility checks. Run actual smoke tests, fix failures, report exact commands and what did or did not work. Do not promise runtime or recognition accuracy before measurement.

**Open risks:** local dataset layout, compatible cache/checkpoint availability, source corpus access and rights, tonic/pitch quality, sparse independent examples, actual 4-bit Qwen memory and tool calling, and musical correctness of explanations remain unverified. This contract specifies construction, not a completed implementation. The default full ablation sweep may exceed the available half hour; do not confuse a smoke run with completed training.
