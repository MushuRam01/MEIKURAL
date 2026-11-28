# Runtime, interfaces and resource plan

## Deployment shape

![Deployment](../diagrams/06_runtime.svg)

Start as a local research Studio: API/UI at `127.0.0.1:8767`, separate local LLM endpoint at `127.0.0.1:8768`, one durable job worker and GPU task scheduling. These are reserved design choices, not running services. Keep earlier ports 8765/8766 untouched. Root CUDA Torch remains installed; isolate new LLM serving requirements in their own environment/container. Do not claim compatible package locks until implementation smoke tests resolve and freeze them.

Use a Python service with the existing Flask/UI pattern, SQLite transactions, static HTML/CSS/JS, exact NumPy/PyTorch vector search and content-addressed files. Reuse existing utilities through their documented interfaces with pinned source hashes, not edits to frozen modules. Use no distributed queue/vector database initially. Multiple GPU workers, Postgres or ANN are later changes requiring profiling, locking and numerical/retrieval regression checks.

## Planning compute envelope

The user states ample compute. The following is a provisioning estimate, **not detected or benchmarked hardware**.

| Workload | Planning envelope | Basis and limits |
|---|---|---|
| Extraction/cache build | 1–2 GPUs with 24–80 GiB each, 16 CPU workers, 128–256 GiB RAM | Profile both encoder and melody CPU costs; no throughput promise |
| Three-seed custom training | Up to 3 GPUs of 24–80 GiB; fourth for adapters/cross-fit work | Sequential operation remains valid; activation memory depends on context/microbatch |
| Coordinator BF16 | One 80-GiB GPU, bounded concurrency; two-way tensor parallel if runtime overhead requires | Approximately 61.03 GiB Qwen weight payload before cache/overhead; actual runtime must be measured |
| BF16 acoustic inference | A separate 24-GiB GPU target plus CPU melody/rhythm | Can share workers sequentially; require independent workload profiling |
| Storage | 2 TiB NVMe planning allowance and immutable backup | Keep raw data in place, avoid duplicate waveforms; enforce per-protocol quotas |

Reference planning machine: four 80-GiB GPUs, 256 GiB RAM, 2 TiB NVMe. This is ample for controlled experiments; it is not a request to purchase or provision hardware. A 12-GiB local GPU can run smaller/quantised/sequential profiles after benchmarking, but that is a distinct deployment profile and cannot inherit BF16 calibration without checks.

The 32,762,123,264-parameter coordinator requires `2*P/2^30 ≈ 61.03 GiB` for BF16 weights. Its pinned config has 64 layers, eight KV heads and 128 head dimension: BF16 KV cache is `2*64*8*128*2 = 262,144 bytes/token`, about 4 GiB at 16,384 tokens for one active sequence. Activations, kernels, runtime reservations and concurrent requests add overhead. This is arithmetic, not a measured service fit. [Pinned Qwen configuration](https://huggingface.co/Qwen/Qwen3-32B/blob/9216db5781bf21249d130ec9da846c4624c16137/config.json).

One custom ensemble member has 18,648,046 parameters: BF16 weights about 35.6 MiB; mixed-precision AdamW parameter/gradient/master/moment state is roughly 16 bytes/parameter, about 284.5 MiB before activations. Optional 131,072 adapters are small; the backbone and sequence activations dominate. Checkpoint training states remain separate from portable inference releases.

Raw 25-Hz, 1,024-D FP16 acoustic frames occupy about 175.8 MiB/hour before compression; 32-channel 100-Hz FP32 melody inputs about 43.9 MiB/hour; 128-channel 100-Hz FP16 rhythm about 87.9 MiB/hour. Nonoverlapping frame storage is about 307.6 MiB/hour for those three arrays, excluding metadata/contours and any context-overlap embeddings. If two overlapping context states are retained per frame, acoustic cache can roughly double. Specify whether a protocol stores contextual overlaps or fixed stitched frames; do not reuse one as the other. Cache reuse is allowed only for matching actual extraction dependencies, precision, frontend and padding rules.

## Persistent layout

Future ignored `AI_system_v3/artifacts/` layout:

```text
registry/<snapshot>/         source records, roles, aliases, rights, protection components
annotations/<version>/     reviewed and silver annotations, provenance and task masks
features/<protocol>/<sha>/  compact frame/contour payloads, masks and receipts
experiments/<run>/          frozen settings, source/package snapshots, training history
releases/<id>/              weights, ontology, scaler, calibration, policy and memory manifests
indexes/<release>/          exact vectors, row/protection identities and completeness marker
discovery/<version>/        eligible group embeddings, graph, memberships and reviews
analyses/<scope>/<id>/      immutable result, evidence, plots, tool actions and errors
uploads/<id>/               original user upload under generated ID; retention policy
feedback/ledger.sqlite      opt-in, staging, approval, consolidation and withdrawal events
jobs/                      queue, lease/heartbeat and progress records
```

User audio is not placed into training automatically. Every store's access is checked against immutable role/protection metadata. A result ID includes input checksum, release, feature protocol, analysis/tool policy, ontology and schema version. Atomic writes use temporary file + fsync/rename and complete markers. One writer per content key; workers lease jobs and release keys on failure. Partial indexes are not activated. Disk reserves default to 20 GiB with per-job and protocol quotas.

The release bundle binds backbone/code revision and payload hashes, custom weights, feature/projection protocol, class/alias/ontology versions, fit-source snapshot, calibration roles/statistics, novelty detector, thresholds, memory rows/vectors, theory snapshot, prompt/tool policy, LLM revision/runtime profile, package lock and complete evaluation receipts. Bundle activation changes a single atomic pointer. A request pins one release for its entire lifetime; model updates cannot mix evidence versions mid-request.

## API proposal

| Endpoint | Purpose | Mutation rule |
|---|---|---|
| `POST /api/analyses` | Upload or approved local asset ID → job | Token, size/quota and source checks |
| `GET /api/jobs/<id>` | Progress, terminal failure or result ID | Read-only, authorised scope |
| `POST /api/jobs/<id>/cancel` | Cancel bounded work | Owner/token; no active-release changes |
| `GET /api/analyses/<id>` | Typed result, evidence references and availability | Evaluation truth excluded from prediction scope |
| `POST /api/analyses/<id>/questions` | Bounded LLM question/tool interaction | Read-only tools; immutable derived trace |
| `GET /api/audio/<asset_id>` | Allowed byte-range playback | No arbitrary path/SSRF; enforce source access |
| `GET /api/discovery/groups` | Eligible provisional groups | No protected/evaluation membership exposure |
| `POST /api/reviews` | Stage label/section/role/Sa/group correction | Explicit opt-in and reviewer; scope-specific validation |
| `POST /api/consolidations` | Start candidate fitting | Explicit consolidation scope, authorisation and base-release guard |
| `POST /api/releases/<id>/activate` | Atomic candidate activation | Passed gates, no drift/withdrawn evidence, explicit user approval |
| `POST /api/releases/<id>/rollback` | Restore eligible release | Explicit authorisation and withdrawal checks |
| `POST /api/reviews/<id>/withdraw` | Withdraw staged/learned evidence | Mark affected releases; clean retraining/rollback required |

Use idempotency keys for all mutations, per-process/local token initially, loopback Host checks, strict JSON and interval validation, generated filenames, escaped display, upload size 2,048 MiB, queue depth eight and surfaced failures. Future remote/multiuser service needs authentication, transport encryption, per-user isolation and a rights/privacy review; it is not obtained by binding Flask to a public address.

## Schema and semantic invariants

The proposed [analysis schema](../schemas/analysis.schema.json), [tool-result schema](../schemas/tool_result.schema.json) and [synthetic example](../examples/analysis.synthetic.json) define interface shape. JSON Schema cannot establish musical correctness or source eligibility. Runtime also checks:

- Every interval lies in decoded real duration, with no fabricated continuity across clips.
- Every evidence ID resolves within the request's scope and pinned release.
- Every ranking label is in the release registry; sparse/provisional concepts are explicit.
- `accepted_identity` is non-null only for `supported_known` and a passing decision receipt.
- Every LLM claim's evidence IDs, quantities and named semantics are supported; no acceptance override.
- A protected/nonlearning asset cannot become a reference, novelty-training example, discovery-memory row or training trace.
- Model/embedding changes cannot join old vectors without a rebuild and recalibration.

## Fault handling and observability

Persist job states `queued → running → complete/failed/cancelled`; a heartbeat lease makes crashes resumable without simultaneous writers. Content/protocol verified chunks can be reused after a crash; complete markers bind the exact roster and feature coverage. Report decode/window failures rather than silently omitting hard examples. LLM failure leaves deterministic musical evidence available. Missing melody may allow acoustic/rhythm descriptions, but recognition follows its validated missing-modality policy.

Record per-stage duration, usable coverage, cache hits, model/source identities, tool budget, validation failures and peak RAM/VRAM where measured. User-facing output explains evidence availability; detailed traces stay in local diagnostics. No credentials, `.env` content or raw private audio enter logs or Git. User cancellation stops pending tools, releases job resources and never triggers consolidation.
