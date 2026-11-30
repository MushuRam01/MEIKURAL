# Full coverage in Studio

Restart Studio after updating Python code, refresh the browser, prepare your recording with the selected encoder, and optionally check **Full coverage** before **Investigate with Qwen**. The checkbox defaults off.

With it **off**, Qwen chooses its tools and passages from your question. There is no enforced whole-recording analysis. The manual Start/End controls still apply only to their manual tool buttons.

With it **on**, Python collects real evidence before the first Qwen call:

1. Whole-recording nearest references in the selected space.
2. A chronological trajectory through **every prepared window**, without the normal 200-window sampling cap. The trajectory includes per-window reference candidates and heuristic change points. Invalid/unavailable windows are recorded, not treated as measured.
3. Waveform, pitch contour and absolute STFT for 30-second passages at the start, middle and end. Shorter recordings use shorter/deduplicated passages. No supplied tonic annotation or evaluation label is introduced.
4. A deterministic coverage record with total/successful windows, interval-union coverage and gaps, successful acoustic tool names, exact passage times, measured pitch summaries, and real evidence IDs. This record is supplied to Qwen on every turn and displayed independently of its prose. Complete means all planned collection succeeded; it does not certify correct raag recognition.

Detailed acoustics sample three passages; they do **not** cover every second of a long recording. Embedding coverage and acoustic coverage are reported separately. All underlying evidence remains in the downloadable ledger even when context excerpts are shortened. Qwen can request more evidence through its existing tools. It is explicitly instructed to reuse precollected evidence, acknowledge gaps, distinguish absent heads from available indexes, and avoid interpreting an image ID or an initial array preview as an inspected plot.

There is now **no fixed overall wall-clock deadline, tool-count limit or dispatch-count limit** (`null` in `configs/system.json`). Per-action output/context bounds, sixteen calls per specialist task, eight correction attempts, duplicate-call/task refusal, source checks and read-only permissions remain. Invalid actions can still terminate an investigation; unlimited time does not force a successful answer. Stop Studio with Ctrl+C to interrupt a run; no new cancellation UI was added. New investigations read the current config. Finite explicit limits remain supported.

Long recordings can take time, especially CNN passage extraction. Native encoder features already prepared for the query are reused through their existing checked caches. This change does not fit models, admit query audio into references, apply feedback, rebuild indexes or change numerical encoder protocols. The selected encoder must be prepared and its reference index available; missing evidence is reported as partial/unavailable.

The job badge now shows the actual investigation state after a background job finishes, so `unavailable_or_budget_exhausted` is not labelled `complete` merely because the HTTP job returned.

Verification is synthetic/CPU and HTTP wiring, not a new musical benchmark or a real long-audio/Qwen success claim. See `full_coverage_checks.json` for exact checks. Historical failed ledgers and previous fixed-budget receipts are preserved.

The current default question requests focused geometry, acoustic and knowledge assessments and searches both textbooks and registered local web text. It reuses Full coverage results. This instruction does not add an enforced role-completion gate or change specialist citation validation; repeated invalid actions can still exhaust repairs. Studio and CLI share prompts/default_question.txt. Restart Studio and refresh the browser to load the new default.
