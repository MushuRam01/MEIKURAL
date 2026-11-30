# Quick Studio demo

No full evaluation, retraining or reference re-encoding is needed for this demo. The prepared workstation already has the models and indexes.

Open the prepared20-second development recording with MuQ selected:

**[Open the Studio demo](http://127.0.0.1:8769/?encoder=muq&recording=hf-00ac0a4488dc955f17436c3f)**

If Studio is not running:

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
.venv/bin/python3 AI_system_v4/run.py
```

1. Click **Find reference matches**. The encoder returns actual fitting-reference labels and comparative cosine similarities without waiting for Qwen.
2. Optionally check **Full coverage** for an enforced window scan and start/middle/end acoustic evidence; leave it unchecked for Qwen to choose its tools. Click **Investigate with Qwen** with the default question. The current default requests geometry, acoustic and knowledge assessments, reuses existing coverage evidence and asks for a concise report with cited sources and limitations.
3. Scroll to **Evidence, plots & references** to inspect plots, measurements and reference audio. Expand **Dispatch trace and raw report** to show the actual tool calls and download the ledger.
4. For a manual plot, expand **Inspect a measured passage**, use Start0 /End20 and click **Waveform**, **STFT** or **Pitch**.

For your own recording, choose/upload it, select an encoder and click **Prepare audio + selected encoder** first. The prepared demonstration link does not upload, label, learn from or admit an evaluation recording into references. URL parameters only select existing valid UI choices; they cannot supply filesystem paths or arbitrary encoder names.

If an older run stopped with **Model action repair budget exhausted** after reporting voiced-proxy coverage, restart Studio to load the measured-percentage validator fix and rerun the question. The repair allowance is eight; the current investigation has no overall time limit. See [the budget and recovery details](encoder_training.md#studio-budget-applied). Restarting does not require re-encoding the recording.

## What the prototype demonstrates

- Selectable, real pretrained embeddings and fitting-only neighbour retrieval.
- Readable reference-match lists, measured plots, playback and provenance.
- Local Qwen tool dispatch and a completed one-shot investigation.
- Human-only staged corrections; autonomous LLM agents cannot write feedback.

Studio's one-click action does not open an unresumable confirmation dialogue. Ordinary acoustic measurements are bound to the selected query recording. Explicit contour-comparison tools retain their separate query/reference arguments. Specialist summaries are kept short to avoid malformed truncated JSON. None of these changes alter encoder weights or reference caches.

## Bounded verification

One query audio was used throughout the demo repairs: `hf-00ac0a4488dc955f17436c3f` (20seconds). Earlier failed attempts were retained. They exposed an autonomous staged correction (withdrawn without learning), a too-long specialist summary and an acoustic plot of a neighbour rather than the selected query. The final corrected browser run completed in32.247seconds using MuQ retrieval plus waveform/spectrogram on the actual query. It rendered five direct reference matches and a measured image, returned partial-content206 audio data, and passed desktop/mobile checks with no runtime exceptions or horizontal overflow. Eight focused recovery/HTTP/read-only/scope tests passed in5.61seconds; no full audio evaluation was run. See [demo_checks.json](demo_checks.json).

The final identity status was **insufficient_evidence**. Successful tool execution/citations do not establish musical correctness or accurate raag recognition. Present the demo as an evidence-investigation prototype with tentative reference matches.

See [Full coverage](full_coverage.md) for the actual scope of the scan, acoustic sampling, failed-tool reporting and unlimited investigation behavior. A finished background job is not necessarily a successful investigation; Studio now displays the returned investigation state.

The earlier32.247-second browser run below used the old small demonstration question. It does not validate a fresh Qwen run with the new three-specialist default. Restart Studio and refresh the browser to load the new default; current context/output limits remain8,192/1,536 tokens, with16 tool calls per specialist task and8 repairs.
