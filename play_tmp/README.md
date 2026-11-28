# What MEIKURAL is being built to do

**Current running prototype:** [system_demo.md](system_demo.md) and [AI_system/README.md](../AI_system/README.md). Experimental end-to-end implementation, actual supervised results and controlled-learning tests are recorded there.

**Latest from-scratch system design:** [target_ai_system.md](target_ai_system.md), with a clean diagram and links to the complete architecture and measured readiness audit. Earlier HTML/PDF explainers below remain historical foundation snapshots.

Open **[index.html](index.html)** in a browser. It works offline and includes the architecture diagram, five interactive hypothetical scenarios, implementation status and the learning loop. The standalone diagram is **[architecture.svg](architecture.svg)**.

From the repository root on this Linux machine:

```bash
xdg-open play_tmp/index.html
```

## The goal

We are building an **open-set raag evidence system with human-directed learning**. Given raw audio, it should decide what the evidence supports: a known raag, competing hypotheses, local influence, mixed or changing sections, unknown, or insufficient audio.

Your Bollywood example is central. A song may borrow a melodic phrase, use shared note material, change its behaviour between sections, or sit outside our reference coverage. We should still be able to describe reliable observations and show related passages without forcing a whole-song label.

The desired answer includes:

- **What:** the supported interpretation and alternatives, including unknown.
- **Where:** the exact input intervals supporting or weakening it.
- **Why:** measured musical features, validated phrase matches and retrieved references.
- **How reliable:** extraction quality, calibrated decision evidence and missing information.
- **What would help:** a targeted review question when another label or interval could improve the result.

## How audio becomes evidence

1. **Prepare the waveform.** Preserve real time, duration and validity while decoding, averaging channels and resampling. Windowing organises computation; it does not turn each overlapping window into an independent performance.
2. **Extract pretrained features.** The frozen MERT encoder provides summaries for retrieval and ordered sequences for development. These are useful numerical descriptions to evaluate, not already-named notes or musical rules.
3. **Measure melody in parallel.** Estimate Sa, predominant pitch, voicing and confidence. Preserve absolute pitch, relative pitch and register. Start with recording-level tonic, but film-song tuning changes must be detected or flagged; independently retuning every phrase to fit a candidate would conceal relevant musical evidence. Segment-specific tuning is a future experiment requiring validation.
4. **Find explicit musical features.** Measure pitch movement, dwell/rest behaviour, register and recurring contours. Phrase matching and named-feature detection require annotated references, well-defined tests and curated musical descriptions. Retain fine-resolution pitch: one-second encoder pooling alone can hide ornaments.
5. **Retrieve and compare.** Compare with approved learning passages from independent performances. Use concept distributions and a small temporal model to evaluate resemblance and ordered development. Test whether the model follows raag rather than performer or recording quality.
6. **Decide with abstention.** Calibrate on separate validation data. A nearby example is not sufficient proof of a raag. A poor fit can mean unfamiliar music, insufficient reference coverage or extraction failure; these explanations must be distinguished where evidence permits.
7. **Explain from evidence.** A local interface plays the passages and displays measurements. An optional LLM explains that typed evidence and sourced musical knowledge. It must not invent the musical explanation.

## Unknown can still have useful evidence

These are separate questions:

1. Did we reliably observe a particular behaviour?
2. Is it associated with one or several trusted raag references?
3. Does the total evidence justify assigning this recording or interval to a raag?

The first two can be supported while the third remains unknown. Conversely, an unknown result caused by unreliable melody extraction may justify no named feature claims at all.

An illustrative answer could be:

> No known raag is sufficiently supported. A recurring contour resembles reference passages from Raag A and Raag B. The evidence does not establish the features needed to distinguish them.

This is **target behaviour, not a result from analysed music**. A feature shared by two raags is shared evidence, not a unique identifying signature. Failure to detect a pattern does not prove it is absent. Naming a pakad requires a validated detector or trusted matching annotation; an embedding distance cannot provide that label on its own.

We therefore need a **curated musical-knowledge library and validated feature/phrase comparison**, in addition to pretrained embeddings. That capability is planned, not implemented.

## Learning with your control

Active learning chooses useful, diverse and uncertain examples for you to review. Continual learning incorporates authorised evidence without silently damaging older knowledge. The loop is:

**Analyse → select a useful question → human review → staged event → authorisation → update memory/small models → regression evaluation → publish a new version or retain the previous version.**

Feedback can be unsure. Predictions are not automatically trusted labels. A new concept needs verified evidence. Encoder adaptation comes later and receives a new feature namespace and regression checks. Protected evaluations stay outside learning unless a versioned role change explicitly promotes them; they then cease to be independent tests for subsequent versions.

## Current reality

The implemented foundation includes the two-source dataset view, finalised metadata rules and explicit experiment splits, 12,474 sample-exact windows, the pinned encoder adapter, a resumable cache and exact grouped retrieval. The current suite has 36 passing tests. The authorised corrected full run has 9,138 eligible development windows, complete training-only indexes and 2,567 external windows. Both indexes achieved 4/20 handpicked top-1 predictions; this remains a weak baseline, not a reliable raag inference product.

Exact retrieval now has full extraction/indexing and measured internal/handpicked validation; see [the completed run](../AI_system/architechture/14_full_retrieval_results.md). Melody extraction, musical-feature detection, temporal inference, calibrated rejection, the language interface and active/continual learning remain to be implemented and evaluated. The strict Saraga split has only one known-concept test recording; combined-data evaluation is not artist-disjoint because added-source performers are unknown.

Machine learning is part of AI. The distinction to assess is the demonstrated capability: generalisation, evidence quality, abstention and measured improvement under controlled feedback. Neither a polished diagram nor an LLM wrapper proves musical understanding.

## Verification of this explainer

Rendered and visually inspected in headless Chrome at desktop and mobile widths. All five scenario buttons, selected-state accessibility, local SVG loading and absence of page-level external resources were checked. The examples are explicitly hypothetical. The scenario text remains hypothetical. Actual implementation checks are recorded separately below; they do not turn the examples into analysed-song results. No new runtime dependencies were installed for the retrieval block.

## Mathematical walkthrough

[tmp.tex](tmp.tex) walks through the implemented mathematics, then the proposed immediate retrieval baseline and subsequent melody/musical-feature branch. It is a plain temporary LaTeX note.

## Running implementation records

[running_record.md](running_record.md) and [records/retrieval_verification.json](records/retrieval_verification.json) preserve bounded-check history and the completed full run; [full_retrieval_run.json](records/full_retrieval_run.json) contains its exact measured results. Complete commands and metric definitions are in [the retrieval guide](../AI_system/docs/retrieval.md).

## Proposed full run

[full_run_plan.md](full_run_plan.md) is the review plan for development extraction, reference fitting and protected handpicked full-performance validation. It labels existing commands versus required new adapter commands; execution completed using a corrected version-2 artist/external protection overlay.

The temporary math PDF/TeX remains the earlier implementation snapshot; use the running record and full-run report for current execution results and corrected split support.
