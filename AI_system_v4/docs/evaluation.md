# Development evaluation

Complete the selected encoder's reference index and selection-query preparation before evaluation. For CultureMERT/MuQ this is the corresponding `scripts/encode_<encoder>.sh` job. Both jobs were subsequently completed by the user:1,450 fitting references and136 separate selection assets per encoder. Encoder heads/weights were not fitted by those frozen extraction jobs.

Release Qwen's GPU memory in Studio before running the evaluator. Start with one case, or run the complete selection-case comparison explicitly:

```bash
.venv/bin/python3 AI_system_v4/evaluate.py --limit 1 --space culturemert
.venv/bin/python3 AI_system_v4/evaluate.py --limit 1 --space muq

# Longer comparisons; run one command at a time.
.venv/bin/python3 AI_system_v4/evaluate.py --all --space culturemert
.venv/bin/python3 AI_system_v4/evaluate.py --all --space muq
```

This evaluates one fixed available recording per selection parent (28 cases in the current full selection comparison), not complete aggregated parents or blind tests. The evaluator includes the selected-space nearest neighbour, melodic control, compatible classifier, reviewed-rule baseline, historical V2 control, single-VLM report and orchestrated VLM. Some controls are legitimately unavailable: frozen native encoders have no supervised classifier head and no reviewed rule catalogue was supplied. Their unavailable states are distinct from execution/schema errors.

The final terminal line prints **Saved report:** with the actual result directory. The directory contains per-case results and `report.json`. Existing completed cases are reused only under the same evaluation identity. Reports now bind `controls_v2`, evaluation/orchestration/LLM/tool source files, all role prompts, config, selected space, case roster, knowledge-store hash and feature/space identities. Changed code/prompts create a separate directory; historical failed runs are preserved. A `--limit 1` run and a full-case run have different rosters/identities.

## Recovery from the first native checks

The original single-VLM output placed `insufficient_evidence` in `type`, which must instead be `finalise`; the status belongs in `status`. The baseline previously rejected that response without repair. It now supplies the exact Final schema/example and requests up to eight genuine model corrections under the current shared repair budget. Raw attempts and errors are retained; the code never rewrites a malformed response into a fake valid one. Evidence-ID and numeric verification remain required. Historical recovery reports below used the then-current two-repair allowance.

A later Studio run exhausted repairs because the verifier rejected measured `80% voiced proxy coverage`. The shared verifier now checks this narrow percentage against the cited successful pitch contour and its rounding precision; identity-confidence percentages remain blocked. All three original final actions passed offline replay after the fix; this is not a new model/audio evaluation. See [measurement_budget_fix_002.json](measurement_budget_fix_002.json). Source/prompt/config changes create a new evaluation identity while completed encoder features/indexes remain reusable.

Batch orchestration previously allowed interactive questions and stopped with `needs_user`. Evaluation now runs with `allow_user_input=False`: user-input tools are omitted from the role schema and attempted Ask actions are rejected with corrective feedback. It must produce a final evidence-backed answer or an explicit failed/exhausted report, not request a preferred raag. The Orchestrator API retains optional scope clarification. Studio's one-click action also uses noninteractive completion because its UI cannot resume a confirmation dialogue; see [the demo guide](demo.md). The evaluation task explicitly asks for retrieval in the selected encoder before other evidence; textbook example recordings are not evidence that the query has the same raag.

Corrected actual one-case checks for both encoders completed with single-VLM `ok`, orchestrator `complete`, valid final citations and successful selected-encoder retrieval. The LLMs returned `insufficient_evidence`; no correct identity was established. Native nearest-neighbour top1 remained0/1 on this same exposed case. These are repaired execution checks, not improved accuracy or sufficient evidence for overall recognition claims. Exact results: [evaluation_recovery_002.json](evaluation_recovery_002.json).

The Transformers message about ignored sampling flags accompanies deterministic generation and was not the cause of these failures. Missing rules and missing native heads remain explicit unavailable results. The free-text/numeric verifier still does not establish musical truth or full semantic entailment. Full selection and external/blind recognition remain separate evaluations.
