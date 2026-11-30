# Individual encoder training and Studio budgets

D64 is already trained/indexed under `meikural_v4_002`; its best saved development top1 is 1/28 after six epochs/early stopping. All 1,586 required fitting/selection assets are prepared. The four other dimensions can be trained independently using the same 1,450 fit assets / 332 parents / 61 concepts and unchanged numeric recipe. More dimensions do not promise better recognition.

Before training, wait for any Studio job to finish and click **Release Qwen GPU memory**, or stop Studio. Run **one script at a time**, inspect its result, then choose the next:

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
bash AI_system_v4/scripts/train_d128.sh
bash AI_system_v4/scripts/train_d256.sh
bash AI_system_v4/scripts/train_d512.sh
bash AI_system_v4/scripts/train_d1024.sh
```

Each script runs only its named encoder. It reuses existing features, checks required source/feature integrity and concept coverage, runs a local tiny-fit gate, fits/resumes that dimension, evaluates grouped selection and builds its fitting-only index. The real trainer still refuses missing/corrupt inputs. No audio preparation, other-dimension fitting, local-VLM generation or comparative controls are launched by these scripts. An already-completed matching model/index is verified and reused. Do not alter the numeric recipe to rerun under this same version.

| Output | Location |
| --- | --- |
| stdout and stderr, unique timestamp per invocation | `AI_system_v4/artifacts/logs/D128/*.log` (or D256/D512/D1024) |
| Own campaign journal, environment, tiny-fit check, sweep and readiness | `AI_system_v4/artifacts/campaign/meikural_v4_002/D128/` |
| Own checkpoints, optimizer resume state, history, metrics and reference index | `AI_system_v4/artifacts/models/meikural_v4_002/D128/` |

Failed commands return a nonzero shell exit status even with log capture. Fix the cause and rerun the same script; complete epochs resume from atomic checkpoints. One failed dimension does not overwrite another dimension's journal or weights. Existing GPU locks refuse simultaneous fitting/investigation GPU ownership. The historical completed D64 campaign journal at `campaign/meikural_v4_002/` remains intact. The normal selection policy may change `active.json` to a better completed encoder; D64 stays selectable with its original checkpoint/index.

## Studio budget applied

`configs/system.json` now contains:

| Setting | Value |
| --- | --- |
| Investigation wall time | Unlimited (`null`) |
| Maximum specialist dispatches | Unlimited (`null`) |
| Maximum total tool calls | Unlimited (`null`) |
| Calls per specialist task | 16 |
| JSON/schema repair attempts | 8 (nine attempts including the original action) |
| Maximum generated tokens per JSON action | 1,536 |
| Context window | 8,192 tokens, unchanged |
| Maximum trajectory chunks sampled | 200 |

Budget settings are read from disk for a new investigation; a running investigation keeps the limit snapshot with which it started. Start a **new investigation** to use the new time/tool limits. Restarting Studio is also fine after current work finishes. No CNN retraining or checkpoint migration is needed: encoder settings, numerical source files, version and feature protocol are unchanged. More output tokens permit longer individual JSON actions; time/tool limits control the number of investigation steps. Limits are ceilings, not a guarantee that the model uses the whole budget or reaches a conclusion. A single numerical/tool operation may run beyond the nominal wall deadline.

The latest pasted run stopped after50.40 seconds/four tool calls because its final answer exhausted the two-repair allowance, not the900-second investigation limit. The validator incorrectly treated measured `80% voiced proxy coverage` as invented identity confidence. It now accepts this explicitly named measurement only when correctly rounded from a cited successful `pitch_contour.voiced_proxy_fraction`; invented confidence percentages remain forbidden. That correction increased the repair allowance to four at the time; the current allowance is eight as shown above. **Restart Studio to load this Python fix**, then start a new investigation. All three saved rejected final answers passed offline replay; no fresh audio or model generation was needed. See [the exact check receipt](measurement_budget_fix_002.json).

A 50-minute performance has about 200 overlapping 30-second windows at 15-second stride. Trajectory tools can now sample up to 200 chunks, but LLM context still receives bounded summaries rather than every result verbatim. More coverage costs time; a larger budget does not fix weak embeddings or an unhelpful model action.

For short passages, the existing Start/End boxes control manual tools only. Include the intended time range explicitly in the investigation question; this is still a prompt instruction, not an enforced investigation interval. Detailed acoustic calls remain capped at120 seconds per tool. No interval UI/control changes were made here.

## Checks and limits

All 44 focused V4 tests passed, including eight shell-launcher checks using a fake Python executable (four dimensions × success/failure), with correct arguments, separate logs, stderr capture and propagated failures. A mocked pipeline check verified that `--reuse-existing` skips preparation, writes its D128 campaign separately and leaves the old root journal untouched. Shell syntax, Ruff check/format and `git diff --check` passed.

Read-only real checks verified all 1,586 required source/receipt sets, all61 fitting concepts, the saved D64 model/checkpoint/source identity, unchanged encoder settings and matching 1,450-performance / 9,051-chunk D64 index. Exact values and checkpoint/index hashes: [preparation receipt](encoder_preparation_002.json). No real other-encoder fitting, full comparative evaluation or larger-budget Qwen generation was launched by this preparation.

## Full coverage and unlimited investigations

The current Full coverage toggle and unlimited overall time/tool/dispatch limits supersede the earlier budget/recovery notes above. Eight repair attempts, sixteen tool calls per specialist task, the per-action token/context bounds, duplicate guards and read-only permissions remain. See [full_coverage.md](full_coverage.md) for coverage semantics, restart instructions and limitations.

## Default investigation question

Studio and CLI now read the same [default question](../prompts/default_question.txt). It asks for geometry, acoustic and knowledge assessments, competing-candidate source retrieval and a concise evidence-backed report, while reusing Full coverage results. User questions remain editable and CLI --question overrides remain supported. This is a prompt instruction rather than a new controller-enforced three-role gate. Restart Studio and refresh the page to load the new default. Numerical models/reference indexes and context/output-token limits are unchanged.
