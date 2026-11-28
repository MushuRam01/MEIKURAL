# V3 musical intelligence target

29 November 2026. User-stated direction following the repository review. This records requirements and proposed behaviour; model choices, data plan, resource budget and implementation blocks remain open.

## User requirements

- Strong recognition of raags already learned, including unfamiliar performances.
- Handle raag identities absent from training, keeping unfamiliar material separately categorised when appropriate.
- Identify musical structure and activity, including aalap, theka and lehra, and draw evidence from the appropriate passages.
- Learn useful representations and new concepts over time, with measurable accuracy and retention of earlier knowledge.
- Aim for flexible, contextual musical analysis analogous to the user's experience of LLM intelligence.

## Proposed behaviour

The system analyses musical content over time, compares hypotheses with learned examples and reviewed musical knowledge, gathers supporting and contradictory passages, and can request targeted review. Evidence should connect decisions to playable timestamps and provenance. Section/rhythm evidence supplies context and evidence selection; it must not become a shortcut that identifies raag from taal or performance format alone.

Separate three unfamiliarity cases:

1. A new performance of a learned raag: generalisation within known identities.
2. An identity without labelled acoustic examples but with reviewed descriptions/references: possible knowledge-assisted inference, explicitly distinguished from trained recognition and separately evaluated.
3. An identity absent from available examples and knowledge: describe and tentatively group the observations, without claiming a verified new raag name.

Unfamiliar observations may instead be familiar music under a new performer, instrument or recording condition, mixed/ambiguous music, insufficient evidence or failed pitch/tonic estimation. A low classifier score alone cannot establish a new raag. Provisional groups need multiple independent examples and review; protected evaluation observations cannot become learning or discovery memory without explicit reclassification and versioning.

Represent performance structure and musical roles separately. Alap/bandish/gat-related section hypotheses, pulse/tempo/metrical context, percussion/theka activity and repeated melodic accompaniment such as lehra can have overlapping timestamps and uncertainty. The applicable vocabulary depends on performance tradition and format. One universal sequence of mutually exclusive labels would be inappropriate.

## Candidate capabilities to investigate

- A reusable musical representation retaining acoustic and melodic temporal context; broad pretrained representations and task-specific learning are candidates, not selected dependencies.
- Learned phrase/section representations and multi-task evidence, with pitch/Sa quality assessed independently. Automatically derived annotations remain silver evidence.
- Known-identity recognition, explicit inadequate-evidence handling, unfamiliar-pattern grouping and reviewed incremental concept admission as distinct evaluated behaviours.
- Memory of reviewed examples and theory, with provenance and contradictory evidence retained. An optional language model could plan tool use, compare supplied evidence and explain results; acoustic conclusions must remain traceable to measured/reviewed evidence.
- Targeted human questions, tentative grouping before confirmation, and authorised consolidation with replay, recalibration, regression checks, versioning and rollback. Saving an observation, confirming a concept and updating weights are separate events.

The LLM analogy motivates contextual representations, transfer, memory, tool use and interaction. It does not set a demonstrated human-level capability or imply that attaching a text model will solve acoustic recognition. Accuracy improvements and learning efficiency require measurement.

## Evaluation needed before capability claims

Measure performance-level known-raag ranking and accepted-prediction accuracy/coverage; unknown detection on separately withheld development concepts; provisional grouping quality and false splitting of known identities; section/role timing and label quality against reviewed annotations; and new-concept learning gain versus annotation effort and forgetting. Evaluate related raags, new performers/instruments, noisy audio and mixed/ambiguous material where reviewed data exists.

Use new versioned development experiments for repeated design choices. Preserve original sealed final/OOD tests and existing external protections. Fresh independent evaluation is needed because the handpicked set has been explored repeatedly. Reviewed section/role and pitch/Sa data availability must be audited before promising supervised capabilities.

## Research context

- [OpenGCD](https://arxiv.org/abs/2308.06926) distinguishes known/unknown recognition, grouping/labeling novel categories and incremental learning with old-class retention. Its experiments are computer vision evidence; transfer to raag analysis remains a hypothesis.
- [MERT](https://arxiv.org/abs/2306.00107) demonstrates self-supervised acoustic music representation learning across several music tasks. It does not establish this project's open-world raag or structural-analysis accuracy; the existing V1/V2 results remain the local evidence.
- [ISMIR Indian art music tutorial](https://mtg.github.io/IAM-tutorial-ismir22/indian_art_music/hindustani-music.html) and [instrumental structural segmentation research](https://www.ee.iitb.ac.in/course/~daplab/publications/2016/tpv_ss_kg_pr_ISMIR_2016.pdf) describe format-dependent musical structure.
- [Lehara teaching material by Jonathan Dimond](https://www.jonathandimond.com/downloadables/Lehara-Dimond.pdf) supplies concrete repeating melodic accompaniment examples across talas; these are musical context, not training permission or verified audio annotations.

No implementation, extraction, training, new evaluation or model/feedback update was performed for this requirements discussion.
