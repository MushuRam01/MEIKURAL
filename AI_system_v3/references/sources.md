# Sources and evidence limits

Primary sources consulted on 29 November 2026. References motivate the design; published benchmark accuracy is not transferred to V3. New source access, annotation review and implementation checks remain separate work. Metadata-only model revisions are recorded in [model pins](model_pins.json).

## Repository evidence

- [Repository review](../../AI_system/architechture/18_v3_repository_review.md), [user target](../../AI_system/architechture/19_v3_product_target.md): starting requirements and observed support limitations.
- [Readiness audit](../../AI_system/architechture/15_architecture_readiness_audit.md): measured local source/annotation inventory and diagnostic limitations. Reused as historical evidence; no held-out annotation audit was repeated.
- [V2 results](../../AI_system_v2/docs/results.md): frozen 11/20 external top-1, 15/20 top-three, sparse calibration and control results.
- [V1 implementation](../../AI_system/architechture/17_system_implementation.md): corrected roles, supervision and experimental musical evidence.

## Data and musical structure

| Source | Design use | Limitation |
|---|---|---|
| [Saraga organisation](https://mtg.github.io/saraga/organization.html) | Source/derived distinction, phrase/section formats and annotations | Local flags/timing still need review; derived pitch/tonic is not gold |
| [Saraga licence](https://raw.githubusercontent.com/MTG/saraga/master/LICENSE.md) | Noncommercial corpus use, separate source-code terms | Does not resolve unrelated HF/source rights |
| [Saraga access](https://mtg.github.io/saraga/access.html) | Official access paths and loaders | No new download in this task |
| [CompMusic dataset catalogue](https://compmusic.upf.edu/datasets) | Candidate raag, rhythm, tonic and tabla sources | Catalogue inclusion does not grant asset-level access or independence |
| [CompMusic raag dataset](https://compmusic.upf.edu/node/328) | Full recordings with stable IDs and labels | Potential source overlap must be audited |
| [Raag audio record API](https://zenodo.org/api/records/7278510) / [version record](https://zenodo.org/records/7278511) | Metadata check found restricted/request-required audio | No files acquired; no assumption of permission from the top-level licence field |
| [Hindustani rhythm dataset](https://compmusic.upf.edu/hindustani-rhythm-dataset) | Cycle annotations and metric context | Existing test-corpus role cannot silently become training |
| [Hindustani rhythm corpus study](https://www.frontiersin.org/journals/digital-humanities/articles/10.3389/fdigh.2017.00020/full) | 151 excerpts/about five hours, tempo versus surface density | Published corpus summary, not a local inventory of downloaded files |
| [Tabla Solo dataset](https://compmusic.upf.edu/tabla-solo-dataset) | Bol/onset/form supervision and accompaniment context | One performer/source; no broad style independence |
| [ISMIR Indian-art-music tutorial](https://mtg.github.io/IAM-tutorial-ismir22/indian_art_music/hindustani-music.html) | Format-dependent Hindustani structure | Expository context, not query annotations |
| [Sitar/sarod structural segmentation](https://www.ee.iitb.ac.in/course/~daplab/publications/2016/tpv_ss_kg_pr_ISMIR_2016.pdf) | Role of rhythm, tempo and density in instrumental development | Task/format-specific study; does not establish theka/lehra detection here |
| [Lehara teaching notation](https://www.jonathandimond.com/downloadables/Lehara-Dimond.pdf) | Musical context for repeating accompaniment | No implied audio training licence or verified detector |

## Models and learning methods

| Source | Design use | Limitation |
|---|---|---|
| [MuQ paper](https://arxiv.org/abs/2501.01108) | Self-supervised music representation candidate | Generic music benchmarks are not open-world raag evidence |
| [MuQ official card](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) / [code](https://github.com/tencent-ailab/MuQ) | Checkpoint/usage/weight licence | Public checkpoint uses MSD and may differ from paper results; library code not yet locked |
| [Pinned MuQ config](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter/blob/0562a57814f6f8bbd9fdea0a25921a2fce1a841a/config.json) / [wrapper](https://github.com/tencent-ailab/MuQ/blob/28847ea50cd31ac4b8b6a7dacc051ad7d1c7606a/src/muq/muq/models/muq_model.py#L134) | Encoder dimensions and nominal timebase; wrapper overrides nested depth with 12 | Actual runtime output alignment/count must be measured |
| [MERT card](https://huggingface.co/m-a-p/MERT-v2-30s) / [pinned config](https://huggingface.co/m-a-p/MERT-v2-30s/blob/0c0c8c6f6e04dcc39d96f94e0be9978a74848906/config.json) | Existing compatible backbone control | Stored checkpoint tensors differ from a generic family-size description |
| [Qwen3-32B card](https://huggingface.co/Qwen/Qwen3-32B) / [pinned config](https://huggingface.co/Qwen/Qwen3-32B/blob/9216db5781bf21249d130ec9da846c4624c16137/config.json) | Local coordinator, model context and memory arithmetic | Tool calling is not verified musical expertise; serving stack still needs compatibility checks |
| [RMVPE paper](https://arxiv.org/abs/2306.15412) / [original repository](https://github.com/Dream-High/RMVPE) | Vocal F0 challenger | No checkpoint/weight licence admitted here; not assumed instrumental pitch solution |
| [Essentia tonic interface](https://essentia.upf.edu/reference/std_TonicIndianArtMusic.html) | Existing scalar Sa proposal API | Does not provide a calibrated posterior or independent gold |
| [Generalized Category Discovery](https://openaccess.thecvf.com/content/CVPR2022/html/Vaze_Generalized_Category_Discovery_CVPR_2022_paper.html) / [OpenGCD](https://arxiv.org/abs/2308.06926) | Distinguish known/unknown recognition, discovery and incremental learning | Vision research; domain transfer must be tested |
| [Supervised contrastive learning](https://arxiv.org/abs/2004.11362) | Parent-diverse supervised embedding objective | Needs valid positives/negatives and domain evaluation |
| [iCaRL](https://arxiv.org/abs/1611.07725) | Replay/distillation motivation | Does not prove annotation efficiency or forgetting control for raags |
| [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) | Calibration scope and risk-control framing | Exchangeability/shift assumptions matter; sparse data gives weak guarantees |

No commercial/public deployment permission, current best-model claim or expected V3 accuracy is inferred from these sources. The architecture's topology, sizes, thresholds-to-fit, budgets, review gates and release targets are project proposals.
