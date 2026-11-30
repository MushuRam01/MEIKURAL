# V4 pretrained encoder deployment

Current implementation/deployment guide: [CultureMERT and MuQ backend](../../AI_system_v4/docs/pretrained_encoders.md). It documents pinned setup, one-time fitting/selection encoding scripts, Studio use, compatible tools, unsupported native classifiers, protocol/index protections and bounded verification limits.

No full native reference extraction/evaluation was launched by the build. Before full-corpus neighbour evaluation, run the separate `encode_culturemert.sh` and `encode_muq.sh` jobs from the guide, one at a time. Existing CNN releases are retained.
