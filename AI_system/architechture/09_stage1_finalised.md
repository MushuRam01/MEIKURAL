# Stage 1 finalised

The label/performer rules, two explicit experiment split policies, sample-exact chunk index and feature cache are implemented. See [implementation and commands](../docs/stage1.md), [split coverage](stage1/split_coverage.csv), and [stage report](stage1/summary.json).

Important: primary strict Saraga has only one known-concept test recording under all-credited-musician disjointness. Combined data provides more coverage but unknown HF artists prevent an artist-disjoint claim. No broad closed-set generalisation result is supportable from the strict single split. Final aliases and experiment eligibility live in versioned stage manifests, not folder names or historical raw/view metadata.

MERT bootstrap was already installed in an earlier step; it is reused for bounded cache verification. Full encoder extraction, melody processing, retrieval and model fitting remain subsequent work.
