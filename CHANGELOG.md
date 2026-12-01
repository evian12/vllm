# CDB-AV change log

## 2026-11-29 — single-GPU research baseline

- Pin the validated runtime at `9b279bdfa5cc5a358ba0a9c77540c34b9fb4c2bb`. The complete CPU run at that source passed 907 tests, with 16 explicit skips and 29 subtests.
- Add per-API-worker admission, wire-body and total receive-deadline controls. Two model families passed real TCP overload/disconnect recovery and strict normal continuation.
- Preserve the previous Llama/ShareGPT C=16 three-seed performance record: mean 350.994 tok/s at the earlier `1d37c97…` runtime. Do not treat it as a new HTTP-middleware performance measurement.
- Provide project README, Makefile commands, a verified profile launcher and a fast developer-tool CI workflow. GPU/native dependency setup remains explicitly scoped to the validated environment.
- Archive six fully incorporated historical branch aliases and close superseded PRs #3 and #4. Preserve independent research and referenced worktrees.
- Separate current state, reports, evidence, archived experiments and generated service output. Retain manifests and recovery records for cleanup.

This baseline is ready for isolated algorithm research. Comprehensive infrastructure freeze and extended multi-worker/platform/long-soak scopes remain separate decisions.
