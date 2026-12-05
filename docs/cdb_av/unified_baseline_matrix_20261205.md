# CDB-AV unified baseline matrix

All CDB scenarios use commit `d346a9c3279a6cdadb97f4a76ac362eefdf9ec4d`
with four-row initial admission, online phase selection, independent 16-token
KV pages, HF confidence 0.8 with a dynamic length capped at 8, the 4096-token
fingerprint cache, and `CDB_AV_ONLINE_MIX_WAITING_PREFILL=0`. Model weights,
context limits, and model-specific graph profiles follow the frozen deployment.
Use BF16, seed 42, and RTX 4090 GPU2 through the idle handoff. No timing or KV
probe is enabled in the measured server.

Historical runs from this source were 260.80 and 264.60 tok/s on Qwen CodeElo
Open128, against Native 259.90. The three original Llama rounds yielded 396.71,
351.74, and 359.52 tok/s on CodeElo Open128, high-arrival ShareGPT Open128, and
ShareGPT closed C16, respectively. Those Llama runs had waiting prefill mixing
enabled. The unified configuration is measured afresh. The later refill
deferral improved Llama but regressed both comparable Qwen trials.

The 48 frozen load points comprise 30 finite Poisson Open128 cases, 12 C2/C16
closed-loop cases, and six archived fixed-window open-loop cases. Both model
families and all three datasets are represented. Preflight regenerated all 48
warmup and measurement plans and verified byte equality with the fastest
qualified Native arm for each load point. Native source, GPU, available
speculative depths, and archive exceptions are recorded in the catalog.

The core and full controllers are `cdb-best-baseline-replay-20261205.service`
and `cdb-best-baseline-full-matrix-20261205.service`. The full controller
reuses the four core results and launches remaining load points only after
the idle handoff check. Remote evidence is in
`/home/yypan/CDB-AV/results/cdb_scheduler_selection_replay_20261204/`,
under `BEST_CDB_BASELINE_FULL_*` and `BEST_CDB_BASELINE_REPLAY_*`. Each result
requires a matching plan, all requests and output tokens, zero CDB AR fallback
and preemption, and resident recovery. Report output throughput, TTFT,
delivery ITL, Native P95 compliance, and observed Draft/Verify utilization.

The Ready overflow candidate on this branch completed its GPU functional
and formal matrix. Qwen CodeElo measured 252.39 versus 260.80 tok/s and
executed ten candidate admissions. The three Llama rounds recorded zero
candidate admissions in the interior measurement checkpoints. The feature
remains on its experiment branch.
