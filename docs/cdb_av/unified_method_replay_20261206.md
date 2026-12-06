# Unified method replay

The Llama ShareGPT C16/512 replay from `d346a9c327` completed all 512
requests and 101,003 output tokens. With waiting Prefill mixing disabled,
it produced 296.31 tok/s. Restoring the original setting yielded 354.80
tok/s with the same command, models, GPU2, BF16, KV layout, client, seed
and frozen plans. Mean Draft width rose from 2.091 to 3.934 and Draft
Forward count fell from 41,178 to 21,866. Native was 343.02 tok/s.

The same-runner follow-up with historical candidate `0c8c0f5da8` and
waiting Prefill mixing enabled completed at 357.54 tok/s. TTFT P95 was
5.08 s and delivery ITL P95 was 94.90 ms, versus 5.59 s and 112.84 ms for
the restored control. Both CDB runs had zero AR fallback, zero preemption
and restored the GPU2 resident to HTTP 200.

The prior mix-disabled 48-case run passed 34 cases. Eight Qwen cases
encountered CUDA OOM, four legacy ShareGPT windows hit the 128-request
HTTP ingress capacity, and two low-rate Llama cases exceeded the existing
10 ms client dispatch lag qualification line.

The new persistent controller is `cdb-unified-replay-20261206.service`.
After the targeted replays, it compares these two source revisions on the
same settings and locks one profile for all 48 frozen cases. The HTTP
capacity is derived from the largest frozen request plan, or 4096. GPU
memory utilization starts at 0.89 with 0.88 available when the pressure
pilot fails. The C16 350 tok/s goal and cross-model comparisons inform the
selection. The original Native references, GPU2 idle handoff and all
third-party jobs are preserved. Remote status and results are under
`/home/yypan/CDB-AV/results/cdb_scheduler_selection_replay_20261204/`
in `UNIFIED_CDB_REPLAY_*_20261206.json`.
