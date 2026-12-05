# 满 Ready 后重新安排 Draft 补位

运行提交为 `0c8c0f5da8f3ab7015c9f4370aea0646dbac31af`，匹配 CDB 对照为 `d346a9c3279a6cdadb97f4a76ac362eefdf9ec4d`。唯一运行功能开关是 `CDB_AV_DEFER_REFILL_FOR_READY=1`。在四行 Ready 可兑现且独立双池完整预留时，将待补位请求留到 Target 提交后的 Draft 开窗。该候选不提前分配 Target 页面。

RTX 4090 GPU2、FA2、BF16、seed 42、四行、16-token KV 页、在线相位、HF 置信度 0.8、K 硬上限 8。对照使用同一冻结到达、预热及测量计划。原生比较线使用既有各场最快协议。

| 正式场景 | 匹配 CDB → 候选 tok/s | 最佳 Native tok/s | TTFT P95 s | 交付 ITL P95 ms | 交付 ITL 达 Native P95 | 补位推迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama CodeElo Open128 | 396.71 → 407.10 | 418.55 | 192.35 → 176.63 | 120.61 → 105.91 | 80.99% → 82.26% | 10,667 |
| Llama ShareGPT 高到达 Open128 | 351.74 → 353.40 | 333.80 | 22.47 → 21.53 | 110.34 → 92.17 | 73.35% → 82.06% | 1,771 |
| Llama ShareGPT C16/512 | 359.52 → 361.35 | 343.02 | 5.34 → 4.98 | 111.95 → 93.55 | 67.69% → 71.46% | 8,258 |
| Qwen CodeElo Open128 | 260.80 → 257.39 | 259.90 | 476.10 → 489.21 | 84.18 → 84.63 | 82.29% → 81.80% | 0 |

补位推迟取正式测量区间中两个累计日志边界之间的计数。两组 ShareGPT、两组 CodeElo 全部完成计划，严格零 AR 和零抢占。吞吐与 SLO 为单次候选测量。Qwen 还保留第二次同源码独立控制。

功能回归使用 Qwen 480 页和 C16/16，完成 16 条、32,768 token，零 AR、零抢占，补位推迟 0 次。57 项功能、55 项版本工具测试通过。各轮退出后 GPU2 常驻恢复 HTTP 200。

实验目录位于 rtx4090 的 `/home/yypan/CDB-AV/results/cdb_refill_after_ready_<workload>_20261205`。其中 `ATTRIBUTION_PROTOCOL.json`、`experiment_manifest.json` 和 `cdb/LAUNCH.json` 记录冻结配置、源码、实际导入校验和启动参数。按该目录的 `run_llama_common_attribution.py --run` 使用原空闲 GPU2 交接执行；每次新运行先在新目录按 `--prepare-refill-after-ready <workload>` 生成清单。配对输出及运行脚本位于同级 `cdb_scheduler_selection_replay_20261204`，矩阵文件为 `REFILL_AFTER_READY_PAIRED_MATRIX_20261205.json`。

Qwen 重复运行时，使用相同候选提交以及 `--prepare-refill-after-ready qwen-full` 生成独立复测目录。候选复测为 255.33 tok/s、TTFT P95 518.53 s、交付 ITL P95 88.20 ms。两次候选均值 256.36，低于两次匹配控制均值 262.70 和 Native 259.90。两次候选都在正式测量内观察到零次延后补位，预热累计分别为 161 和 141。正式轮次都完整完成且零 AR、零抢占。

三组 Llama 在各自的匹配 CDB 对照上同时改善吞吐和交付 ITL。Qwen 两次吞吐均低于 Native，正式测量内多出的 Verify Forward 需要与预热差异及实际 CPU 开销分别归因。此版本保留在独立研究分支。Qwen 复测配对文件为 `REFILL_AFTER_READY_PAIRED_qwen-full-repeat_20261205.json`。

## Qwen 预热消融

沿用运行源码，在两个独立进程中使用相同阶段探针，一组仅在正式测量启用候选，另一组也在预热启用。阶段握手在开始正式负载前完成。按原计划分别为 264.98 和 266.74 tok/s，TTFT P95 为 482.09 和 443.93 s，交付 ITL P95 为 84.56 和 84.63 ms。正式测量原位检查本体共 0.302 和 0.136 s，两轮均观察到零次正式补位推迟，预热累计分别为 0 和 126。两轮各完成 128/128、262,144 token，零 AR、零抢占。先前无探针的回退在同阶段探针配对内没有复现，候选保留在独立研究分支。

启动参数、冻结清单和源文件校验位于 `/home/yypan/CDB-AV/results/cdb_qwen_refill_phase_<tag>_20261205`。先运行 `--prepare-qwen-refill-phase <always|measurement> <full|pressure>`，再通过 `--run` 使用空闲交接。配对摘要为同级 `cdb_scheduler_selection_replay_20261204/QWEN_REFILL_PHASE_PAIRED_20261205.json`。
