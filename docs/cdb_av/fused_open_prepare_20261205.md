# Draft Open 和 Prepare 合并

候选运行提交 `8993e05c47d1e8271e0796bcd421d3da278ec50d`，对照 `0c8c0f5da8f3ab7015c9f4370aea0646dbac31af`。只启用 `CDB_AV_FUSE_OPEN_PREPARE`。Worker 依次打开窗口与准备请求，Scheduler 核对窗口及请求列表后发布。计划失败继续使用 Drop 及 Reset ACK 驱动回收。相关功能检查 60 项，版本流程检查 55 项。

同一 GPU2、FA2、BF16、seed 42、独立 KV、16-token 页、四行、在线相位与 HF 动态停止。正式请求及预热计划逐字节一致。以下为匹配满 Ready 后再补位对照与合并候选的单次结果。

| 场景 | 吞吐 tok/s | TTFT P95 s | 交付 ITL P95 ms | 受观测的合并 ACK |
| --- | ---: | ---: | ---: | ---: |
| Llama CodeElo Open128 | 407.10 → 406.41 | 176.63 → 179.08 | 105.91 → 106.72 | 12,833 |
| Llama ShareGPT 高到达 Open128 | 353.40 → 355.37 | 21.53 → 21.32 | 92.17 → 92.08 | 1,848 |
| Llama ShareGPT 闭环 C16/512 | 361.35 → 362.99 | 4.98 → 5.07 | 93.55 → 93.98 | 8,258 |
| Qwen CodeElo Open128 | 257.39 → 258.25 | 489.21 → 514.55 | 84.63 → 83.15 | 13,948 |

四场分别完整交付 128、128、512、128 条请求，零 AR、零抢占。Qwen 480 页短轮完成 16/16、32,768 token，零 AR、零抢占，记录 2,440 次合并 ACK。GPU2 常驻每轮恢复 HTTP 200。短轮吞吐 −1.95%，交付 ITL P95 增 0.80 ms。正式矩阵的吞吐与延迟收益因场景而异，因此候选留在独立研究分支。

复现入口位于 rtx4090 的 `/home/yypan/CDB-AV/results/cdb_fused_open_prepare_<workload>_20261205`。通过 `run_llama_common_attribution.py --prepare-fused-open-prepare <workload>` 生成冻结协议和源码固定文件，在 GPU2 安全交接下用 `--run` 执行。各臂参数、计划和运行源码路径见 `ATTRIBUTION_PROTOCOL.json`、`experiment_manifest.json` 及 `cdb/LAUNCH.json`。配对矩阵位于同级 `cdb_scheduler_selection_replay_20261204/FUSED_OPEN_PREPARE_PAIRED_MATRIX_20261205.json`。
