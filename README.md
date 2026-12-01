# CDB-AV

CDB-AV (Continuous Draft Batching – Asynchronous Verification) is a research fork of vLLM. It contains the single-GPU Draft/Target runtime, custom Graph execution, KV ownership and verification plumbing used by the CDB-AV experiments.

**Start here:** [project state and scope](docs/cdb_av/PROJECT_STATUS.json) · [development and reproduction](docs/cdb_av/PROJECT_INDEX.txt) · [branch archive](docs/cdb_av/BRANCH_CATALOG.json).

## Current baseline

Fixed project checkpoint: `cdb-av-base-20261129`. This tag includes the project entrypoints around the runtime below.

The validated single-GPU runtime is `9b279bdfa5cc5a358ba0a9c77540c34b9fb4c2bb`: synchronous UniProc, BF16/FA2, the declared Llama and Qwen model pairs, and the existing H/K/HF and acceptance rules. Complete CPU validation at that runtime: **907 passed, 16 skipped, 29 subtests**. HTTP ingress and normal continuation passed on both model families. This is a bounded research baseline, not certification of every API, platform or multi-GPU configuration.

The last measured Llama/ShareGPT closed C=16 three-seed mean is **350.994 tok/s** (sample standard deviation 0.855), measured before the new HTTP middleware at runtime `1d37c97…`. Existing native results are reused with their recorded conditions; no new middleware TPS gain is claimed.

## Environment and quick start

The reproducible environment currently validated is the `rtx4090` host with Python 3.11, PyTorch 2.9.1+cu129 and pinned native artifacts. Model weights, native binaries and raw experiment logs remain outside Git. Fresh-environment installation, full CUDA rebuild and cross-host portability are separate scopes.

On the validated host:

```bash
cd /disk14T/yypan/CDB-AV-runtime/projects/cdb-av-base-audit-20261128
export PATH=/home/yypan/CDB-AV/.venv/bin:$PATH
export PACKAGE=/disk14T/yypan/CDB-AV-runtime/results/cdb_infrastructure_audit_20261128/http_admission_20261129/candidate_B
make check
make verify PACKAGE="$PACKAGE"
make plan PACKAGE="$PACKAGE" PROFILE=llama_1024 GPU=3
```

`make plan` prints the exact profile without creating a service or run directory. To serve in the foreground on a free GPU:

```bash
make serve PACKAGE="$PACKAGE" PROFILE=llama_1024 GPU=3 \
  RUN_DIR="$PWD/runs/llama-example"
```

Profiles: `llama_1024`, `llama_4096`, `qwen_1024`, `qwen_4096`. The launcher verifies the bundle, uses its isolated interpreter/source, acquires GPU locks and refuses an already busy GPU. Ctrl-C stops only the process group it created. Use a new run directory for each service. These commands do not restart historical benchmark queues or existing services.

New candidate profiles explicitly enable 128 in-flight HTTP requests per API worker, a 4 MiB wire-body cap and a 30-second total body receive deadline. This does not assert an aggregate multi-worker, engine-batch, open-socket or whole-process RSS bound.

## Tests

```bash
make check   # Change validation and developer-tool regression suite
make test    # CDB CPU suite; CUDA-only cases remain explicitly gated
```

The exact CPU test selection is in `Makefile`. GPU experiments require an available authorized GPU, explicit manifests, original inputs/budgets and independent raw-output checks. Source implementation, CPU results, GPU functionality and GPU performance are recorded separately. Do not rerun existing native/Native SD/HF comparisons merely to recreate a baseline.

## Development

Use the fixed validated baseline as the parent for an algorithm-specific feature branch. Keep infrastructure controls and algorithm changes reviewable separately; submit one concrete change per PR. Read [AGENTS.md](AGENTS.md) and run `scripts/git_preflight.sh` before editing. Use `scripts/validate_changes.sh` and explicit-path `scripts/git_checkpoint.sh` commits; never rewrite shared history.

The current work line is `codex/cdb-av-base-audit-20261128`. `main` retains the upstream vLLM line. Older independent research branches and worktrees are listed in the branch catalog; they must not be merged wholesale.

## Repository layout

| Path | Purpose |
| --- | --- |
| `vllm/`, `csrc/` | vLLM runtime and CDB integration |
| `tests/` | Runtime and API regressions |
| `scripts/cdb_av/` | Build, launch, experiment and validation tools |
| `docs/cdb_av/` | Architecture, scope and project records |
| `scripts/cdb_av/release_records/` | Small validation/reproduction records |
| `runs/` | Local service output, ignored by Git |

The complete vLLM tree is retained because this is a runtime fork, not a standalone wrapper package. Weights and large artifacts are referenced by manifests and hashes. The local workspace catalog is `outputs/PROJECT_INDEX.html`, with `current/`, `reports/`, `evidence/`, and `archive/` serving separate roles.

## Experimental KV admission

The feature branch provides opt-in safe-sequence admission and KV growth checks.
The default remains `complete`; HF confidence, the K cap and fixed H are unchanged.
Use a verified deployment containing the feature implementation:

```bash
make plan PACKAGE="$PACKAGE" PROFILE=qwen_4096 KV_POLICY=safe_sequence
make serve PACKAGE="$PACKAGE" PROFILE=qwen_4096 KV_POLICY=safe_sequence \
  RUN_DIR="$PWD/runs/qwen-safe-example"
```

The launcher rejects older packages that lack the feature. See
[the resource and progress contract](docs/cdb_av/KV_SAFE_SEQUENCE.txt) and
[the finite validation record](scripts/cdb_av/release_records/kv_safe_sequence_20261129.json).
Higher admission can shift waiting into the output phase, so this option is
experimental and does not replace the fixed research baseline.

The experimental `model_domains` policy gives Draft an independent CPU block
ledger over its already allocated model KV tensors. Worker byte-range checks
reject aliases, and both domains retain complete future progress reservation.
It keeps H, HF confidence, the K cap and verification semantics unchanged:

```bash
make plan PACKAGE="$PACKAGE" PROFILE=qwen_4096 KV_POLICY=model_domains
make serve PACKAGE="$PACKAGE" PROFILE=qwen_4096 KV_POLICY=model_domains \
  RUN_DIR="$PWD/runs/qwen-domains-example"
```

See [the model-domain contract](docs/cdb_av/KV_MODEL_DOMAINS.txt) and
[the finite validation record](scripts/cdb_av/release_records/kv_model_domains_20261130.json).
The default remains `complete`; finite screening does not replace the fixed baseline.

## History and upstream

Old d6 limited acceptance remains a separate historical reference. Six fully incorporated, unreferenced branch aliases were archived and removed, and superseded PRs #3 and #4 were closed; their commits and discussion remain recoverable. Running or independently developed worktrees are preserved.

See [upstream vLLM documentation](https://docs.vllm.ai/) and the retained [upstream README snapshot](docs/cdb_av/UPSTREAM_README.md). The original repository license and notices remain in place.
