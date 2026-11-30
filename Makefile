# CDB-AV project entrypoints. Activate the pinned environment first.
PYTHON ?= python3
PACKAGE ?=
PROFILE ?= llama_1024
GPU ?= 3
PORT ?= 18136
KV_POLICY ?= complete
RUN_DIR ?= $(CURDIR)/runs/$(PROFILE)

.PHONY: help check test verify plan serve
help:
	@echo "CDB-AV: make check | test | verify PACKAGE=... | plan PACKAGE=... | serve PACKAGE=..."

check:
	$(PYTHON) scripts/cdb_av/git_workflow.py validate

CDB_CPU_TESTS := \
	tests/v1/spec_decode/test_cdb_av_target_graph_resources.py \
	tests/v1/spec_decode/test_cdb_av_graph_allocation.py \
	tests/v1/spec_decode/test_cdb_av_acceptance.py \
	tests/v1/spec_decode/test_cdb_av_chunked_prefill.py \
	tests/v1/spec_decode/test_cdb_av_config.py \
	tests/v1/spec_decode/test_cdb_av_context_cache.py \
	tests/v1/spec_decode/test_cdb_av_context_native_types.py \
	tests/v1/spec_decode/test_cdb_av_context_wire.py \
	tests/v1/spec_decode/test_cdb_av_draft_decode_graph.py \
	tests/v1/spec_decode/test_cdb_av_draft_stage_profile.py \
	tests/v1/spec_decode/test_cdb_av_draft_wait.py \
	tests/v1/spec_decode/test_cdb_av_exact_qknorm.py \
	tests/v1/spec_decode/test_cdb_av_fingerprint_batch.py \
	tests/v1/spec_decode/test_cdb_av_graph_lifecycle.py \
	tests/v1/spec_decode/test_cdb_av_inputs.py \
	tests/v1/spec_decode/test_cdb_av_kv_progress_reservation.py \
	tests/v1/spec_decode/test_cdb_av_kv_safety.py \
	tests/v1/spec_decode/test_cdb_av_kv_domains.py \
	tests/v1/spec_decode/test_cdb_av_kv_domain_safety.py tests/v1/spec_decode/test_cdb_av_kv_progress.py \
	tests/v1/spec_decode/test_cdb_av_kv_reuse.py \
	tests/v1/spec_decode/test_cdb_av_kv_reuse_ownership.py \
	tests/v1/spec_decode/test_cdb_av_low_log.py \
	tests/v1/spec_decode/test_cdb_av_metadata.py \
	tests/v1/spec_decode/test_cdb_av_output_budget.py \
	tests/v1/spec_decode/test_cdb_av_ownership_scan.py \
	tests/v1/spec_decode/test_cdb_av_persistent_queue.py \
	tests/v1/spec_decode/test_cdb_av_ragged_sequence_floor.py \
	tests/v1/spec_decode/test_cdb_av_ready_coalesce.py \
	tests/v1/spec_decode/test_cdb_av_request_average.py \
	tests/v1/spec_decode/test_cdb_av_target_bound_reuse.py \
	tests/v1/spec_decode/test_cdb_av_target_graph.py \
	tests/v1/spec_decode/test_cdb_av_target_graph_llama.py \
	tests/v1/spec_decode/test_cdb_av_target_graph_long_context.py \
	tests/v1/spec_decode/test_cdb_av_target_recompute.py \
	tests/v1/spec_decode/test_cdb_av_target_sequence_floor.py \
	scripts/cdb_av/tests \
	tests/v1/engine/test_cdb_av_request_validation.py \
	tests/v1/engine/test_input_token_bounds.py \
	tests/v1/engine/test_cdb_av_cleanup_order.py \
	tests/entrypoints/openai/test_api_error_status.py \
	tests/entrypoints/openai/test_auxiliary_api_error_status.py \
	tests/v1/engine/test_cdb_av_process_group_cleanup.py \
	tests/entrypoints/openai/test_http_resource_limits.py

test:
	CUDA_VISIBLE_DEVICES= PYTHONPATH="$(CURDIR)" $(PYTHON) -m pytest -q $(CDB_CPU_TESTS)

verify:
	@test -n "$(PACKAGE)" || (echo "Set PACKAGE to a verified deployment directory"; exit 1)
	$(PYTHON) scripts/cdb_av/deployment_bundle.py verify --package "$(PACKAGE)"

plan:
	@test -n "$(PACKAGE)" || (echo "Set PACKAGE to a verified deployment directory"; exit 1)
	$(PYTHON) scripts/cdb_av/launch_profile.py --package "$(PACKAGE)" --profile "$(PROFILE)" --gpu "$(GPU)" --port "$(PORT)" --run-dir "$(RUN_DIR)" --kv-reservation-policy "$(KV_POLICY)" --dry-run

serve:
	@test -n "$(PACKAGE)" || (echo "Set PACKAGE to a verified deployment directory"; exit 1)
	$(PYTHON) scripts/cdb_av/launch_profile.py --package "$(PACKAGE)" --profile "$(PROFILE)" --gpu "$(GPU)" --port "$(PORT)" --run-dir "$(RUN_DIR)" --kv-reservation-policy "$(KV_POLICY)"
