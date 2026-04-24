.PHONY: help setup setup-3d smoke phase1-smoke phase1-rgbd phase1-builder phase1-manifest phase1-loader phase1-adapter phase1-benchmark phase1-standard-backends phase1-report phase1-all phase2-reasoning phase2-view-protocol phase2-io phase2-robustness phase2-ingest test prepare-outputs clean-smoke clean-phase1 clean-phase1-rgbd clean-phase1-builder clean-phase1-manifest clean-phase1-loader clean-phase1-adapter clean-phase1-benchmark clean-phase1-standard-backends clean-phase1-report clean-phase2-reasoning clean-phase2-view-protocol clean-phase2-io clean-phase2-robustness clean-phase2-ingest

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then printf ".venv/bin/python"; else printf "python3"; fi)

help:
	@printf "Targets:\n"
	@printf "  setup          Install minimal Python dependencies\n"
	@printf "  setup-3d       Install optional 3D dependencies\n"
	@printf "  smoke          Run repository scaffold smoke test\n"
	@printf "  phase1-smoke   Run static 3D WM query API smoke test\n"
	@printf "  phase1-rgbd    Render RGB-D observations and fuse occupancy WM\n"
	@printf "  phase1-builder Run unified WorldModelBuilder smoke test\n"
	@printf "  phase1-manifest Build and validate dataset manifest example\n"
	@printf "  phase1-loader  Load manifest RGB-D data and build WM artifact\n"
	@printf "  phase1-adapter Run dataset adapter template smoke test\n"
	@printf "  phase1-benchmark Build Phase 1 reasoning fixture and oracle metrics\n"
	@printf "  phase1-standard-backends Check optional Open3D/Trimesh backend adapters\n"
	@printf "  phase1-report Build Phase 1 acceptance report from outputs\n"
	@printf "  phase1-all     Run all Phase 1 checks and build report\n"
	@printf "  phase2-reasoning Run Phase 2 reasoning baseline skeletons\n"
	@printf "  phase2-view-protocol Export image-only view assets and common/uncommon split\n"
	@printf "  phase2-io      Run Phase 2.1 offline LLM/LMM IO contract smoke test\n"
	@printf "  phase2-robustness Build common/uncommon robustness result tables\n"
	@printf "  phase2-ingest  Build response ingestion manifest, template, and parsed tables\n"
	@printf "  test           Run pytest suite\n"
	@printf "  clean-smoke    Remove smoke-test outputs\n"
	@printf "  clean-phase1   Remove Phase 1 smoke-test outputs\n"
	@printf "  clean-phase1-rgbd Remove Phase 1 RGB-D WM outputs\n"
	@printf "  clean-phase1-builder Remove Phase 1 builder outputs\n"
	@printf "  clean-phase1-manifest Remove Phase 1 manifest outputs\n"
	@printf "  clean-phase1-loader Remove Phase 1 manifest loader outputs\n"
	@printf "  clean-phase1-adapter Remove Phase 1 adapter outputs\n"
	@printf "  clean-phase1-benchmark Remove Phase 1 reasoning fixture outputs\n"
	@printf "  clean-phase1-standard-backends Remove Phase 1.9 backend compatibility outputs\n"
	@printf "  clean-phase1-report Remove Phase 1 acceptance report\n"
	@printf "  clean-phase2-reasoning Remove Phase 2 reasoning baseline outputs\n"
	@printf "  clean-phase2-view-protocol Remove Phase 2.2 view protocol outputs\n"
	@printf "  clean-phase2-io Remove Phase 2.1 IO contract outputs\n"
	@printf "  clean-phase2-robustness Remove Phase 2.3 robustness table outputs\n"
	@printf "  clean-phase2-ingest Remove Phase 2.4 response ingestion outputs\n"

setup:
	$(PYTHON) -m pip install -r requirements.txt

setup-3d:
	$(PYTHON) -m pip install -r requirements-3d.txt

prepare-outputs:
	mkdir -p outputs/smoke outputs/phase1_static_wm outputs/phase1_rgbd_wm outputs/phase1_builder outputs/phase1_manifest outputs/phase1_manifest_loader outputs/phase1_adapter outputs/phase1_reasoning_fixture outputs/phase1_standard_backends outputs/phase2_reasoning_baselines outputs/phase2_view_protocol outputs/phase2_llm_io outputs/phase2_robustness_tables outputs/phase2_response_ingestion outputs/tables outputs/figures outputs/logs

smoke: prepare-outputs
	$(PYTHON) scripts/smoke_test.py

phase1-smoke: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/phase1_static_wm_smoke.py

phase1-rgbd: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/phase1_rgbd_wm_smoke.py

phase1-builder: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/phase1_builder_smoke.py

phase1-manifest: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/phase1_manifest_smoke.py

phase1-loader: phase1-manifest
	PYTHONPATH=. $(PYTHON) scripts/phase1_manifest_loader_smoke.py

phase1-adapter: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/phase1_adapter_smoke.py

phase1-benchmark: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/build_phase1_reasoning_fixture.py

phase1-standard-backends: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/phase1_standard_backends_smoke.py

phase1-report: prepare-outputs
	PYTHONPATH=. $(PYTHON) scripts/build_phase1_report.py

phase1-all: smoke phase1-smoke phase1-rgbd phase1-builder phase1-manifest phase1-loader phase1-adapter phase1-benchmark phase1-standard-backends phase1-report

phase2-reasoning: phase1-benchmark
	PYTHONPATH=. $(PYTHON) scripts/phase2_reasoning_baselines.py

phase2-view-protocol: phase1-benchmark
	PYTHONPATH=. $(PYTHON) scripts/phase2_view_protocol.py

phase2-io: phase2-view-protocol phase2-reasoning
	PYTHONPATH=. $(PYTHON) scripts/phase2_llm_io_smoke.py

phase2-robustness: phase2-view-protocol phase2-reasoning
	PYTHONPATH=. $(PYTHON) scripts/phase2_robustness_tables.py

phase2-ingest: phase2-view-protocol phase2-reasoning
	PYTHONPATH=. $(PYTHON) scripts/phase2_response_ingestion.py

test:
	PYTHONPATH=. $(PYTHON) -m pytest -q

clean-smoke:
	rm -rf outputs/smoke

clean-phase1:
	rm -rf outputs/phase1_static_wm

clean-phase1-rgbd:
	rm -rf outputs/phase1_rgbd_wm

clean-phase1-builder:
	rm -rf outputs/phase1_builder

clean-phase1-manifest:
	rm -rf outputs/phase1_manifest

clean-phase1-loader:
	rm -rf outputs/phase1_manifest_loader

clean-phase1-adapter:
	rm -rf outputs/phase1_adapter

clean-phase1-benchmark:
	rm -rf outputs/phase1_reasoning_fixture

clean-phase1-standard-backends:
	rm -rf outputs/phase1_standard_backends

clean-phase1-report:
	rm -f outputs/phase1_report.md outputs/phase1_report.json

clean-phase2-reasoning:
	rm -rf outputs/phase2_reasoning_baselines

clean-phase2-view-protocol:
	rm -rf outputs/phase2_view_protocol

clean-phase2-io:
	rm -rf outputs/phase2_llm_io

clean-phase2-robustness:
	rm -rf outputs/phase2_robustness_tables

clean-phase2-ingest:
	rm -rf outputs/phase2_response_ingestion
