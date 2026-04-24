"""Repository scaffold smoke test.

This script intentionally avoids project-specific heavy dependencies. It checks
that the Phase 0 scaffold exists and writes a small result artifact to outputs/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SmokeResult:
    status: str
    checked_paths: list[str]
    missing_paths: list[str]
    output_file: str
    generated_at_utc: str


def expected_paths() -> list[Path]:
    return [
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "Makefile",
        REPO_ROOT / "configs" / "default.yaml",
        REPO_ROOT / "docs" / "problem_statement.md",
        REPO_ROOT / "docs" / "system_diagram.md",
        REPO_ROOT / "src" / "datasets",
        REPO_ROOT / "src" / "geometry",
        REPO_ROOT / "src" / "wm",
        REPO_ROOT / "src" / "graph",
        REPO_ROOT / "src" / "query_api",
        REPO_ROOT / "src" / "planner",
        REPO_ROOT / "src" / "predictor",
        REPO_ROOT / "src" / "llm",
        REPO_ROOT / "src" / "eval",
        REPO_ROOT / "src" / "utils",
        REPO_ROOT / "tests",
    ]


def run_smoke_test() -> SmokeResult:
    checked = expected_paths()
    missing = [path for path in checked if not path.exists()]

    output_dir = REPO_ROOT / "outputs" / "smoke"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "smoke_result.json"

    result = SmokeResult(
        status="pass" if not missing else "fail",
        checked_paths=[str(path.relative_to(REPO_ROOT)) for path in checked],
        missing_paths=[str(path.relative_to(REPO_ROOT)) for path in missing],
        output_file=str(output_file.relative_to(REPO_ROOT)),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    output_file.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    result = run_smoke_test()
    print(json.dumps(asdict(result), indent=2))
    return 0 if result.status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
