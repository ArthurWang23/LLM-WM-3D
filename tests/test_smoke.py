from scripts.smoke_test import expected_paths, run_smoke_test


def test_expected_scaffold_paths_exist() -> None:
    missing = [path for path in expected_paths() if not path.exists()]
    assert missing == []


def test_smoke_test_writes_result() -> None:
    result = run_smoke_test()
    assert result.status == "pass"
    assert result.output_file == "outputs/smoke/smoke_result.json"
