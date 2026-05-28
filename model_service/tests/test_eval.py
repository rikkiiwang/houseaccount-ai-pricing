"""Tests for eval harness."""

import json
import subprocess


def test_eval_runs_and_reports(tmp_path, data_csv_path):
    out_dir = tmp_path / "artifacts"
    subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "100"],
        check=True,
    )
    result = subprocess.run(
        ["python", "-m", "pricing.eval",
         "--data", str(data_csv_path),
         "--model", str(out_dir)],
        capture_output=True, text=True, check=False,
    )
    # Exit code 0 if both baselines beaten, 1 otherwise. We allow either —
    # this test asserts the harness runs and emits structured output.
    assert result.returncode in {0, 1}
    report = json.loads(result.stdout)
    assert "blended_mape" in report
    assert "real_only_mape" in report
    assert "blended_baseline" in report
    assert "real_only_baseline" in report
    assert report["blended_baseline"] == 0.116
    assert report["real_only_baseline"] == 0.40
