"""Check the published experiment against its individual generations on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from llm_extract.evaluate.strict import audit

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/retrain_7b"


def test_independent_rescore():
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/check_7b_results.py")],
        capture_output=True, text=True, check=True,
    )
    assert "Main benchmark: 63/350 -> 330/350" in result.stdout


@pytest.mark.parametrize("name", [
    "base_test_iid", "base_test_ood", "base_challenge",
    "qlora_test_iid", "qlora_test_ood", "qlora_challenge",
])
def test_reproduce_all_metrics(name):
    lines = (REPORT / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
    summary, _ = audit([json.loads(line) for line in lines])
    expected = json.loads((REPORT / "metrics.json").read_text(encoding="utf8"))
    assert summary == expected[name]
