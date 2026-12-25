"""Grand retro distillation-fidelity stages: helpers they rely on."""
import json

from matchminer_ai.evaluation.grand_retro.common import write_json


def test_write_json_makes_its_folder(tmp_path):
    """The fidelity stages write metrics/metrics.json into a stage folder that has no metrics/ yet (2026-12-24: the
    guideline fidelity stage failed there after its labels were in)."""
    path = write_json({"n": 1}, tmp_path / "metrics" / "metrics.json")
    assert json.loads(path.read_text()) == {"n": 1}
    assert (path.stat().st_mode & 0o777) == 0o600
