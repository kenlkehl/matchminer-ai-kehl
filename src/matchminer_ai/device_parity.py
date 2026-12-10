"""Do TrialSpace and the decision model give the same answers on this machine's accelerator as on its CPU?

Run it once before using a device other than CUDA for the local models, such as Apple silicon (``mps``) or an Intel GPU
(``xpu``). On a Mac::

    python -m matchminer_ai.device_parity --device mps --output parity.json

It loads the preset's models (the published MatchEval-1226 and TrialSpace-1226, about 4 GB to download once), on the
device and then on the CPU, and compares their answers on fixed synthetic inputs:

- **Decision model:** the canary's synthetic requests (the load-time self-check's), compared by the self-check's
  measure: the largest change in log-odds. It reports the device against the CPU and both against the answers
  recorded for the checkpoint, and the answers that cross 0.5. Tolerance: the canary file's (0.5).
- **TrialSpace:** fabricated patient summaries and cohort criteria. It reports each vector's cosine with the CPU's
  (at least 0.999 to pass) and whether each patient's closest cohort is the same.

It prints a summary, writes the report (counts, distances, timings and library versions; no text), and exits 1 when a
check fails. If PyTorch stops on an operation that ``mps`` lacks, set ``PYTORCH_ENABLE_MPS_FALLBACK=1`` (the report
records it) and run it again.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from matchminer_ai.devices import AUTO, resolve_device

#: Fabricated cancer-history summaries and cohort key criteria: each patient's matching cohort is the one at the
#: same index; the last two cohorts match no one.
PATIENTS = [
    "Age: 64. Sex: female. Cancer type: breast cancer. Histology: invasive ductal carcinoma, ER-positive, PR-positive, "
    "HER2-negative. Current extent: metastatic to bone and liver. Treatment history: letrozole with palbociclib, "
    "progression after 18 months; then capecitabine. Biomarkers: PIK3CA H1047R mutation.",
    "Age: 58. Sex: male. Cancer type: non-small cell lung cancer. Histology: adenocarcinoma. Current extent: stage IV, "
    "brain metastases treated with radiosurgery. Treatment history: osimertinib, progression after two years. "
    "Biomarkers: EGFR exon 19 deletion; MET amplification at progression.",
    "Age: 71. Sex: male. Cancer type: prostate cancer. Histology: adenocarcinoma, Gleason 4+4. Current extent: "
    "metastatic castration-resistant, bone only. Treatment history: leuprolide, abiraterone, docetaxel. Biomarkers: "
    "germline BRCA2 mutation.",
    "Age: 45. Sex: female. Cancer type: colorectal cancer. Histology: adenocarcinoma. Current extent: metastatic to "
    "liver and peritoneum. Treatment history: FOLFOX with bevacizumab, then FOLFIRI. Biomarkers: KRAS G12C mutation, "
    "microsatellite stable.",
]
COHORTS = [
    "Inclusion: HR-positive, HER2-negative metastatic breast cancer with a PIK3CA mutation; progression on a CDK4/6 "
    "inhibitor with endocrine therapy.",
    "Inclusion: EGFR-mutant metastatic non-small cell lung cancer with MET amplification after progression on "
    "osimertinib.",
    "Inclusion: metastatic castration-resistant prostate cancer with a BRCA1 or BRCA2 alteration, after an androgen "
    "receptor pathway inhibitor.",
    "Inclusion: KRAS G12C-mutant metastatic colorectal cancer after fluoropyrimidine, oxaliplatin and irinotecan.",
    "Inclusion: newly diagnosed glioblastoma after surgery, before radiation.",
    "Inclusion: relapsed or refractory diffuse large B-cell lymphoma after at least two lines of therapy.",
]
MIN_COSINE = 0.999


def _versions() -> dict[str, str | None]:
    found = {}
    for name in ("torch", "transformers", "sentence-transformers", "matchminer-ai"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def environment(device: str) -> dict[str, Any]:
    import torch

    mac = platform.mac_ver()[0]
    return {"system": platform.system(), "machine": platform.machine(), **({"macos": mac} if mac else {}),
            "python": platform.python_version(), "libraries": _versions(), "device": device,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")}


def _release() -> None:
    from matchminer_ai.devices import empty_cache

    gc.collect()
    empty_cache()


def decision_answers(device: str, dtype: str | None) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """The canary's answers on ``device``, with what was loaded and how long it took."""
    from matchminer_ai.matching import decision_model as dm

    settings = {**dm.decision_settings(), "device": device, "self_check": "off"}
    if dtype:
        settings["dtype"] = dtype
    started = time.monotonic()
    model = dm.load_decision_model(settings)
    loaded = time.monotonic()
    answers = dm.canary_answers(model)
    scored = time.monotonic()
    info = {"device": device, "dtype": dm.resolve_dtype(device, str(settings["dtype"])),
            "load_seconds": round(loaded - started, 1), "score_seconds": round(scored - loaded, 1)}
    del model
    dm.clear_decision_model_cache()
    _release()
    return answers, info


def compare_decisions(target: list[dict[str, float]], reference: list[dict[str, float]]) -> dict[str, Any]:
    from matchminer_ai.matching import decision_model as dm

    tolerance = float(dm._canary()["tolerance"])
    recorded = dm.recorded_canary_answers(dm.model_identity(dm.decision_settings()))
    distance, where = dm.canary_distance(target, reference)
    flips = sum((t[name] >= 0.5) != (r[name] >= 0.5) for t, r in zip(target, reference) for name in r)
    report: dict[str, Any] = {
        "questions": sum(len(r) for r in reference), "tolerance": tolerance,
        "device_vs_cpu": {"max_logit_distance": round(distance, 4), "worst": where, "answers_crossing_0.5": flips},
    }
    passed = distance <= tolerance
    if recorded is not None:
        for name, answers in (("device_vs_recorded", target), ("cpu_vs_recorded", reference)):
            d, w = dm.canary_distance(answers, recorded)
            report[name] = {"max_logit_distance": round(d, 4), "worst": w}
        passed = passed and report["device_vs_recorded"]["max_logit_distance"] <= tolerance
    report["passed"] = passed
    return report


def embeddings(device: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The fabricated patients' and cohorts' TrialSpace vectors on ``device``."""
    from matchminer_ai.config import load_default_preset
    from matchminer_ai.embedding import inference

    config = {**load_default_preset().embedding, "device": device}
    started = time.monotonic()
    patients, _ = inference.generate_embeddings(PATIENTS, embedding_config=config, entity_type="patient")
    cohorts, _ = inference.generate_embeddings(COHORTS, embedding_config=config, entity_type="trial")
    info = {"device": device, "seconds": round(time.monotonic() - started, 1)}
    inference._get_embedding_model.cache_clear()
    _release()
    return np.asarray(patients, dtype=np.float64), np.asarray(cohorts, dtype=np.float64), info


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def compare_embeddings(target: tuple[np.ndarray, np.ndarray], reference: tuple[np.ndarray, np.ndarray]) -> dict:
    cosines = np.concatenate([_cosines(t, r) for t, r in zip(target, reference)])

    def similarities(patients, cohorts):
        unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)  # noqa: E731
        return unit(patients) @ unit(cohorts).T

    on_target, on_reference = similarities(*target), similarities(*reference)
    same_top = int((on_target.argmax(axis=1) == on_reference.argmax(axis=1)).sum())
    same_order = int(sum((np.argsort(-t) == np.argsort(-r)).all() for t, r in zip(on_target, on_reference)))
    expected = int((on_reference.argmax(axis=1) == np.arange(len(PATIENTS))).sum())
    return {"vectors": int(cosines.size), "min_cosine": round(float(cosines.min()), 6),
            "mean_cosine": round(float(cosines.mean()), 6), "min_cosine_required": MIN_COSINE,
            "max_similarity_change": round(float(np.abs(on_target - on_reference).max()), 6),
            "patients": len(PATIENTS), "same_closest_cohort": same_top, "same_cohort_order": same_order,
            "cpu_closest_cohort_is_the_intended_one": expected,
            "passed": bool(cosines.min() >= MIN_COSINE and same_top == len(PATIENTS))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=AUTO, help="the device to check, e.g. mps, xpu or cuda:1 (default "
                        "auto: CUDA, else Apple silicon, else an Intel GPU)")
    parser.add_argument("--reference", default="cpu", help="the device to compare with (default %(default)s)")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"),
                        help="the decision model's dtype on both devices (default: the preset's, auto)")
    parser.add_argument("--skip-decision", action="store_true", help="check TrialSpace only")
    parser.add_argument("--skip-embedding", action="store_true", help="check the decision model only")
    parser.add_argument("--output", type=Path, help="write the report here (JSON)")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    if device == resolve_device(args.reference):
        parser.error(f"--device resolves to {device}, the reference device: nothing to compare (name one, e.g. mps)")
    report: dict[str, Any] = {"environment": environment(device), "reference": args.reference}
    if not args.skip_decision:
        print(f"decision model on {device} ...", flush=True)
        target, target_info = decision_answers(device, args.dtype)
        print(f"decision model on {args.reference} ...", flush=True)
        reference, reference_info = decision_answers(args.reference, args.dtype)
        report["decision_model"] = {**compare_decisions(target, reference), "runs": [target_info, reference_info]}
    if not args.skip_embedding:
        print(f"TrialSpace on {device} ...", flush=True)
        *target_vectors, target_info = embeddings(device)
        print(f"TrialSpace on {args.reference} ...", flush=True)
        *reference_vectors, reference_info = embeddings(args.reference)
        report["trialspace"] = {**compare_embeddings(tuple(target_vectors), tuple(reference_vectors)),
                                "runs": [target_info, reference_info]}
    report["passed"] = all(report[k]["passed"] for k in ("decision_model", "trialspace") if k in report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if "decision_model" in report:
        d = report["decision_model"]
        line = (f"decision model: {d['questions']} answers; {device} vs {args.reference} at most "
                f"{d['device_vs_cpu']['max_logit_distance']} in log-odds, {d['device_vs_cpu']['answers_crossing_0.5']} "
                f"crossing 0.5")
        if "device_vs_recorded" in d:
            line += f"; {device} vs recorded {d['device_vs_recorded']['max_logit_distance']}"
        print(f"{line} (tolerance {d['tolerance']}): {'PASS' if d['passed'] else 'FAIL'}")
    if "trialspace" in report:
        t = report["trialspace"]
        print(f"TrialSpace: {t['vectors']} vectors, cosine with {args.reference} min {t['min_cosine']} (needs "
              f"{MIN_COSINE}); closest cohort the same for {t['same_closest_cohort']} of {t['patients']} patients: "
              f"{'PASS' if t['passed'] else 'FAIL'}")
    print("PASS" if report["passed"] else "FAIL", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
