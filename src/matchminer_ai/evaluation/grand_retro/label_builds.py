"""Stage ``label_builds``: which build of the teacher served each distillation-fidelity match label.

The run's teacher labels came from two builds of the same model, its FP8 and NVFP4 quantizations (the run note on
serving), while each stage's settings name only one. For ``fidelity_rankers`` too (user, 2026-12-26: "you can spin
up an RTX Pro 6000 x 2 spot VM on GCP and run the nemotron 120B VL language model only nvidia nvfp4 quant on it and
use that to speed up labeling"), whose settings name the FP8 build. The teacher pool keeps, in each label record,
the model its server reported (``served_model.id``) and the endpoint it came from.

This stage reads the match labels of ``fidelity_trials`` (the earlier labels: TrialSpace's candidates) and of
``fidelity_rankers`` (the pairs only EmbeddingGemma 2 found, and the agreement pairs labeled a second time) once:
they are multi-GB files on a slow shared mount, so the analysis reads this stage's summary, not them. It keeps each
pair's build and tallies:

- per label set, the labels each build served: the earlier labels, the new labels, and the agreement pairs' second
  labels;
- the share of reasonable-consideration answers per build in each set;
- on the agreement pairs (labeled in both runs), the two labelings' agreement (``fidelity_rankers.agreement``)
  overall, when both labels came from the same build or from different builds, and per (first, second) build pair.

Builds were assigned by server availability (whichever server had capacity when a request was ready), not at random,
so the by-build rates describe the labels; they do not estimate an effect of the build.

``builds.parquet`` (pair ids: PHI) stays in the stage folder; ``metrics/metrics.json`` holds counts and rates only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .common import (
    FIDELITY_RANKERS,
    FIDELITY_TRIALS,
    LABEL_BUILDS,
    log,
    receipt_id,
    stage,
    stage_dir,
    write_json,
    write_parquet,
)

REVISION = 1
#: The build of a label record that names no served model.
NOT_RECORDED = "(not recorded)"
#: The label sets tallied: the earlier labels, the new labels, and the agreement pairs' first and second labels.
SETS = ("earlier", "new", "agreement_first", "agreement_second")


def read_builds(folder: Path) -> pd.DataFrame:
    """(patient_id, cohort_id, build, endpoint) of each record of a match label folder's ``labels.jsonl``, streamed
    (only these fields are kept); one record per pair."""
    rows = []
    with (Path(folder) / "labels.jsonl").open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            served = record.get("served_model") or {}
            rows.append((record["patient_id"], record["cohort_id"], served.get("id") or NOT_RECORDED,
                         record.get("endpoint") or NOT_RECORDED))
    frame = pd.DataFrame(rows, columns=["patient_id", "cohort_id", "build", "endpoint"])
    if frame.duplicated(["patient_id", "cohort_id"]).any():
        raise ValueError(f"{Path(folder).name}: a pair has more than one label record")
    return frame


def _yes(scores: dict, keys) -> dict:
    keys = list(keys)
    yes = sum(scores[k]["answers"]["reasonableness"] == "yes" for k in keys)
    return dict(pairs=len(keys), reasonable=int(yes), share=yes / len(keys) if keys else None)


def tally(earlier: pd.DataFrame, current: pd.DataFrame, first: dict, second: dict) -> dict:
    """Counts and agreement by build. ``earlier``/``current``: read_builds of the earlier and the new label folder;
    ``first``/``second``: their teacher scores ((patient_id, cohort_id) -> {answers, score})."""
    from .fidelity_rankers import agreement

    built = {"earlier": dict(zip(zip(earlier.patient_id, earlier.cohort_id), earlier.build)),
             "current": dict(zip(zip(current.patient_id, current.cohort_id), current.build))}
    for name, scores in (("earlier", first), ("current", second)):
        if set(built[name]) != set(scores):
            raise ValueError(f"The {name} label records and scores name different pairs")
    both = sorted(set(first) & set(second))
    keys = {"earlier": sorted(first), "new": sorted(set(second) - set(first)), "agreement_first": both,
            "agreement_second": both}
    build_of = {"earlier": built["earlier"], "new": built["current"], "agreement_first": built["earlier"],
                "agreement_second": built["current"]}
    scores_of = {"earlier": first, "new": second, "agreement_first": first, "agreement_second": second}
    builds = sorted(set(built["earlier"].values()) | set(built["current"].values()))
    sets = {}
    for name in SETS:
        by = {b: [k for k in keys[name] if build_of[name][k] == b] for b in builds}
        sets[name] = dict(pairs=len(keys[name]), builds={b: _yes(scores_of[name], ks) for b, ks in by.items() if ks})
    pairs_of = {}
    for k in both:
        pairs_of.setdefault((built["earlier"][k], built["current"][k]), []).append(k)
    same = [k for k in both if built["earlier"][k] == built["current"][k]]
    different = [k for k in both if built["earlier"][k] != built["current"][k]]
    return dict(builds=builds, sets=sets,
                agreement=dict(all=agreement(first, second, both),
                               same_build=agreement(first, second, same),
                               different_build=agreement(first, second, different),
                               by_builds=[dict(first=b1, second=b2, **agreement(first, second, ks))
                                          for (b1, b2), ks in sorted(pairs_of.items())]))


def build_label_builds(root) -> dict:
    from .fidelity import teacher_scores

    out = stage_dir(root, LABEL_BUILDS)
    upstream = {name: receipt_id(root, name) for name in (FIDELITY_TRIALS, FIDELITY_RANKERS)}
    identity = {"upstream": upstream, "revision": REVISION}

    def work():
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        folders = {name: stage_dir(root, name) / "labels" / "match" for name in (FIDELITY_TRIALS, FIDELITY_RANKERS)}
        frames = {}
        for name, folder in folders.items():
            log(f"Label builds: reading {name}'s match labels")
            frames[name] = read_builds(folder)
            log(f"Label builds: {name}: {frames[name].build.value_counts().to_dict()}")
        metrics = dict(source="grand_retro", evaluation="label_builds",
                       **tally(frames[FIDELITY_TRIALS], frames[FIDELITY_RANKERS],
                               teacher_scores(folders[FIDELITY_TRIALS]), teacher_scores(folders[FIDELITY_RANKERS])))
        write_parquet(pd.concat([f.assign(stage=name) for name, f in frames.items()], ignore_index=True),
                      out / "builds.parquet")
        write_json(metrics, out / "metrics" / "metrics.json")
        counts = {name: s["pairs"] for name, s in metrics["sets"].items()}
        return ["metrics/metrics.json", "builds.parquet"], counts

    return stage(root, LABEL_BUILDS, identity, work, upstream=upstream)
