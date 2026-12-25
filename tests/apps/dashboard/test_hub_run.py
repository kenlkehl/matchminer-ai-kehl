"""Synthetic mode's run built from its published dataset (``apps.dashboard.hub_run``), over a fabricated dataset laid
out as mmai-synthetic-1226 is (zstd JSON-lines corpus shards, parquet tables), with a fake encoder: no download and
no model."""
from __future__ import annotations

import json

import numpy as np
import pytest

from .conftest import COHORTS, PATIENTS, criteria_text, items, unit

REVISION = "1" * 40
TRIALSPACE_REVISION = "7b1cdebf2e9b65ed261113948fa187b0e9da886e"


def write_shard(path, rows):
    import pyarrow as pa

    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.CompressedOutputStream(pa.OSFile(str(path), "wb"), "zstd") as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def published_dataset(root):
    """The dataset files the app reads, in the published layout."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    corpus = root / "trialspace" / "trialspace_corpus"
    write_shard(corpus / "patients-00000.jsonl.zst",
                [{"id": pid, "text": key, "boilerplate": bp, "split": "train", "source_trial_id": trial,
                  "source_split": "train"} for pid, key, bp, _, trial, _ in PATIENTS])
    write_shard(corpus / "cohorts-00000.jsonl.zst",
                [{"id": cid, "trial_id": trial, "source": source, "cohort_name": name,
                  "text": criteria_text(lines, False), "boilerplate": criteria_text(lines, True), "items": items(lines),
                  "split": "train", "source_split": "train"} for cid, trial, source, name, lines in COHORTS])
    write_shard(corpus / "source_trial_pairs-00000.jsonl.zst",
                [{"patient_id": "patient_a", "cohort_id": "NCT00000001-cohort-0"}])
    (root / "trials").mkdir(parents=True)
    pq.write_table(pa.table({"nct_id": ["NCT00000001", "NCT00000002"], "phases": ['["PHASE2"]', '["PHASE3"]'],
                             "overall_status": ["RECRUITING", "COMPLETED"]}),
                   root / "trials/ctgov_sample_trials.parquet")
    pq.write_table(pa.table({"nct_id": ["NCT00000001", "NCT00000002"], "title": ["Lung trial", "Breast trial"],
                             "brief_summary": ["A summary.", ""], "detailed_description": ["", ""]}),
                   root / "trials/ctgov_trials_with_cohorts.parquet")
    (root / "summaries").mkdir()
    pq.write_table(pa.table({"patient_id": [p[0] for p in PATIENTS], "patient_class": [p[3] for p in PATIENTS],
                             "nct_id": [p[4] for p in PATIENTS], "cohort_trial_id": [p[5] for p in PATIENTS]}),
                   root / "summaries/synthetic_patient_metadata.parquet")
    (root / "patients").mkdir()
    pq.write_table(pa.table({"patient_id": ["patient_a"], "date": ["2024-01-01"], "event_type": ["clinic_note"],
                             "synthetic_note": ["A note."]}), root / "patients/all_synthetic_notes.parquet")
    return root


@pytest.fixture
def published(tmp_path, monkeypatch, site_config):
    from matchminer_ai.apps.dashboard import hub_run

    root = published_dataset(tmp_path / "published")
    site_config.write_text(site_config.read_text() + "  synthetic_run: "
                           f"hf://datasets/example-org/example-run@{REVISION}\n")
    def hub_path(ref):
        path = root / ref.path
        if not path.exists():
            raise FileNotFoundError(ref.path)
        return path

    monkeypatch.setattr(hub_run, "hub_path", hub_path)
    monkeypatch.setattr(hub_run, "published_trialspace", lambda: ("ksg-dfci/TrialSpace-1226", TRIALSPACE_REVISION))
    calls = []

    def encode(settings, texts, prompt, log, chunk=8192):
        calls.append((settings.model, prompt, len(texts)))
        return np.stack([unit(len(t) + 7 * i) for i, t in enumerate(texts)])

    monkeypatch.setattr(hub_run, "_encode", encode)
    return {"root": root, "calls": calls}


def test_the_published_run_becomes_a_run_folder_the_app_accepts(published, tmp_path):
    from matchminer_ai.apps.dashboard import hub_run
    from matchminer_ai.apps.dashboard.core.cache import JSONCache
    from matchminer_ai.apps.dashboard.core.corpus import Corpus
    from matchminer_ai.apps.dashboard.core.vectors import encoder_settings, select_round
    from matchminer_ai.apps.dashboard.settings import DashSettings
    from matchminer_ai.apps.dashboard.state import make_builder

    settings = DashSettings(mode="synthetic", store_dir=tmp_path / "data" / "no_phi" / "store", device="cpu",
                            embedding_caches=(tmp_path / "hf",), embedding_python=tmp_path / "missing-python")
    assert settings.synthetic_run == (tmp_path / "data" / "no_phi" / "synthetic_runs"
                                      / f"example-org--example-run--{REVISION}")
    record = hub_run.prepare(settings, log=lambda *_: None)
    assert record["dataset"] == f"hf://datasets/example-org/example-run@{REVISION}"
    assert [c[1:] for c in published["calls"]] == [("patient_summary", len(PATIENTS)), ("this_space", len(COHORTS))]

    # The round checks the app makes: the published TrialSpace (a Hub model) made round 3 from exactly these rows.
    corpus = Corpus(settings.path("corpus"), settings.path("patient_metadata"), JSONCache(tmp_path / "cache"))
    info, skipped = select_round(settings.path("trialspace"), corpus)
    assert skipped == [] and info.number == hub_run.ROUND
    assert (info.model.kind, info.model.model, info.model.revision) == (
        "hub", "ksg-dfci/TrialSpace-1226", TRIALSPACE_REVISION)
    assert encoder_settings(info, cache_dir=None)[1]  # the query encoder rebuilds the same identity
    assert corpus.meta["patient_a"]["cls"] == "positive"
    assert settings.path("notes").resolve() == (published["root"] / "patients/all_synthetic_notes.parquet").resolve()
    store = make_builder(settings).build()
    assert store["counts"]["trials"] == 2 and store["trials"]["NCT00000001"]["short_title"] == "Lung trial"

    # A restart reuses the folder.
    assert hub_run.prepare(settings, log=lambda *_: None)["corpus"] == record["corpus"]
    assert len(published["calls"]) == 2


def test_round_encoder_settings_are_training_minings():
    """The vectors are made as training's mining makes a round's (same encoder identity)."""
    pytest.importorskip("sklearn")
    from matchminer_ai.apps.dashboard.hub_run import round_encoder_settings
    from matchminer_ai.embedding.encoder import encoder_identity
    from matchminer_ai.training.trialspace import mine, mining

    args = mine.parser().parse_args(["--corpus", "corpus", "--output", "out", "--model", "ksg-dfci/TrialSpace-1226",
                                     "--revision", TRIALSPACE_REVISION, "--devices", "cpu"])
    assert encoder_identity(mining.encoder_settings(args)) == encoder_identity(
        round_encoder_settings("ksg-dfci/TrialSpace-1226", TRIALSPACE_REVISION, "cuda:0"))


def test_published_round_vectors_are_linked_not_embedded(published, tmp_path):
    """A dataset that publishes the run's round vectors (with the mining manifest naming these corpus rows) is not
    embedded again."""
    from matchminer_ai.apps.dashboard import hub_run
    from matchminer_ai.apps.dashboard.core.cache import JSONCache
    from matchminer_ai.apps.dashboard.core.corpus import Corpus
    from matchminer_ai.apps.dashboard.core.vectors import select_round
    from matchminer_ai.apps.dashboard.settings import DashSettings
    from matchminer_ai.labeling.corpus import load_corpus
    from matchminer_ai.labeling.files import digest

    from .conftest import DIM, encoder_identity_for, write_jsonl

    staging = tmp_path / "corpus"  # the published rows, to name them in the published manifest
    write_jsonl(staging / "patients.jsonl", [json.loads(line) for line in _lines(published["root"], "patients")])
    write_jsonl(staging / "cohorts.jsonl", [json.loads(line) for line in _lines(published["root"], "cohorts")])
    patients, cohorts = load_corpus(staging)
    mining = published["root"] / "trialspace" / f"trialspace_round{hub_run.ROUND}" / "mining"
    mining.mkdir(parents=True)
    np.save(mining / "patients.npy", np.stack([unit(i, DIM) for i in range(len(patients))]))
    np.save(mining / "cohorts.npy", np.stack([unit(50 + i, DIM) for i in range(len(cohorts))]))
    (mining / "manifest.json").write_text(json.dumps({
        "corpus": "the-run-corpus-receipt", "dimension": DIM, "patients": digest(patients), "cohorts": digest(cohorts),
        "encoder": encoder_identity_for("0" * 64, None)}))  # the fit's receipt id, as training names a fitted model

    settings = DashSettings(mode="synthetic", store_dir=tmp_path / "data" / "no_phi" / "store", device="cpu",
                            embedding_caches=(tmp_path / "hf",), embedding_python=tmp_path / "missing-python")
    hub_run.prepare(settings, log=lambda *_: None)
    assert published["calls"] == []
    corpus = Corpus(settings.path("corpus"), settings.path("patient_metadata"), JSONCache(tmp_path / "cache"))
    info, skipped = select_round(settings.path("trialspace"), corpus)
    assert skipped == [] and info.model.kind == "hub" and info.shapes["patients.npy"] == [len(PATIENTS), DIM]


def _lines(root, name):
    import pyarrow as pa

    shard = root / "trialspace" / "trialspace_corpus" / f"{name}-00000.jsonl.zst"
    with pa.CompressedInputStream(pa.OSFile(str(shard), "rb"), "zstd") as stream:
        return [line for line in stream.read().decode().splitlines() if line.strip()]


def test_another_trial_set_from_a_cohort_table_and_trial_tables(dataset, tmp_path):
    """Synthetic mode's trials from the site config's trial_cohorts (the pipeline's cohort table, text columns only,
    as published) and trial_tables (merged by nct_id), instead of the run's own."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from matchminer_ai.apps.dashboard.settings import DashSettings
    from matchminer_ai.apps.dashboard.state import make_builder

    criteria = "Inclusion criteria:\nMetastatic melanoma.\nExclusion criteria:\nPrior anti-PD-1."
    items = json.dumps([{"number": 1, "heading": "Inclusion criteria:", "text": "Metastatic melanoma.",
                         "criterion_type": "inclusion", "boilerplate": False}])
    rows = [("NCT00000009", 0, 2, "yes", "Arm A"), ("NCT00000009", 1, 2, "yes", "Arm B"),
            ("NCT00000010", 0, 1, "no", "All participants")]
    pq.write_table(pa.table({
        "cohort_trial_id": [f"{t}-ctgov-cohort-{n}" for t, n, *_ in rows], "trial_id": [r[0] for r in rows],
        "cohort_number": [str(r[1]) for r in rows], "cohort_count": [str(r[2]) for r in rows],
        "multiple_cohorts": [r[3] for r in rows], "cohort_name": [r[4] for r in rows],
        "cohort_eligibility_criteria": [criteria] * 3, "cohort_key_criteria": [criteria] * 3,
        "cohort_boilerplate_criteria": [""] * 3, "cohort_criteria_items": [items] * 3,
        "cohort_criteria_source": ["ctgov"] * 3, "cancer_treatment_trial": ["yes"] * 3}), tmp_path / "cohorts.parquet")
    pq.write_table(pa.table({"nct_id": ["NCT00000009", "NCT00000010"], "title": ["Melanoma A", "Melanoma B"],
                             "overall_status": ["RECRUITING", "COMPLETED"], "phases": ['["PHASE2"]', '["PHASE1"]'],
                             "last_update_post_date": ["2026-10-14", "2026-10-15"]}),
                   tmp_path / "trials.parquet")
    settings = DashSettings(mode="synthetic", synthetic_run=dataset["root"], store_dir=tmp_path / "store",
                            device="cpu", trial_cohorts=tmp_path / "cohorts.parquet",
                            trial_tables=(tmp_path / "trials.parquet",))
    store = make_builder(settings).build()
    assert sorted(store["trials"]) == ["NCT00000009", "NCT00000010"]
    trial = store["trials"]["NCT00000009"]
    assert (trial["short_title"], trial["status"], trial["is_open"]) == ("Melanoma A", "Recruiting", True)
    assert [store["cohorts"][c]["name"] for c in trial["cohort_ids"]] == ["Arm A", "Arm B"]
    assert store["cohorts"][trial["cohort_ids"][0]]["items"][0]["text"] == "Metastatic melanoma."
    # How current the trials are, from the tables themselves (the overview shows it, not the store's build time).
    assert store["data_dates"] == {"listings_as_of": "2026-10-15", "extracted": None, "oa_snapshot": None}


def test_published_trial_vectors_are_taken_only_from_the_same_encoder(tmp_path):
    """dashboard.synthetic.trial_vectors: a published cohort vectors file seeds the cohorts it covers when the
    round's encoder made it, and is ignored otherwise (those cohorts are then embedded as usual)."""
    import numpy as np

    from matchminer_ai.apps.dashboard.vectors import CohortVectors, cohort_text_key, write_vectors

    ours, theirs = {"model": "org/TrialSpace", "revision": "abc"}, {"model": "org/TrialSpace", "revision": "def"}
    key = cohort_text_key("Metastatic melanoma.")
    published = tmp_path / "cohort_vectors.npz"
    write_vectors(published, {key: np.ones(4, np.float32)}, ours, mode=0o644)
    vectors = CohortVectors(tmp_path / "store", ours)
    assert vectors.seed_from(published) == (1, None)
    store = {"cohorts": {"C1": {"key": "Metastatic melanoma.", "primary": True},
                         "C2": {"key": "Prior anti-PD-1.", "primary": True}}}
    assert [text for _, text in vectors.missing(store)] == ["Prior anti-PD-1."]
    other = CohortVectors(tmp_path / "other", theirs)
    taken, why = other.seed_from(published)
    assert taken == 0 and "another encoder" in why and not other.vectors


def test_a_corpus_from_newer_summaries_gets_vectors_both_the_local_app_and_a_space_accept(published, tmp_path,
                                                                                          site_config):
    """A corpus re-made from newer summaries (a New treatment reasonable line for one patient) is embedded with
    ``embed_corpus``: the local app's round checks accept the folder, and once corpus and vectors are published under
    other dataset paths (``dashboard.synthetic.dataset_paths``) a Space links them instead of embedding."""
    import shutil

    from matchminer_ai.apps.dashboard import hub_run
    from matchminer_ai.apps.dashboard.core.cache import JSONCache
    from matchminer_ai.apps.dashboard.core.corpus import Corpus
    from matchminer_ai.apps.dashboard.core.vectors import select_round
    from matchminer_ai.apps.dashboard.settings import DashSettings
    from matchminer_ai.training.trialspace import stage

    from .conftest import write_jsonl

    edition = tmp_path / "edition"
    corpus = edition / "trialspace_corpus"
    patients = [json.loads(line) for line in _lines(published["root"], "patients")]
    patients[0]["new_treatment"] = "Yes. Untreated new diagnosis."
    write_jsonl(corpus / "patients.jsonl", patients)
    write_jsonl(corpus / "cohorts.jsonl", [json.loads(line) for line in _lines(published["root"], "cohorts")])
    write_jsonl(corpus / "source_trial_pairs.jsonl", [json.loads(line) for line in _lines(published["root"],
                                                                                          "source_trial_pairs")])
    stage.write_receipt(corpus, "prepare", {"version": "test"}, ["patients.jsonl", "cohorts.jsonl",
                                                                 "source_trial_pairs.jsonl"])
    mining = edition / "trialspace" / f"trialspace_round{hub_run.ROUND}" / "mining"
    hub_run.embed_corpus(corpus, mining, device="cpu", log=lambda *_: None)
    assert [c[1:] for c in published["calls"]] == [("patient_summary", len(PATIENTS)), ("this_space", len(COHORTS))]
    local = Corpus(corpus, None, JSONCache(tmp_path / "cache-local"))
    info, skipped = select_round(edition / "trialspace", local)
    assert skipped == [] and info.number == hub_run.ROUND
    hub_run.embed_corpus(corpus, mining, device="cpu", log=lambda *_: None)  # complete: not embedded again
    assert len(published["calls"]) == 2

    # Published beside the run's own corpus and vectors.
    for name in hub_run.CORPUS_FILES:
        write_shard(published["root"] / "trialspace/trialspace_corpus_v2" / f"{name}-00000.jsonl.zst",
                    [json.loads(line) for line in (corpus / f"{name}.jsonl").read_text().splitlines()])
    target = published["root"] / "trialspace/trialspace_round3_v2/mining"
    target.mkdir(parents=True)
    for name in hub_run.VECTOR_FILES:
        shutil.copy(mining / name, target / name)
    site_config.write_text(site_config.read_text() + "  synthetic:\n    dataset_paths:\n"
                           "      corpus: trialspace/trialspace_corpus_v2\n"
                           "      vectors: trialspace/trialspace_round3_v2/mining\n")
    settings = DashSettings(mode="synthetic", store_dir=tmp_path / "data" / "no_phi" / "store", device="cpu",
                            embedding_caches=(tmp_path / "hf",), embedding_python=tmp_path / "missing-python")
    record = hub_run.prepare(settings, log=lambda *_: None)
    assert record["paths"]["corpus"] == "trialspace/trialspace_corpus_v2" and len(published["calls"]) == 2
    space = Corpus(settings.path("corpus"), settings.path("patient_metadata"), JSONCache(tmp_path / "cache"))
    info, skipped = select_round(settings.path("trialspace"), space)
    assert skipped == [] and info.number == hub_run.ROUND
    assert [row.get("new_treatment") for row in space.patients][:1] == ["Yes. Untreated new diagnosis."]


def test_run_paths_take_a_local_runs_folders_from_elsewhere(site_config, tmp_path):
    from matchminer_ai.apps.dashboard.settings import DashSettings

    edition = tmp_path / "data" / "no_phi" / "edition"
    site_config.write_text(site_config.read_text() + f"  synthetic_run: {tmp_path / 'data' / 'no_phi' / 'run'}\n"
                           f"  synthetic:\n    run_paths:\n      corpus: {edition / 'corpus'}\n"
                           f"      trialspace: {edition / 'trialspace'}\n")
    settings = DashSettings(mode="synthetic", store_dir=tmp_path / "data" / "no_phi" / "store", device="cpu")
    assert settings.path("corpus") == edition / "corpus" and settings.path("trialspace") == edition / "trialspace"
    assert settings.path("notes") == tmp_path / "data" / "no_phi" / "run" / "patient_summaries" / \
        "all_synthetic_notes.parquet"
    site_config.write_text(site_config.read_text().replace("      trialspace:", "      vectors:"))
    with pytest.raises(ValueError, match="unknown keys"):
        DashSettings(mode="synthetic", store_dir=tmp_path / "data" / "no_phi" / "store", device="cpu")
