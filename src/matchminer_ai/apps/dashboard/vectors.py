"""TrialSpace vectors of the dashboard's real trial cohorts, made by exactly the encoder of the round in use.

The synthetic patients' vectors are the round's own (``patients.npy``); a real cohort is embedded once with the
round's encoder (identity-checked by ``core.encoder``) from its key criteria with the cohort prompt, as
training's mining embeds corpus cohorts. Vectors are kept per encoder identity and cohort text, so a later
round (a new encoder) re-embeds everything and an unchanged cohort is never embedded twice. They are written
owner-only next to the store: they derive from confidential protocol text.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np

from .core.cache import text_key

BATCH = 8


def cohort_text_key(text: str) -> str:
    from matchminer_ai.embedding.trialspace_contract import COHORT_PROMPT

    return text_key("cohort", COHORT_PROMPT, text.strip())


def read_vectors(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """(encoder identity, {cohort text key: vector}) of a cohort vectors file."""
    with np.load(path, allow_pickle=False) as data:
        return (json.loads(str(data["identity"])),
                dict(zip(data["keys"].tolist(), np.asarray(data["vectors"], dtype=np.float32))))


def write_vectors(path: Path, vectors: dict[str, np.ndarray], identity: dict, mode: int = 0o600):
    """Write a cohort vectors file atomically: keys (``cohort_text_key``), vectors and the encoder identity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(vectors)
    matrix = np.stack([vectors[k] for k in keys]) if keys else np.zeros((0, 0), np.float32)
    fd, temporary = tempfile.mkstemp(prefix=".cohort_vectors.", suffix=".npz", dir=path.parent)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, keys=np.array(keys), vectors=matrix, identity=np.array(json.dumps(identity)))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class CohortVectors:
    def __init__(self, directory: Path, identity: dict | None):
        self.directory = Path(directory)
        self.identity = identity
        self.key = text_key(identity)[:16] if identity else None
        self.lock = threading.Lock()
        self.vectors: dict[str, np.ndarray] = {}
        self.state = "no round" if identity is None else "not embedded"
        self.error: str | None = None
        self._matrix: tuple[tuple, list[str], np.ndarray] | None = None
        if self.key:
            self._load()

    @property
    def path(self) -> Path:
        return self.directory / f"cohort_vectors_{self.key}.npz"

    def _load(self):
        if not self.path.exists():
            return
        try:
            identity, vectors = read_vectors(self.path)
            if identity == self.identity:
                self.vectors = vectors
        except (OSError, ValueError, KeyError) as exc:
            self.error = f"could not read {self.path.name}: {exc}"

    def seed_from(self, path: Path) -> tuple[int, str | None]:
        """Take the vectors of a published file (this class's own format: ``write_vectors``) when this encoder made
        them: (vectors added, why none were taken). Cohorts it lacks are embedded as usual."""
        if not self.key:
            return 0, "no TrialSpace round"
        try:
            identity, vectors = read_vectors(path)
        except (OSError, ValueError, KeyError) as exc:
            return 0, f"could not read it ({type(exc).__name__})"
        if identity != self.identity:
            return 0, "made by another encoder than this round's"
        added = 0
        with self.lock:
            for key, vector in vectors.items():
                if key not in self.vectors:
                    self.vectors[key] = vector
                    added += 1
            self._matrix = None
        return added, None

    def _save(self):
        write_vectors(self.path, self.vectors, self.identity)

    def missing(self, store: dict, extra=()) -> list[tuple[str, str]]:
        """(text key, text) of every store cohort without a vector, dashboard cohorts first, then of the ``extra``
        texts (edited cohorts and subcohorts, ``trial_management``)."""
        todo, seen = [], set()
        texts = [c["key"] for c in sorted(store["cohorts"].values(), key=lambda c: not c["primary"])]
        for text in [*texts, *extra]:
            key = cohort_text_key(text)
            if key not in self.vectors and key not in seen:
                seen.add(key)
                todo.append((key, text))
        return todo

    def embed(self, store: dict, encoder, progress=None, extra=()) -> dict:
        """Embed every cohort that has no vector yet; saved every few batches so a restart keeps the work."""
        from matchminer_ai.embedding.trialspace_contract import COHORT_PROMPT

        todo = self.missing(store, extra)
        if progress:
            progress(0, len(todo), "starting the TrialSpace encoder" if todo else "all cohorts embedded")
        self.state = "embedding" if todo else "ready"
        try:
            for start in range(0, len(todo), BATCH):
                part = todo[start:start + BATCH]
                vectors = encoder.encode([text for _, text in part], COHORT_PROMPT)
                with self.lock:
                    for (key, _), vector in zip(part, vectors):
                        self.vectors[key] = np.asarray(vector, dtype=np.float32)
                    self._matrix = None
                if (start // BATCH) % 10 == 9 or start + BATCH >= len(todo):
                    with self.lock:
                        self._save()
                if progress:
                    progress(min(start + BATCH, len(todo)), len(todo), "embedding trial cohorts")
        except Exception as exc:
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            raise
        self.state, self.error = "ready", None
        return {"embedded": len(todo), "total": len(self.vectors)}

    def matrix(self, store: dict, cohort_ids: list[str], key_of=None, revision=None) -> tuple[list[str], np.ndarray]:
        """The embedded cohorts among ``cohort_ids`` (in order) and their vectors as one matrix; ``key_of`` gives a
        cohort's current key criteria (default: the store's), ``revision`` what they depend on."""
        signature = (store["built_at"], len(self.vectors), revision, tuple(cohort_ids))
        key_of = key_of or (lambda cid: store["cohorts"][cid]["key"])
        with self.lock:
            if self._matrix and self._matrix[0] == signature:
                return self._matrix[1], self._matrix[2]
            ids, rows = [], []
            for cid in cohort_ids:
                vector = self.vectors.get(cohort_text_key(key_of(cid)))
                if vector is not None:
                    ids.append(cid)
                    rows.append(vector)
            matrix = np.stack(rows) if rows else np.zeros((0, 1), np.float32)
            self._matrix = (signature, ids, matrix)
            return ids, matrix

    def vector(self, text: str) -> np.ndarray | None:
        """The vector of a cohort's key criteria (its current ones: ``DashState.cohort``), if embedded."""
        return self.vectors.get(cohort_text_key(text))

    def describe(self, store: dict | None = None) -> dict:
        out = {"state": self.state, "error": self.error, "vectors": len(self.vectors), "file": self.path.name if self.key else None}
        if store is not None:
            out["missing"] = len(self.missing(store))
        return out
