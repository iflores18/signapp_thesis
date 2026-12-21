"""Signer-group cross-validation: which signers each fold trains, validates and
tests on.

The protocol (decided 2026-12-20)
---------------------------------
The 26 signers are split into K = 5 disjoint groups. Fold i tests on group i,
validates on group (i + 1) mod K, and trains on the other K - 2 groups. Every
signer is therefore tested exactly once, and neither the test nor the validation
signers are ever seen in training: model selection (early stopping, best
checkpoint) happens under the same unseen-signer condition the test measures.

Groups rather than single signers, because signers contributed very different
amounts: most recorded about 10 clips per sign, but P_30 and P_31 about one,
P_02 four and P_23 one for most signs. Leaving one of those out alone would give
a test accuracy from 9 or 10 clips.

How the groups are built
------------------------
`assign_groups` is deterministic (no random seed): signers are placed greedily,
largest first, then improved by pairwise swaps until no swap makes the groups
more alike. "Alike" means each group holds about the same number of clips of
every sign (sum of squared deviations from the per-sign mean), which also
balances totals and spreads the signers who skipped a sign. Group sizes differ
by at most one signer. Small signers are not forced apart: P_30 and P_31 (19
clips together) can share a group, which then simply has one more signer.

The assignment is written once to `dataset_stats/folds.json` by
`scripts/dataset_stats.py` and committed. Training reads that file and never
recomputes it, so a fold means the same signers for every run.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

FOLDS_FORMAT = "signapp-folds/1"
N_FOLDS = 5
ROLES = ("train", "val", "test")


def signer_label_counts(signers: Sequence[str], labels: Sequence[int], n_classes: int):
    """(sorted signer ids, counts [n_signers, n_classes]) from per-clip ids."""
    names = sorted(set(signers))
    index = {s: i for i, s in enumerate(names)}
    counts = np.zeros((len(names), n_classes), dtype=np.int64)
    for signer, label in zip(signers, labels):
        counts[index[signer], int(label)] += 1
    return names, counts


def _imbalance(group_counts: np.ndarray) -> float:
    """Sum over groups and signs of the squared deviation from the per-sign mean."""
    return float(((group_counts - group_counts.mean(axis=0)) ** 2).sum())


def assign_groups(signers: Sequence[str], counts: np.ndarray, n_groups: int = N_FOLDS) -> List[List[str]]:
    """Split signers into `n_groups` disjoint groups with similar per-sign clip counts.

    counts[i, c] is the number of clips of class c by signers[i]. Deterministic:
    the same input always gives the same groups. Returns the groups, each sorted,
    in a canonical order (by their first signer)."""
    signers = list(signers)
    counts = np.asarray(counts, dtype=np.int64)
    if len(signers) != len(counts):
        raise ValueError("signers and counts disagree on the number of signers")
    if len(set(signers)) != len(signers):
        raise ValueError("signer ids must be unique")
    if not 2 <= n_groups <= len(signers):
        raise ValueError(f"need 2 <= n_groups <= {len(signers)} signers, got {n_groups}")
    # Canonical order, so ties between equally good moves never depend on the
    # order the signers were passed in.
    order = sorted(range(len(signers)), key=lambda i: signers[i])
    signers, counts = [signers[i] for i in order], counts[order]

    capacity = -(-len(signers) // n_groups)              # ceil: sizes differ by <= 1
    n_full = len(signers) - (capacity - 1) * n_groups    # groups that get `capacity`
    caps = [capacity] * n_full + [capacity - 1] * (n_groups - n_full)

    # Greedy: largest signer first, into the group where it hurts balance least.
    order = sorted(range(len(signers)), key=lambda i: (-counts[i].sum(), signers[i]))
    member = np.full(len(signers), -1)
    group_counts = np.zeros((n_groups, counts.shape[1]), dtype=np.int64)
    sizes = [0] * n_groups
    for i in order:
        best, best_cost = None, None
        for g in range(n_groups):
            if sizes[g] >= caps[g]:
                continue
            group_counts[g] += counts[i]
            cost = _imbalance(group_counts)
            group_counts[g] -= counts[i]
            if best_cost is None or cost < best_cost - 1e-9:
                best, best_cost = g, cost
        member[i] = best
        group_counts[best] += counts[i]
        sizes[best] += 1

    # Improve by the best pairwise swap until none helps (sizes are unchanged).
    current = _imbalance(group_counts)
    while True:
        best_swap, best_cost = None, current
        for a in range(len(signers)):
            for b in range(a + 1, len(signers)):
                ga, gb = member[a], member[b]
                if ga == gb:
                    continue
                delta = counts[b] - counts[a]
                group_counts[ga] += delta
                group_counts[gb] -= delta
                cost = _imbalance(group_counts)
                group_counts[ga] -= delta
                group_counts[gb] += delta
                if cost < best_cost - 1e-9:
                    best_swap, best_cost = (a, b), cost
        if best_swap is None:
            break
        a, b = best_swap
        delta = counts[b] - counts[a]
        group_counts[member[a]] += delta
        group_counts[member[b]] -= delta
        member[a], member[b] = member[b], member[a]
        current = best_cost

    groups = [sorted(signers[i] for i in range(len(signers)) if member[i] == g)
              for g in range(n_groups)]
    return sorted(groups, key=lambda group: group[0])


def fold_roles(groups: Sequence[Sequence[str]]) -> Dict[str, Dict[str, List[str]]]:
    """Fold i: test = group i, val = group (i + 1) mod K, train = the rest."""
    k = len(groups)
    folds = {}
    for i in range(k):
        val = (i + 1) % k
        train = sorted(s for g in range(k) if g not in (i, val) for s in groups[g])
        folds[str(i)] = {"train": train, "val": sorted(groups[val]), "test": sorted(groups[i])}
    return folds


def build_folds(signers: Sequence[str], labels: Sequence[int], label_names: Sequence[str],
                n_folds: int = N_FOLDS) -> dict:
    """The folds.json document for per-clip signer ids and labels."""
    names, counts = signer_label_counts(signers, labels, len(label_names))
    groups = assign_groups(names, counts, n_folds)
    index = {s: i for i, s in enumerate(names)}
    group_counts = [counts[[index[s] for s in group]].sum(axis=0) for group in groups]
    return {
        "format": FOLDS_FORMAT,
        "description": ("Signer-group cross-validation. Fold i tests on group i, validates on "
                        "group (i + 1) mod n_folds and trains on the rest. Groups are balanced "
                        "by per-sign clip counts (folds.assign_groups, deterministic)."),
        "n_folds": n_folds,
        "n_signers": len(names),
        "n_clips": int(counts.sum()),
        "labels": list(label_names),
        "groups": {str(g): group for g, group in enumerate(groups)},
        "group_clip_counts": {
            str(g): {"total": int(c.sum()), **{label_names[j]: int(c[j]) for j in range(len(label_names))}}
            for g, c in enumerate(group_counts)
        },
        "folds": fold_roles(groups),
    }


def load_folds(path) -> dict:
    """Read and check a folds.json written by `build_folds`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; create it with `python scripts/dataset_stats.py`")
    folds = json.loads(path.read_text(encoding="utf-8"))
    if folds.get("format") != FOLDS_FORMAT:
        raise ValueError(f"{path}: format {folds.get('format')!r}, expected {FOLDS_FORMAT!r}")
    seen = [s for group in folds["groups"].values() for s in group]
    if len(seen) != len(set(seen)):
        raise ValueError(f"{path}: a signer is in more than one group")
    for name, roles in folds["folds"].items():
        sets = [set(roles[r]) for r in ROLES]
        if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
            raise ValueError(f"{path}: fold {name} shares a signer between train, val and test")
        if set().union(*sets) != set(seen):
            raise ValueError(f"{path}: fold {name} does not cover every signer")
    return folds


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
