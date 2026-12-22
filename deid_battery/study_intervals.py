"""Paired percentile intervals on ratios of sums, with optional Bonferroni limits."""

from __future__ import annotations

import csv

import numpy as np

from .study_multiplicity import joint_limits


def limits(draws, size=1):
    finite = draws[np.isfinite(draws)]
    tail = 0.025 / size
    return {
        "valid_draws": len(finite),
        "ci": np.quantile(finite, [tail, 1 - tail]).tolist() if len(finite) else None,
    }


def intervals(
    systems,
    matrices,
    *,
    pairs=(),
    family_size=None,
    joint_sites=None,
    replicates=10000,
    seed=20260821,
):
    names = list(systems)
    metrics = list(systems[names[0]]["rates"])
    if replicates < 1:
        raise ValueError("Invalid bootstrap size")
    if family_size is not None:
        if not pairs or family_size < 3 * len(pairs):
            raise ValueError(
                "Reserve at least three outcomes per contrast in the family"
            )
        if replicates * 0.025 / family_size < 10:
            raise ValueError(
                "Increase replicates for at least ten expected draws in each adjusted tail"
            )
    for a, b in pairs:
        if a == b or a not in names or b not in names:
            raise ValueError("Invalid contrast")
    # Keep one shared draw of note multiplicities across all sources and outcomes.
    matrix = np.concatenate([matrices[s] for s in names], axis=1)
    n = len(matrix)
    chunk = max(1, min(256, (32 * 1024**2) // (8 * n)))
    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1 / n)
    draws = np.empty((replicates, len(names), len(metrics)))
    for start in range(0, replicates, chunk):
        block = draws[start : start + chunk]
        weights = rng.multinomial(n, probabilities, size=len(block))
        totals = (weights @ matrix).reshape(len(block), len(names), len(metrics), 2)
        with np.errstate(invalid="ignore"):
            block[:] = totals[..., 0] / totals[..., 1]
    for i, source in enumerate(names):
        for j, metric in enumerate(metrics):
            systems[source]["rates"][metric].update(limits(draws[:, i, j]))
    contrasts = []
    for a, b in pairs:
        for j, metric in enumerate(metrics[:3]):
            left, right = [systems[s]["rates"][metric]["estimate"] for s in (a, b)]
            delta = draws[:, names.index(a), j] - draws[:, names.index(b), j]
            row = dict(
                a=a,
                b=b,
                metric=metric,
                difference=None if None in (left, right) else left - right,
                **limits(delta),
            )
            if family_size is not None:
                row["bonferroni_ci"] = (
                    limits(delta, family_size)["ci"]
                    if row["valid_draws"] == replicates
                    else None
                )
            contrasts.append(row)
    if joint_sites is not None:
        if not pairs or len({frozenset(pair) for pair in pairs}) != len(pairs):
            raise ValueError("Joint inference requires explicit, unique contrasts")
        samples = np.concatenate(
            [
                draws[:, names.index(a), :3] - draws[:, names.index(b), :3]
                for a, b in pairs
            ],
            axis=1,
        )
        estimates = np.array([r["difference"] for r in contrasts], dtype=float)
        ci, p, adj = joint_limits(estimates, samples, joint_sites)
        for i, row in enumerate(contrasts):
            row.update(
                max_standardized_ci=ci[i].tolist(),
                centered_bootstrap_p=float(p[i]),
                exploratory_bh_within_site=float(adj[i]),
            )
    return {
        **(
            {"joint_sites": joint_sites, "bh_family_size": len(contrasts)}
            if joint_sites
            else {}
        ),
        "method": "paired document bootstrap, ratios of sums, percentile 95%",
        "replicates": replicates,
        "seed": seed,
        "numpy": np.__version__,
        "family_size": family_size,
        "contrasts": contrasts,
    }


def check_reference(systems, path, documents, replicates, seed):
    with path.open(encoding="utf-8-sig") as f:
        rows = {(r["annotation_id"], r["metric"]): r for r in csv.DictReader(f)}
    for name, result in systems.items():
        for metric, rate in result["rates"].items():
            if metric not in {
                "overall_recall",
                "core_pii_recall",
                "non_pii_redaction_rate",
            }:
                continue
            row = rows.get((name, metric))
            if row is None or int(row["n_documents"]) != documents:
                raise ValueError("Missing or incompatible reference")
            values = [rate["estimate"]]
            expected = [float(row["estimate"])]
            if int(row["replicates"]) == replicates and int(row["seed"]) == seed:
                values.extend(rate["ci"])
                expected.extend([float(row["ci_lower"]), float(row["ci_upper"])])
            np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)
