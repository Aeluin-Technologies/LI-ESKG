"""Private public benchmark worker. Only aggregate diagnostics may leave the worker."""

from __future__ import annotations

import argparse
import csv
import json
import random
import resource
import sys
from collections import Counter
from http.client import HTTPException
from time import perf_counter, process_time
from zipfile import BadZipFile

import numpy as np
from scipy.special import expit

from . import evaluation
from .projection import fit
from .sources import DATA, Population, Row
from .splits import (
    InsufficientFrame,
    UnverifiedGroups,
    closed_groups,
    components,
    split_by_component,
)

REFUSALS = (
    ArithmeticError,
    ValueError,
    OSError,
    RuntimeError,
    ImportError,
    HTTPException,
    csv.Error,
    BadZipFile,
)
SEED = 20261227
BUDGET = {
    "chains": 4,
    "draws": 256,
    "burn": 128,
    "seed": SEED,
    "work": 100_000_000_000,
    "bytes": 536870912,
}
SPEC = {
    "profile": "standard_entity_resolution",
    "prior": {"family": "mep-v1", "lambda_ppm": 1_000_000, "discount_ppm": 0},
}
DOMAINS = {
    "sn": "procurement",
    "restaurant": "restaurant",
    "cora": "bibliography",
    **{k: "bibliography" if k.startswith("dblp") else "products" for k in DATA},
}


def structured(train: Population, rows: tuple[Row, ...], queries: list, base: float):
    """Unblocked two-field Splink control. Fit smoothed m and u on training only."""
    from li_splink.adapter import database, register_projection
    from splink import DuckDBAPI, Linker, SettingsCreator
    from splink.comparison_library import ExactMatch

    edges = train.pairs()
    comparisons = []
    for field, name in enumerate(("nm", "pc")):
        tally = [[1, 1], [1, 1]]
        for i, j in edges:
            x, y = train.records[i].text[field], train.records[j].text[field]
            if x and y:
                tally[int((i, j) in train.annotation)][int(x == y)] += 1
        u, m = ([a / sum(v) for a in v[::-1]] for v in tally)
        comparisons.append(
            ExactMatch(name).configure(m_probabilities=m, u_probabilities=u)
        )
    settings = SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[],
        comparisons=comparisons,
        probability_two_random_records_match=base,
        retain_matching_columns=False,
    )
    with database() as db:
        db.execute(
            """CREATE TABLE projected AS SELECT unnest(?::BIGINT[]) AS unique_id,
               unnest(?::VARCHAR[]) AS nm, unnest(?::VARCHAR[]) AS pc""",
            [
                list(range(len(rows))),
                [r.text[0] for r in rows],
                [r.text[1] for r in rows],
            ],
        )
        linker = Linker(register_projection(DuckDBAPI(db)), settings, log_level=None)
        result = linker.inference.predict().as_record_list()
    weights = {}
    for item in result:
        pair = tuple(sorted((int(item["unique_id_l"]), int(item["unique_id_r"]))))
        if pair in weights:
            raise ValueError("duplicate Splink pair")
        weights[pair] = float(item["match_weight"])
    z = np.asarray([weights[pair] for pair in queries]) * np.log(2)
    if not np.isfinite(z).all():
        raise ValueError("invalid Splink odds")
    return expit(z), expit(-z)


def _v1(train, rows, monitor, *, budget=BUDGET):
    """Categorical v1 using exact training vocabulary. Unseen values are uninformative."""
    import licorne
    from latent import channel_fit

    channels = []
    for field in range(3):

        def value(r, k=field):
            return (*r.text, r.category)[k]

        vocabulary = {
            v: i
            for i, v in enumerate(sorted({value(r) for r in train.records if value(r)}))
        }
        if not vocabulary:
            continue
        levels = max(2, len(vocabulary))
        noise = channel_fit(
            [vocabulary.get(value(r)) for r in train.records], train.annotation, levels
        )
        channels.append(
            {
                "levels": levels,
                "values": [vocabulary.get(value(r)) for r in rows],
                "redraw_ppm": [noise, noise],
            }
        )
    request = {
        "law": "categorical-redraw/v1",
        "selection": SPEC,
        "sources": [r.source for r in rows],
        "channels": channels,
        "method": "collapsed",
        "budget": budget,
    }
    report = json.loads(licorne.latent_sample(json.dumps(request)))[0]
    n = len(rows)
    for name in ("probabilities", "complements"):
        report[name] = [
            report[name][i * (2 * n - i - 1) // 2 + j - i - 1] for i, j in monitor
        ]
    d = len(report["worlds"])
    report.update(masses=[1 / d] * d, scenarios=[0] * d, scenario_count=1)
    return report


def _sample(train, test, queries, name):
    import licorne

    from .posterior import decide, diagnose, tails

    monitor = sorted(random.Random(SEED).sample(queries, min(32, len(queries))))
    stats = {}
    if name == "v1":
        report = _v1(train, test.records, monitor)
    else:
        projection, stats = fit(train, test.records)
        req = {
            "projection": projection,
            "method": "collapsed",
            "budget": BUDGET,
            "selection": SPEC,
            "queries": monitor,
            "guides": [],
        }
        report = json.loads(licorne.general_infer(json.dumps(req, allow_nan=False)))
    predictions = tails(report, queries)
    boundary = min(8, len(monitor))
    diag = diagnose(
        report, monitor, 4, list(range(boundary)), list(range(boundary, len(monitor)))
    )
    diag["unmonitored"] = len(queries) - len(monitor)
    checks = diag.pop("metrics", {})
    diag["metrics_checked"] = len(checks)
    diag["failed_checks"] = sum(not entry["valid"] for entry in checks.values())
    diag["reasons"] = dict(
        Counter(
            entry.get("reason", "threshold")
            for entry in checks.values()
            if not entry["valid"]
        )
    )
    diag["extrema_on_defined"] = {
        metric: (min if metric in ("bulk", "tail") else max)(
            (entry[metric] for entry in checks.values() if metric in entry),
            default=None,
        )
        for metric in ("rank", "folded", "bulk", "tail", "mcse")
    }
    decisions = []
    actual = components(test)
    for d in decide(report, "indeterminate", 5.0, 1.0):
        labels = d.pop("labels", None)
        if labels is not None:
            if test.universe == "all_pairs" and all(
                (actual[i] == actual[j]) == ((i, j) in test.annotation)
                for i, j in queries
            ):
                d["complete_partition"] = evaluation.partition(actual, labels)
            else:
                tp = fp = fn = 0
                for i, j in queries:
                    same = labels[i] == labels[j]
                    truth = (i, j) in test.annotation
                    tp += same and truth
                    fp += same and not truth
                    fn += not same and truth
                d["admissible_pairs"] = {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "pair": evaluation._prf(tp, tp + fp, tp + fn),
                    "false_merge_rate": fp / (tp + fp) if tp + fp else None,
                    "false_split_rate": fn / (tp + fn) if tp + fn else None,
                    "binder": (fp + fn) / len(queries),
                }
        decisions.append(d)
    return predictions, {
        "diagnostics": diag,
        "projection": stats,
        "decisions": decisions,
        "work": report["work"],
        "bytes": report["bytes"],
    }


def panel_checks(resolved, units, positives, negatives, scores, intervals, details):
    """Keep design, calibration and precision as separate necessary conditions."""
    v2 = scores.get("v2", {})
    controls = {"v1", "v2", "prevalence", "splink"}
    diagnostics = [details.get(k, {}).get("diagnostics", {}) for k in ("v1", "v2")]
    return {
        "design": resolved and min(units, positives, negatives) >= 30,
        "controls": controls <= scores.keys(),
        "calibration": v2.get("slope") is not None
        and 0.9 <= v2["slope"] <= 1.1
        and v2["ece"] <= 0.03,
        "bootstrap": all(
            intervals.get(k, {}).get(metric, {}).get("interval") is not None
            for k in controls
            for metric in ("brier", "log_loss")
        ),
        "monitored_passed": all(d.get("status") == "passed" for d in diagnostics),
        "all_queries_monitored": all(d.get("unmonitored") == 0 for d in diagnostics),
    }


def compare(train: Population, test: Population, stream: int = 0):
    """Compare frozen systems on an identical held-out pair frame."""
    queries = test.pairs()
    if not queries:
        raise ValueError("empty pair frame")
    y = [edge in test.annotation for edge in queries]
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    predictions = {"prevalence": (np.full(len(y), base), np.full(len(y), 1 - base))}
    details = {}
    for name in ("splink", "v1", "v2"):
        try:
            if name == "splink":
                predictions[name] = structured(train, test.records, queries, base)
            else:
                predictions[name], details[name] = _sample(train, test, queries, name)
        except UnverifiedGroups:
            details[name] = {
                "status": "indeterminate",
                "reason": "unverified_training_groups",
            }
        except InsufficientFrame:
            details[name] = {
                "status": "indeterminate",
                "reason": "insufficient_training_groups",
            }
    try:
        unit = closed_groups(test)
        resolved = True
    except UnverifiedGroups:
        unit = components(test)
        resolved = False
    scores = {name: evaluation.scores(y, p, q) for name, (p, q) in predictions.items()}
    draws = (
        evaluation.bootstrap(unit, queries, y, predictions, stream=stream)
        if resolved
        else {}
    )
    intervals = evaluation.intervals(draws)
    checks = panel_checks(
        resolved, len(set(unit)), sum(y), len(y) - sum(y), scores, intervals, details
    )
    return {
        "training": len(train.records),
        "test": len(test.records),
        "units": len(set(unit)),
        "universe": test.universe,
        "pair_count": len(y),
        "resampling": "published entities, conditional on complete components, fixed fits and sources"
        if resolved
        else "withheld, unverified entities",
        "checks": checks,
        "abstain": True,
        "risk_bound_95": evaluation.risk_bound(0, 0, independent=False),
        "independent_risk_validations": 0,
        "publication": False,
        "eligible": all(checks.values()),
        "scores": scores,
        "intervals": intervals,
        "details": details,
        "budget": BUDGET,
        "selection": SPEC,
    }, draws


def _legacy(dataset):
    import retrieval
    import retrieval_v2
    import retrieval_v3

    if dataset == "cora":
        train, test = retrieval.cora(), retrieval_v2.cora_holdout()
        schema = retrieval_v2.FieldSchema.PUBLICATION_TITLE
    else:
        load = retrieval.procurement if dataset == "sn" else retrieval_v3.restaurant
        train, test = load(development=True), load()
        schema = retrieval_v2.FieldSchema.NAME
    metrics = retrieval_v2.summary(test, schema)
    union = metrics["union"]
    metrics["passed"] = union["recall"] >= 0.99 and union["reduction"] >= {
        "sn": 0.65,
        "restaurant": 0.85,
    }.get(dataset, 0.0)

    def adapt(p):
        rows = []
        for i, row in enumerate(p.rows):
            if dataset == "cora":
                detail = " ".join(row.context)
                category = None
            else:
                detail = next((x[2:] for x in row.context if x.startswith("0:")), None)
                category = row.code or next(
                    (x[2:] for x in row.context if x.startswith("1:")), None
                )
            rows.append(Row(i, 0, (row.name or None, detail or None), category))
        return Population(tuple(rows), p.truth, "all_pairs", p.name)

    return adapt(train), adapt(test), metrics


def run(dataset: str, retrieval_only: bool = False):
    """Measure the complete acquisition-to-scoring path before bounded posterior inference."""
    from .retrieval import indexed
    from .scale import limits
    from .scale import usage as measure
    from .sources import load_public

    start = perf_counter()
    cpu = process_time()
    task = dataset.removeprefix("mannheim-")
    result = {
        "worker": limits(),
        "dataset": dataset,
        "domain": DOMAINS[task],
        "publication": False,
        "status": "indeterminate",
    }
    if task in DATA:
        p = load_public(dataset, conflict_diagnostic=dataset == "mannheim-abt-buy")
        result["prepare_seconds"] = perf_counter() - start
        result["source_pin"] = p.pin
        left = sum(r.source == 0 for r in p.records)
        actual = [left, len(p.records) - left, len(p.annotation)]
        result.update(
            edition="Mannheim CompERBench listed pairs"
            if p.splits
            else "Wisconsin DeepMatcher Raw cross-file mapping",
            upstream="Leipzig Database Group, Koepcke, Thor and Rahm (VLDB 2010)",
            catalogue_counts=list(DATA[task][1:]),
            observed_counts=actual,
            left_count_delta=left - DATA[task][1],
            count_note="Two additional distinct DBLP identifiers relative to the advertised count. Both retained."
            if task == "dblp-acm"
            else None,
            scope="listed test positives only"
            if p.splits
            else "full direct cross-source mapping",
            retrieval_idf="transductive unlabelled records",
        )
        if p.conflicting_pairs:
            result.update(
                edition="Mannheim CompERBench conflict-free diagnostic subset",
                raw_edition="refused",
                scope="listed positives after excluding every component incident to a conflicting pair",
                conflicts=p.conflicting_pairs,
                excluded_records=p.excluded_records,
                excluded_annotations=p.excluded_annotations,
            )
        if p.splits:
            result.update(
                endpoint_normalization="injective casefold"
                if task.startswith("dblp-")
                else "exact",
                split_counts=list(map(len, p.splits)),
                editions_comparable=False,
            )
            train_edges, validation, test_edges = p.splits
            unit = components(p)
            exposed = {unit[i] for edge in test_edges | validation for i in edge}
            result["purged_training_pairs"] = sum(
                unit[i] in exposed or unit[j] in exposed for i, j in train_edges
            )
            metrics = indexed(p.records, p.annotation & test_edges, test_edges)
        else:
            if actual != [
                2616 if task == "dblp-acm" else DATA[task][1],
                *DATA[task][2:],
            ]:
                raise ValueError("unexpected source counts")
            unit = components(p)
            a, b = (
                Counter(
                    k for k, r in zip(unit, p.records, strict=True) if r.source == s
                )
                for s in (0, 1)
            )
            result["additional_edges_if_closed"] = sum(
                v * b[k] for k, v in a.items()
            ) - len(p.annotation)
            metrics = indexed(p.records, p.annotation, None)
    else:
        train, test, metrics = _legacy(task)
    result["retrieval"] = metrics
    result["retrieval_usage"] = measure()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result.update(
        wall_seconds=perf_counter() - start,
        cpu_seconds=process_time() - cpu,
        peak_rss_kib=usage.ru_maxrss,
        block_inputs=usage.ru_inblock,
        block_outputs=usage.ru_oublock,
    )
    if task == "dblp-scholar":
        result["observed_cost_passed"] = (
            result["wall_seconds"] < 3600 and usage.ru_maxrss < 32 * 1024**2
        )
        result["cost_passed"] = (
            result["observed_cost_passed"] and result["worker"]["verified"]
        )
    if retrieval_only:
        result["usage"] = result["retrieval_usage"]
        return result, {}
    try:
        if task in DATA:
            train, test = split_by_component(p)
        result["posterior"], draws = compare(train, test, list(DOMAINS).index(task))
        if result.get("additional_edges_if_closed", 0) > 0:
            result["posterior"]["eligible"] = False
            result["posterior"]["scope_warning"] = (
                "reference is not transitively complete"
            )
    except InsufficientFrame:
        result["posterior"] = {
            "status": "indeterminate",
            "reason": "insufficient_disjoint_pairs",
            "eligible": False,
        }
        draws = {}
    result["usage"] = measure()
    result["complete_seconds"] = perf_counter() - start
    return result, draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset", choices=[*DOMAINS, *("mannheim-" + k for k in DATA), "all"]
    )
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    domains = {}
    tasks = list(DOMAINS) if args.dataset == "all" else [args.dataset]
    complete = True
    unavailable = False
    for dataset in tasks:
        try:
            result, draws = run(dataset, args.retrieval_only)
            if result.get("posterior", {}).get("eligible"):
                domains.setdefault(result["domain"], []).append(draws)
            else:
                complete = False
            print(json.dumps(result, allow_nan=False), flush=True)
        except REFUSALS as error:
            unavailable = True
            complete = False
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "status": "unavailable",
                        "error": type(error).__name__,
                        "publication": False,
                    }
                ),
                flush=True,
            )
    if args.dataset == "all":
        print(
            json.dumps(
                {
                    "noninferiority": evaluation.noninferiority(
                        domains
                        if complete
                        and all(len(tasks) == 1 for tasks in domains.values())
                        else {}
                    ),
                    "publication": False,
                },
                allow_nan=False,
            )
        )

    if unavailable:
        raise SystemExit(1)


if __name__ == "__main__":
    # Never include record content from an unexpected parser or library exception.
    sys.excepthook = lambda *_: print("public research runner failed", file=sys.stderr)
    main()
