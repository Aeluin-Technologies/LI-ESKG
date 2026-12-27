"""T1. Complete enumeration on predeclared small truth histories."""

import json
import math
import sys
import warnings
from itertools import combinations, product

import numpy as np
from scipy.special import logsumexp

from .key_oracle import blocks, worlds
from .test_truth import request, run
from .truth_methods import compare

SEED = 20270111
TOL = 1e-10
MODES = ("mcar", "mar", "mnar")


def instrument(source, after, bad, scenario, field):
    # The second source improves once, before the final two reports.
    strength = (
        (0.95 if source == 0 else 0.9 if after else 0.68)
        - 0.08 * scenario
        - 0.02 * field
    )
    m = MODES[(source + field + int(after)) % 3]
    missing = {"kind": m} | ({"rate": 0.08} if m == "mcar" else {"rates": [0.05, 0.23]})
    return {
        "sensitivity": 0.48 if bad else strength,
        "specificity": 0.76 if bad else min(0.98, strength + 0.05),
        "omission": 0.25 if bad else 0.04,
        "introduction": 0.17 if bad else 0.02,
        "missing": missing,
    }


def regime(j):
    sources = []
    for s in range(2):
        epochs = []
        for k in (0, 1):
            branches = {
                name: [instrument(s, k, bad, j, f) for f in range(2)]
                for bad, name in enumerate(("clean", "degraded"))
            }
            epochs.append(
                {"since": k * 20, "shock": 0.08 + 0.1 * s + 0.11 * j, **branches}
            )
        sources.append(epochs)
    return {
        "weight": (0.65, 0.35)[j],
        "prior": [0.3, 0.25, 0.2, 0.25],
        "sources": sources,
        "features": [
            {
                "at": 10,
                "left": {"field": 0, "value": 1},
                "right": {"field": 1, "value": 0},
                "log_weight": 0.4 - 0.2 * j,
            }
        ],
    }


def mixed_input():
    """Unlabelled typed request. No hidden entity or stage labels enter inference."""
    frames = [
        [(0, [0], [0])],
        [(0, [1], [1])],
        [(0, [0, 1], [0])],
        [(0, [0], [0]), (10, [1], [0])],
    ]
    reports = [
        (0, 1, 3, [0], [0]),
        (1, 1, 7, [1], None),
        (0, 3, 8, [0, 1], [0]),
        (1, 5, 9, [], [1]),
        (0, 10, 12, [1], [0]),
        (1, 7, 21, None, [0]),
        (1, 12, 22, [0, 1], [0]),
        (0, 12, 23, [1], [0]),
    ]
    states = [
        {"versions": [{"since": k, "values": [a, b]} for k, a, b in versions]}
        for versions in frames
    ]
    rows = [
        {
            "source": s,
            "valid_at": t,
            "observed_at": o,
            "recorded_at": o + 1,
            "context": bool(i % 2),
            "reports": [a, b],
        }
        for i, (s, t, o, a, b) in enumerate(reports)
    ]
    r = request()
    r["projection"] = {
        "version": "set_trajectory_v1",
        "known_at": 31,
        "domains": [2, 2],
        "classes": [0, 1, 0, 1],
        "states": states,
        "scenarios": [regime(0), regime(1)],
        "rows": rows,
    }
    r["queries"] = list(combinations(range(8), 2))
    r["anchor"] = {"row": 7, "earlier": 3, "field": 0}
    r["budget"]["seed"] = SEED
    return r


def at(versions, t):
    return max((v for v in versions if v["since"] <= t), key=lambda v: v["since"])


def truth(h, t):
    return at(h["versions"], t)["values"]


def channel(c, values, observed, context):
    rule = c["missing"]
    kind = rule["kind"]
    missing = (
        rule["rate"]
        if kind == "mcar"
        else rule["rates"][int(context if kind == "mar" else len(values) > 1)]
    )
    if observed is None:
        return missing
    score = 1 - missing
    for v in range(2):
        positive = v in observed
        if v in values:
            p = c["sensitivity"] * (1 - c["omission"])
        else:
            p = 1 - c["specificity"] * (1 - c["introduction"])
        score *= p if positive else 1 - p
    return score


def emission(row, h, scenario):
    e = at(scenario["sources"][row["source"]], row["observed_at"])

    def branch(profiles):
        return math.prod(
            channel(c, x, y, row["context"])
            for c, x, y in zip(
                profiles, truth(h, row["valid_at"]), row["reports"], strict=True
            )
        )

    return (1 - e["shock"]) * branch(e["clean"]) + e["shock"] * branch(e["degraded"])


def law(p):
    for s in p["scenarios"]:
        w = []
        for h, base in zip(p["states"], s["prior"], strict=True):

            def hit(atom, clock, h=h):
                return atom["value"] in truth(h, clock)[atom["field"]]

            tilt = sum(
                f["log_weight"]
                for f in s["features"]
                if hit(f["left"], f["at"])
                and (not f["right"] or hit(f["right"], f["at"]))
            )
            w.append(base * math.exp(tilt))
        table = [[math.log(emission(r, h, s)) for h in p["states"]] for r in p["rows"]]
        yield {
            "prior": np.array(w) / math.fsum(w),
            "weight": s["weight"],
            "log_mass": np.array(table),
        }


def verify(errors, name, a, b):
    e = float(np.max(abs(np.asarray(a) - np.asarray(b))))
    if not e < TOL:
        raise ArithmeticError(name)
    errors[name] = max(errors.get(name, 0.0), e)


def check_mass(errors):
    """Enumerate missing plus all checked subsets in both fields and both epochs."""
    d = mixed_input()
    p = d["projection"]
    options = (None, [], [0], [1], [0, 1])
    counts = 0
    for i in (0, 1, 5, 7):
        row = p["rows"][i]
        scenario_data = np.zeros((2, 4))
        for a, b in product(options, repeat=2):
            new = row | {"reports": [a, b]}
            trial = d | {
                "projection": p | {"rows": [new, row]},
                "queries": [[0, 1]],
                "anchor": {"row": 0, "earlier": 0, "field": 0},
            }
            actual = run(trial)
            for k, (ref, s) in enumerate(
                zip(actual["reference"], p["scenarios"], strict=True)
            ):
                observed = np.exp(ref["log_mass"][0])
                verify(
                    errors,
                    "channel",
                    observed,
                    [emission(new, h, s) for h in p["states"]],
                )
                scenario_data[k] += observed
            counts += 1
        verify(errors, "emission_total", scenario_data, 1.0)
    return counts


def exhaustive(d, errors):
    """Sum a separate canonical partition, scenario and anchor history table."""
    p = d["projection"]
    n = len(p["rows"])
    index = d["anchor"]["row"]
    v = run(d)
    if (
        v["method"] != "exact"
        or v["abstain"] is not True
        or v["publishable"] is not False
    ):
        raise ValueError("unapproved analysis")
    cases = list(law(p))
    for model, raw in zip(cases, v["reference"], strict=True):
        for k, x in model.items():
            verify(errors, k, x, raw[k])
    partitions = list(worlds(n))
    if v["worlds"] != [list(z) for z in partitions]:
        raise ArithmeticError("world ordering")
    log_prior = np.log([s["prior"] for s in cases])
    log_weights = np.log([s["weight"] for s in cases])
    data = np.array([s["log_mass"] for s in cases])
    scores = {}
    normalizer = math.prod(range(n, 2 * n))
    prior = []
    terms = []
    for z in partitions:
        groups = blocks(z)
        mass = (
            n ** len(groups)
            * math.prod(math.factorial(len(b) - 1) for b in groups)
            / normalizer
        )
        prior.append(mass)
        offsets = log_weights + math.log(mass)
        for group in groups:
            if group not in scores:
                x = log_prior + data[:, list(group), :].sum(axis=1)
                scores[group] = (x, logsumexp(x, axis=1))
            table, combined = scores[group]
            if index in group:
                contribution = table
            else:
                offsets = offsets + combined
        terms.append(contribution + offsets[:, None])
    verify(errors, "prior_total", math.fsum(prior), 1.0)
    joint = np.asarray(terms)
    normal = logsumexp(joint)
    weights = np.exp(joint - normal)
    w = weights.sum(axis=(1, 2))
    h = weights.sum(axis=(0, 1))
    verify(errors, "evidence", v["log_evidence"], normal)
    verify(errors, "partition_total", math.fsum(v["masses"]), 1.0)
    verify(errors, "partition", v["masses"], w)
    verify(errors, "history", v["anchor"]["log_states"], np.log(h))
    z = np.array(partitions)
    for k, (i, j) in enumerate(d["queries"]):
        linked = z[:, i] == z[:, j]
        verify(
            errors,
            "marginal",
            [v["probabilities"][k], v["complements"][k]],
            [w[linked].sum(), w[~linked].sum()],
        )
    anchor = v["anchor"]
    row = p["rows"][index]
    field = d["anchor"]["field"]
    report = row["reports"][field]
    now = [truth(state, row["valid_at"])[field] for state in p["states"]]
    past = [truth(state, d["anchor"]["earlier"])[field] for state in p["states"]]

    def event(name, actual, flags):
        flags = np.array(flags, dtype=bool)
        verify(errors, name, actual, [h[flags].sum(), h[~flags].sum()])

    event("multiple", anchor["multiple"], [len(x) > 1 for x in now])
    event(
        "changed", anchor["changed"], [x != y for x, y in zip(now, past, strict=True)]
    )
    for k, x in enumerate(anchor["membership"]):
        event("membership", x, [k in a for a in now])
    if report is None:
        if anchor["disagrees"] is not None:
            raise ValueError("missing report")
    else:
        event("disagreement", anchor["disagrees"], [x != report for x in now])
    return v


def controlled(mode):
    """Hold the vocabulary and timing fixed and compare mutually exclusive explanations."""
    d = mixed_input()
    p = d["projection"]
    # One report before and one after a potential address change.
    p["rows"] = [p["rows"][0], p["rows"][-1]]
    d["anchor"]["row"] = 1
    d["queries"] = [(0, 1)]
    first, last = p["rows"]
    last["source"] = 1
    if mode == "single":
        last["reports"] = [[0], [0]]
    if mode == "multiple":
        first["reports"] = [[0, 1], [0]]
        last["reports"] = [[0, 1], [0]]
    if mode == "unchecked":
        first["reports"] = last["reports"] = [None, None]
    for s in p["scenarios"]:
        for source, epochs in enumerate(s["sources"]):
            for e in epochs:
                for branch in ("clean", "degraded"):
                    for c in e[branch]:
                        c["missing"] = {"kind": "mcar", "rate": 0.05}
                        c.update(
                            sensitivity=0.98,
                            specificity=0.99,
                            omission=0.01,
                            introduction=0.01,
                        )
                    if source == 1 and mode == "error":
                        # Only the later source's first field is unreliable.
                        e[branch][0].update(
                            sensitivity=0.2,
                            specificity=0.2,
                            omission=0.1,
                            introduction=0.1,
                        )
    return d


def run_oracle():
    errors = {}
    checks = check_mass(errors)
    total = 0
    for n in range(2, 9):
        d = mixed_input()
        d["projection"]["rows"] = d["projection"]["rows"][:n]
        d["anchor"].update(row=n - 1, earlier=0)
        d["queries"] = list(combinations(range(n), 2))
        v = exhaustive(d, errors)
        total += len(v["masses"])
    d = mixed_input()
    experiment = exhaustive(d, errors)
    comparisons = compare(experiment["reference"], d["queries"], SEED)
    summary = {}
    for mode in ("single", "multiple", "change", "error", "unchecked"):
        answer = exhaustive(controlled(mode), errors)
        info = answer["anchor"]
        summary[mode] = {
            k: info[k][0] if info[k] is not None else None
            for k in ("multiple", "changed", "disagrees")
        }
        summary[mode].update(
            tie=info["observational_tie"], link=answer["probabilities"][0]
        )
    if not (
        summary["multiple"]["multiple"] > summary["single"]["multiple"]
        and summary["change"]["changed"] > summary["error"]["changed"]
        and summary["error"]["disagrees"] > summary["change"]["disagrees"]
        and summary["unchecked"]["tie"]
        and summary["unchecked"]["disagrees"] is None
    ):
        raise ArithmeticError("directional control")
    return {
        "protocol": "T1_oracle",
        "eligible": False,
        "publication": False,
        "abstain": True,
        "seed": SEED,
        "support_checks": checks,
        "partitions": total,
        "errors": errors,
        "controlled": summary,
        "comparison": comparisons,
    }


def output(build):
    sys.excepthook = lambda kind, *_: print(
        "private truth assessment withheld", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _m, kind, *args, **kwargs: print(
        "private truth warning", kind.__name__, file=sys.stderr
    )
    payload = json.dumps(build(), allow_nan=False)
    if len(payload) > 262144:
        raise ValueError("excessive aggregate")
    print(payload)


if __name__ == "__main__":
    output(run_oracle)
