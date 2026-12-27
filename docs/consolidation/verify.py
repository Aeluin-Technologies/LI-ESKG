"""Replay the source comparisons from an existing, complete Git checkout."""

import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path

MAIN = "99571d2924f2a53bea10c78b09edab238535ff10"
ANCHOR = "bfd01aea94d59f8f4193929303870c4a5a4a4d0a"
CORE = "9e18d805398bc2b3dd715e15a44e348f6af27e28"
RETRIEVAL = "2d5b85e97ff601dddf97a2ffc3b66ebb2e324b36"


def git(*args: str) -> bytes:
    """Never fetch a missing ref or execute a command taken from the inventory."""
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", "--no-lazy-fetch", *args]
    )


def read(name: str) -> list[dict]:
    return [
        json.loads(row)
        for row in Path(__file__).with_name(name + ".jsonl").read_text().splitlines()
    ]


@cache
def tree(sha: str) -> dict[str, str]:
    items = git("ls-tree", "-r", sha).decode().splitlines()
    return {
        path: kind.replace(" blob ", ":")
        for kind, path in (s.split("\t", 1) for s in items)
    }


def delta(a: str, b: str) -> list[str]:
    left, right = tree(a), tree(b)
    return sorted(p for p in left.keys() | right.keys() if left.get(p) != right.get(p))


def check(ok: bool, context: str) -> None:
    if not ok:
        raise ValueError(f"source mismatch at {context}")


def digest(a: str, b: str) -> str:
    diff = git(
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--binary",
        "--full-index",
        a,
        b,
    )
    return hashlib.sha256(diff).hexdigest()


def verify() -> None:
    """Recompute diff digests, signatures, source reachability and path ownership."""
    pulls = read("pulls")
    history = read("history")
    delivery = read("delivery")
    check([x["number"] for x in pulls] == list(range(10, 77)), "PR set")
    check(len(history) == 199, "history")
    for item in history + delivery:
        sha = item["commit"]
        actual = (
            git(
                "log",
                "-1",
                "--format=%T %G? %GF %(trailers:key=Signed-off-by,keyonly)",
                sha,
            )
            .decode()
            .split()
        )
        check(
            actual[:3] == [item["tree"], "G", item["fingerprint"]]
            and "Signed-off-by" in actual[3:],
            sha,
        )
    for sha in [CORE, RETRIEVAL]:
        check(
            git("log", "-1", "--format=%G? %(trailers:key=Signed-off-by,keyonly)", sha)
            .decode()
            .split()
            == ["G", "Signed-off-by"],
            sha,
        )
    for pr in pulls:
        h = pr["head"]
        mb = git("merge-base", pr["base_sha"], h).decode().strip()
        check(mb == pr["merge_base"] and pr["main"] == MAIN, h)
        check(
            delta(MAIN, h) == pr["files_from_main"]
            and digest(MAIN, h) == pr["main_binary_sha256"],
            h,
        )
        check(
            delta(mb, h) == [c["path"] for c in pr["changes"]]
            and digest(mb, h) == pr["patch_sha256"],
            h,
        )
        actual = set(git("rev-list", MAIN + ".." + h).decode().split())
        check(
            actual
            == set(pr["from_main"])
            == {i["commit"] for i in history if pr["number"] in i["contained_in"]},
            h,
        )
        for c in pr["changes"]:
            p = c["path"]
            check(c["before"] == tree(mb).get(p) and c["after"] == tree(h).get(p), p)
            check(
                c["delivered"] == tree(ANCHOR)[p]
                and c["decision"] in {"keep", "improve", "replace"},
                p,
            )
            owners = {
                r["commit"]
                for r in delivery
                if tree(r["commit"]).get(p) != tree(r["commit"] + "^").get(p)
            }
            check(bool(owners) and owners == set(c["delivery_commits"]), p)
    last = pulls[-1]["head"]
    legacy = {row["path"] for row in pulls[0]["changes"]}
    ci = ".github/workflows/ci.yaml"
    harness = {"BUILD.bazel", "build/qualify.sh"}
    check(set(delta(last, ANCHOR)) == legacy | harness | {ci}, "integration")
    check(all(tree(ANCHOR)[p] == tree(pulls[0]["head"])[p] for p in legacy), "legacy")
    job = b"  benchmark:\n"
    check(
        git("show", ANCHOR + ":" + ci)
        == git("show", last + ":" + ci).split(job)[0]
        + job
        + git("show", pulls[3]["head"] + ":" + ci).split(job)[1],
        ci,
    )
    for p in harness:
        after = iter(git("show", ANCHOR + ":" + p).splitlines())
        check(
            all(line in after for line in git("show", last + ":" + p).splitlines()), p
        )
    check(
        delta(ANCHOR, RETRIEVAL) == ["crates/li-factors/src/candidates/report.rs"],
        "recall guard",
    )
    check(
        delta(CORE + "^", CORE) == ["python/README.md"]
        and tree(CORE)["python/README.md"] == tree(RETRIEVAL)["python/README.md"],
        "readme",
    )
    print("Verified 67 source heads and their delivery paths.")


if __name__ == "__main__":
    verify()
