# Workspace lookup control

The external [CodSpeed check on 3f338de](https://github.com/Aeluin-Technologies/LI-ESKG/runs/160917594829)
reported a regression for the missing key at 100,000 rows. The comparison
used the main fallback, with different build and runner environments.
Both workspace sources and the benchmark are identical in the two Git trees.
This is insufficient to rule out a code-generation effect.

The following [single BuildBuddy action](https://app.buildbuddy.io/invocation/0c3c09b7-d17e-4d7f-9438-44d7e03f9bc0)
took two source archives and an explicit probe overlay. It is separate from
the clean scientific archive runs. It built the crate with release LTO
using rustc 1.98.1. Both executables ran on the same worker with alternating
order. Median wall cost per lookup was 2.002 ns for main and 1.994 ns for
the reviewed code. The median paired ratio was 0.9988. The spread in
individual process times is substantial. These wall-clock results do not
replicate the simulated CodSpeed measurement. They do not clear a GitHub
check or establish a general performance claim.

## Reproduction

In a fresh archive of `1ce66801bfc096d502c4d68508fe69b0675b8bc6`,
put Git archives of `Cargo.toml Cargo.lock crates python benchmarks` in
two subdirectories. Use `99571d2924f2a53bea10c78b09edab238535ff10`
for `base` and the archive revision for `reviewed`. Add this temporary
Bazel target and the executable test runner below. Run the target only
on the pinned BuildBuddy Linux configuration with test caching disabled,
using `--build_metadata=PROBE=two_revision_overlay`.

```starlark
qualification_test(
    name = "lookup_control",
    args = [],
    inputs = glob(["base/**", "reviewed/**"]),
    runner = "build/lookup_control.sh",
    timeout = "long",
)
```

```bash
#!/bin/bash
# Paired lookup probe, run inside a single BuildBuddy Linux test action.
set -euo pipefail
export RUSTUP_HOME=/usr/local/rustup
export CARGO_HOME="$TEST_TMPDIR/cargo"
export CARGO_BUILD_JOBS=6
rustc --version
for version in base reviewed; do
    mkdir "$TEST_TMPDIR/$version"
    cp -RL "$version/." "$TEST_TMPDIR/$version"
    (
        cd "$TEST_TMPDIR/$version"
        mkdir -p crates/li-workspace/examples
        cat >crates/li-workspace/examples/lookup_control.rs <<'RUST'
use std::hint::black_box;
use std::time::Instant;
use li_workspace::{HotIdentity, HotWorkspace};
use li_core::{CommitVersion, IdentityId, Timestamp};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n=100_000u64;
    let mut w=HotWorkspace::with_capacity(n as usize);
    for id in 1..=n {
        let offset=i64::try_from(id % 2000)?-1000;
        w.insert(HotIdentity::new(IdentityId(id),0,4,Timestamp::from_micros(1_000_000+offset),CommitVersion::ZERO));
    }
    let missing=IdentityId(n+9_999);
    if w.get(missing).is_some() {return Err("unexpected lookup hit".into());}
    for _ in 0..200_000 {black_box(w.get(black_box(missing)));}
    let start=Instant::now();
    for _ in 0..4_000_000 {black_box(w.get(black_box(missing)));}
    println!("{}",start.elapsed().as_nanos());
    Ok(())
}
RUST
        cargo --config 'profile.release.lto=true' build --locked --release -p li-workspace --example lookup_control
    )
done
for i in {1..24}; do
    if ((i%2)); then versions="base reviewed"; else versions="reviewed base"; fi
    for v in $versions; do
        printf 'probe %s %s ' "$i" "$v"
        "$TEST_TMPDIR/$v/target/release/examples/lookup_control"
    done
done
```

## Nanoseconds per four million calls

| Pair | Base | Reviewed |
| ---: | ---: | ---: |
| 1 | 11275892 | 7929638 |
| 2 | 17209126 | 11247248 |
| 3 | 7900783 | 8047016 |
| 4 | 7959853 | 10550369 |
| 5 | 7921826 | 7929878 |
| 6 | 7919462 | 12332667 |
| 7 | 8008807 | 11261729 |
| 8 | 11542237 | 7932012 |
| 9 | 8027597 | 8155080 |
| 10 | 8140827 | 7981507 |
| 11 | 8025693 | 7914885 |
| 12 | 8187941 | 12269692 |
| 13 | 7928907 | 7906142 |
| 14 | 8051292 | 7960264 |
| 15 | 7981386 | 7985021 |
| 16 | 7938541 | 7916158 |
| 17 | 8006986 | 7919263 |
| 18 | 7917028 | 7929768 |
| 19 | 11219896 | 7937289 |
| 20 | 7906051 | 21609761 |
| 21 | 7932763 | 12167955 |
| 22 | 12248418 | 7968808 |
| 23 | 11301760 | 7907914 |
| 24 | 7929557 | 12115207 |
