# K1 correction before scoring

My prospective review incorrectly endorsed the two-fresh link formula. I identified the ordered co-seated count but failed to retain the diagonal contribution to the sum of squared table sizes. The saturation and exhaustive checks exposed the error before panel scoring.

Given M retained rows in tables of sizes b, let D=θ+M. The first fresh row opens a new table with probability θ/D or joins table b with probability b/D. The second follows it with probability 1/(D+1) or (b+1)/(D+1), respectively. Thus the conditional link probability is

    [θ + Σ b(b+1)] / [D(D+1)] = [D + Σ b²] / [D(D+1)].

Since Σ b² = M + Σ b(b−1), averaging conditional on colour counts gives

    1/(D+1) + (M + Σ_h J_h) / [D(D+1)].

The omitted term M/[D(D+1)] is positive whenever M>0. For M=1 the corrected result is 1/(θ+1). For one saturated key q=1, substituting J=M(M−1)/(1+θ) recovers 1/(θ+1) at every M, as required by restriction.

At 507ab93, correct the terminal backward fresh value only, adding M times the terminal scale. The terminal count already includes every retained row, even pooled singletons. Prefix, current-group and suffix excess terms must continue carrying only J. Neither evidence nor retention moments change. The local complement remains safe since Σ b² ≤ M² and D≥2M at θ=n. Require the corrected saturation and independent exhaustive checks to pass before scoring.
