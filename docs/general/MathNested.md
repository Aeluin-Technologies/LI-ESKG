# Independent prospective K2 mathematical review

**Disposition.** Amend the new-seat moment and the rare-parent split evaluation before implementation. I reviewed the K2 draft against K1 at f341cb8. The descriptive DBLP–ACM bound is consistent with the previously checked archives.

**Required correction.** At a coarse transition let D=α+m and suppose l≥1. For a tagged arrival, the expected number of old rows at its table is Σ b_j²/D=(m+J)/D. Each other arrival links with probability P. Its expected table size and outside occupancy are therefore

    1 + (m+J)/D + (l−1)P
    (αm+L)/D + (l−1)S.

The draft dropped the old rows. For m=l=α=1 the size must be 1.5. This matters when an arrival later meets a fresh row at the root. An old seated tag has updated outside occupancy (m−b)+l(α+(m−b))/D. Propagate this quantity directly. For surviving waiting marks the stated J′ is correct and L′=L+2l(αm+L)/D+l(l−1)S. Apply all constants to the corresponding status mass when carrying unnormalized moments.

The two-arrival P and S are algebraically correct. At m=0 use P=1/(1+α) and S=α/(1+α) directly. Evaluating α² first can erase separation for admitted tiny α. At the root retain the K1 diagonal M exactly once.

**Law.** Each mixture branch integrates to one under its corresponding restriction of Q. For each represented parent require the sum of child-to-parent mass ratios to be at most one up to relative rounding tolerance. An absolute simplex tolerance alone can admit invalid small parents. Preserve residual support in T or use a positive expansion about the fresh term. The fine and coarse rising-factorial corrections and common terminal divisor follow by sequential seating at fixed θ=n. At the fine stage source counts conditional on m must use the product of their binomial weights. Uniform selection applies within each source. At the coarse stage c is shared and the remaining positions are exchangeable. Distinct pooled singleton colours never have an initial common table. Carry joint tagged moments through every aggregation, including waiting L.

**Checks and scope.** Add a mixed fine/coarse/fresh regression, m=0 tiny-parent arithmetic, saturated support, asymmetrical source rates, irregular singleton pools and permutations to the independent latent and partition oracle. Test rare tails on the log scale. Check c=0 against K1 for both projections. Pooled and hierarchical predictions agree for one source across T and U together. The unobserved source's posterior moments need not agree. Use full cell log evidences through U with the stated (5,3,3,5)/16 prior. Freeze the contrast count and signs before scoring (56 if both comparators carry both margins), with common entity draws, unchanged streams and matched archived controls. Admission or numerical failures must retain their denominator. These reused frames cannot validate selection or general source transfer.
