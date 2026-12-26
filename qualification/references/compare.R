# Public, seeded two-file comparison. Only the evaluator sees entity labels.
library(exchanger)
library(salso)
library(chomper)
stopifnot(packageVersion("salso") == "0.3.80",
          packageVersion("exchanger") == "0.3.0",
          packageVersion("chomper") == "0.1.5")
set.seed(73601)
n <- c(10, 10)
id <- c(1:10, sample(4:13))
x <- data.frame(a = sample(1:5, 13, TRUE)[id],
                b = sample(1:5, 13, TRUE)[id],
                c = sample(1:6, 13, TRUE)[id],
                d = sample(1:7, 13, TRUE)[id])
x[12, 1] <- x[12, 1] %% 5 + 1
x[15, 2] <- x[15, 2] %% 5 + 1
x[19, 3] <- x[19, 3] %% 6 + 1
truth <- outer(id, id, "==")
mask <- upper.tri(truth)
report <- function(model, p, choice) {
    stopifnot(all(dim(p) == c(20,20)), all(is.finite(p)), length(choice) == 20,
              max(abs(p-t(p))) < 1e-8, min(p) >= 0, max(p) <= 1+1e-8)
    linked <- outer(as.integer(choice), as.integer(choice), "==")
    cat(sprintf("RESULT %s brier=%.8f tp=%d fp=%d fn=%d\n", model,
                mean((p[mask]-truth[mask])^2),sum(mask & linked & truth),
                sum(mask & linked & !truth),sum(mask & !linked & truth)))
}
params <- lapply(x, function(col) CategoricalAttribute(BetaRV(1,9)))
fit <- run_inference(exchanger(x, params, PitmanYorRP(alpha=GammaRV(1,1), d=BetaRV(1,1))),
                     n_samples=400, thin_interval=2, burnin_interval=500)
samples <- as.matrix(extract(fit,"links"))
stopifnot(ncol(samples)==20, nrow(samples)==400)
similarity <- Reduce("+", lapply(seq_len(nrow(samples)),function(k)
    outer(samples[k,], samples[k,], "==")))/nrow(samples)
report("exchanger-salso-binder",similarity,salso(samples,loss=binder(),nCores=1))
report("exchanger-salso-VI",similarity,salso(samples,loss=VI(),nCores=1))
# The fourth field has seven ordered levels. CAVI models normalized distance.
x$d <- x$d / 7
fit2 <- chomperCAVI(x=list(x[1:10,],x[11:20,]), k=2, n=n, N=sum(n), p=4,
    M=c(5,5,6), discrete_fields=1:3, continuous_fields=4,
    hyper_beta=matrix(rep(c(1,9),4),ncol=2,byrow=TRUE),
    hyper_phi=rep(2,3),hyper_tau=rep(0.01,3),hyper_epsilon_discrete=rep(0,3),
    hyper_epsilon_continuous=0.001,hyper_sigma=matrix(c(0.01,0.01),nrow=1),
    verbose_internal=FALSE)
psm <- psm_vi(fit2$nu)
report("chomper-CAVI-salso-binder",psm,salso(psm,loss="binder.psm",
       probSequentialAllocation=1,maxZealousAttempts=0,nCores=1))
