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
    stopifnot(identical(dim(p),dim(truth)), all(is.finite(p)), length(choice) == nrow(truth),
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
fit2 <- chomperCAVI(x=list(as.matrix(x[1:10,]),as.matrix(x[11:20,])), k=2, n=n, N=sum(n), p=4,
    M=c(5,5,6), discrete_fields=1:3, continuous_fields=4,
    hyper_beta=matrix(rep(c(1,9),4),ncol=2,byrow=TRUE),
    hyper_phi=rep(2,3),hyper_tau=rep(0.01,3),hyper_epsilon_discrete=rep(0,3),
    hyper_epsilon_continuous=0.001,hyper_sigma=matrix(c(0.01,0.01),nrow=1),
    verbose_internal=FALSE)
psm <- psm_vi(fit2$nu)
report("chomper-CAVI-salso-binder",psm,salso(psm,loss="binder.psm",
       probSequentialAllocation=1,maxZealousAttempts=0,nCores=1))

# The frozen SN fold has the same 126756 pairs as the LI full-panel study.
# Do not send entity labels to any fitted model or partition estimator.
sn <- read.csv(file.path(Sys.getenv("HOME"), "sn.csv"), colClasses="character",
               na.strings=NULL, stringsAsFactors=FALSE)
truth <- outer(sn$gold,sn$gold,"==")
mask <- upper.tri(truth)
stopifnot(nrow(sn)==504, sum(mask & truth)==88)
obs <- data.frame(lapply(sn[1:5],function(v) as.integer(factor(v))))
params <- lapply(obs, function(col) CategoricalAttribute(BetaRV(1,9)))
set.seed(73602)
fit <- run_inference(exchanger(obs, params, PitmanYorRP(alpha=GammaRV(1,1), d=BetaRV(1,1))),
                     n_samples=400, thin_interval=2, burnin_interval=500)
samples <- as.matrix(extract(fit,"links"))
stopifnot(ncol(samples)==504,nrow(samples)==400)
similarity <- matrix(0,504,504)
for (s in seq_len(nrow(samples))) {
    similarity <- similarity + outer(samples[s,],samples[s,],"==")
}
similarity <- similarity / nrow(samples)
report("SN-exchanger-salso-binder",similarity,salso(samples,loss=binder(),nRuns=8,nCores=1))
report("SN-exchanger-salso-VI",similarity,salso(samples,loss=VI(),nRuns=8,nCores=1))

# Treat the same input as a single registry with within-file duplicates.
obs$width <- as.numeric(sn$width)/max(as.numeric(sn$width))
fit2 <- chomperCAVI(x=list(as.matrix(obs)),k=1,n=504,N=504,p=5,
    M=unname(vapply(obs[1:4],max,integer(1))),discrete_fields=1:4,continuous_fields=5,
    hyper_beta=matrix(rep(c(1,9),5),ncol=2,byrow=TRUE),
    hyper_phi=rep(2,4),hyper_tau=rep(0.01,4),hyper_epsilon_discrete=rep(0,4),
    hyper_epsilon_continuous=0.001,hyper_sigma=matrix(c(0.01,0.01),nrow=1),
    verbose_internal=FALSE)
psm <- psm_vi(fit2$nu)
report("SN-chomper-CAVI-salso-binder",psm,salso(psm,loss="binder.psm",
       probSequentialAllocation=1,maxZealousAttempts=0,nRuns=8,nCores=1))
