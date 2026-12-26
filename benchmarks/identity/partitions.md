# Frozen end-to-end proposal study

Apply the actual scoped provider, native candidate union, joint resolver,
decision policy, SQLite journal and export to two previously inspected
panels from [retrieval revision 3](retrieval_v3.md). Use the same frozen
inputs and all labels, with no fitting. Keep the synthetic three-record
entities (seed 71017) and SN test fold separate. Known sources and periods
are insufficient for an independent temporal split. No model selection
or production threshold is justified from this diagnostic.

To expose the difference between retrieval and inference, sort by normalized
name with input position as a tie breaker and **restrict inference to consecutive
groups of six**, including the final smaller group. Count every positive
crossing this restriction as a false split in the end-to-end pair score.
This is a deliberately bounded exact experiment. Never infer that a missing
edge means a zero probability within a cohort. Between cohorts the evaluated
system assigns zero duplicate probability. Report infinite unconditional
log loss when this fails. Also show the conditional score inside cohorts,
coverage of true links and the fraction of all possible pairs examined.

Use the same frozen comparison probabilities as revision 3, with TF,
trigram and context retrieval and complete union rescoring. Fit no priors.
The joint measure has unit block weight. The top partition is an offline
decision candidate only. Report pair precision, recall and F1, B³, CEAF-e
using one-to-one maximum Dice alignment, LEA with correctly isolated
singletons, false merges per predicted link and false splits per true link.
Report the fraction of all predicted and reference clusters affected by a
merge or split as well. A metric without a denominator is null. Brier and
log loss use marginal probabilities and natural logarithms. Risk is mean
whole-cohort error conditional on top joint mass at least 0, 0.5, 0.8 or
0.95. Coverage is the accepted cohort fraction. These diagnostic thresholds
do not promote any proposal. Record wall time per fresh-database resolution
and cumulative Linux process RSS. Local and remote speed are not comparable.
