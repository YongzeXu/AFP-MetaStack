Test predictions corresponding to manuscript Tables 2 and 3

test_set1_predictions.csv: 1,757 proteins; AFP-LSE, AFP-SRC, AFProPred,
VotePLMs-AFP, AFP-MCDF, and AFP-MetaStack.
test_set2_predictions.csv: 153 proteins; the same models plus AFPDeepPred.
Rows follow the released test-set order. Label 1 = AFP; label 0 = non-AFP.
ACC, SN, SP, MCC, and AUC recalculated from each included model match the
corresponding manuscript table after rounding.

AFP-SRC provides a decision score (larger = more AFP-like), not a probability;
its classes use minimum reconstruction residual. Other score columns are AFP
probabilities. Decisions are retained unchanged, including AFProPred's 0.48
threshold. No fitting, inference, threshold tuning, or score adjustment was done.

AFP-XGB and BERT-DomainAFP, and AFPDeepPred on test set 1, are literature-derived
table entries without retained per-sample predictions matching those entries.
They are not included. No per-sample predictions were inferred from summary metrics.
Only test predictions for Tables 2 and 3 are included; repeated-seed and separate
sequence-only/direct-fusion analyses are outside this package.
