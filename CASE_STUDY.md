# Churn and retention economics

## Decision

Which customers should a subscription business consider for outreach, and how does the estimated return change with campaign size?

## Approach

The pipeline compares logistic regression and XGBoost using validation average precision. It reserves a test split for evaluation and ranks customers by predicted churn probability. The dashboard lets a user vary the assumed save rate, contact cost, and retained months.

## Economics

For a targeted customer, expected retained revenue is churn probability × assumed save rate × monthly charge × retained months. The simulator subtracts contact costs from the sum across targeted customers.

## Interpretation

This is a scenario calculation. A high churn score does not establish that an offer will prevent churn. Validate probabilities, estimate incremental save rates with a controlled experiment, and account for margins and offer costs before making budget decisions. Synthetic data is included solely for demonstrations and pipeline checks; it does not support business conclusions.
