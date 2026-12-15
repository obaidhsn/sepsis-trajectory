# GAT attention analysis (test_A, 4000 windows per group)

Entropy: mean normalised row entropy, 1 = uniform over allowed neighbours. ρ(recv, obs): Spearman between attention a variable receives and its observed rate. Ablated = graph-branch output replaced by its mean (vitals MAE in normalised units).

| Run | Snapshot (ep.) | Entropy L1 / L2 | ρ(recv, obs) L1 / L2 | AUROC → ablated | AUPRC → ablated | Vitals MAE → ablated |
|---|---|---|---|---|---|---|
| gat_clinical_prior s0 | risk (11) | 0.919 / 0.968 | 0.342 / 0.180 | 0.712 → 0.719 | 0.394 → 0.393 | 0.552 → 0.581 |
| gat_clinical_prior s0 | vitals (19) | 0.928 / 0.960 | 0.372 / 0.087 | 0.713 → 0.717 | 0.407 → 0.393 | 0.544 → 0.578 |
| gat_clinical_prior s1 | risk (20) | 0.928 / 0.989 | 0.388 / 0.226 | 0.714 → 0.717 | 0.401 → 0.390 | 0.543 → 0.577 |
| gat_clinical_prior s1 | vitals (19) | 0.931 / 0.989 | 0.377 / 0.269 | 0.710 → 0.714 | 0.405 → 0.388 | 0.543 → 0.580 |
| gat_clinical_prior s2 | risk (14) | 0.869 / 0.926 | 0.336 / 0.268 | 0.728 → 0.729 | 0.406 → 0.396 | 0.554 → 0.590 |
| gat_clinical_prior s2 | vitals (27) | 0.882 / 0.926 | 0.341 / 0.245 | 0.719 → 0.717 | 0.414 → 0.395 | 0.540 → 0.584 |
| gat_correlation s0 | risk (16) | 0.944 / 0.979 | 0.170 / 0.038 | 0.716 → 0.720 | 0.406 → 0.397 | 0.546 → 0.577 |
| gat_correlation s0 | vitals (29) | 0.931 / 0.951 | 0.180 / 0.059 | 0.706 → 0.711 | 0.405 → 0.399 | 0.540 → 0.577 |
| gat_correlation s1 | risk (28) | 0.913 / 0.942 | 0.205 / 0.053 | 0.715 → 0.719 | 0.404 → 0.404 | 0.538 → 0.577 |
| gat_correlation s1 | vitals (28) | 0.913 / 0.942 | 0.205 / 0.053 | 0.715 → 0.719 | 0.404 → 0.404 | 0.538 → 0.577 |
| gat_correlation s2 | risk (16) | 0.932 / 0.957 | 0.116 / 0.013 | 0.720 → 0.716 | 0.398 → 0.374 | 0.549 → 0.586 |
| gat_correlation s2 | vitals (27) | 0.927 / 0.963 | 0.114 / 0.056 | 0.714 → 0.715 | 0.392 → 0.377 | 0.541 → 0.583 |
| gat_none s0 | risk (11) | – / – | – / – | 0.727 → 0.726 | 0.413 → 0.397 | 0.555 → 0.582 |
| gat_none s0 | vitals (17) | – / – | – / – | 0.725 → 0.724 | 0.409 → 0.388 | 0.543 → 0.578 |
| gat_none s1 | risk (6) | – / – | – / – | 0.738 → 0.739 | 0.419 → 0.414 | 0.553 → 0.573 |
| gat_none s1 | vitals (15) | – / – | – / – | 0.718 → 0.713 | 0.404 → 0.391 | 0.546 → 0.579 |
| gat_none s2 | risk (27) | – / – | – / – | 0.718 → 0.717 | 0.417 → 0.410 | 0.538 → 0.580 |
| gat_none s2 | vitals (28) | – / – | – / – | 0.719 → 0.717 | 0.409 → 0.392 | 0.537 → 0.578 |
| gat_random s0 | risk (22) | 0.842 / 0.982 | 0.648 / 0.335 | 0.714 → 0.720 | 0.423 → 0.407 | 0.548 → 0.584 |
| gat_random s0 | vitals (27) | 0.833 / 0.978 | 0.657 / 0.336 | 0.715 → 0.719 | 0.427 → 0.408 | 0.542 → 0.580 |
| gat_random s1 | risk (26) | 0.764 / 0.916 | 0.642 / 0.239 | 0.704 → 0.708 | 0.402 → 0.397 | 0.546 → 0.586 |
| gat_random s1 | vitals (25) | 0.759 / 0.919 | 0.628 / 0.243 | 0.696 → 0.703 | 0.381 → 0.379 | 0.543 → 0.585 |
| gat_random s2 | risk (20) | 0.819 / 0.917 | 0.692 / 0.414 | 0.727 → 0.725 | 0.425 → 0.392 | 0.543 → 0.585 |
| gat_random s2 | vitals (24) | 0.804 / 0.875 | 0.707 / 0.508 | 0.731 → 0.729 | 0.418 → 0.401 | 0.542 → 0.587 |
| gat_transformer s0 | risk (30) | 0.856 / 0.915 | 0.839 / 0.815 | 0.727 → 0.732 | 0.421 → 0.407 | 0.540 → 0.588 |
| gat_transformer s0 | vitals (30) | 0.856 / 0.915 | 0.839 / 0.815 | 0.727 → 0.732 | 0.421 → 0.407 | 0.540 → 0.588 |
| gat_transformer s1 | risk (22) | 0.858 / 0.887 | 0.787 / 0.782 | 0.708 → 0.712 | 0.403 → 0.396 | 0.543 → 0.598 |
| gat_transformer s1 | vitals (28) | 0.850 / 0.870 | 0.825 / 0.780 | 0.713 → 0.716 | 0.404 → 0.400 | 0.541 → 0.594 |
| gat_transformer s2 | risk (8) | 0.895 / 0.886 | 0.816 / 0.926 | 0.732 → 0.733 | 0.392 → 0.381 | 0.556 → 0.588 |
| gat_transformer s2 | vitals (15) | 0.887 / 0.844 | 0.813 / 0.773 | 0.733 → 0.730 | 0.413 → 0.403 | 0.547 → 0.581 |

## Learned graph vs clinical prior

| Run | Snapshot | Layer | Mass on prior edges | Uniform would give | Top-20 precision | Top edges |
|---|---|---|---|---|---|---|
| gat_transformer s0 | risk | 1 | 0.174 | 0.186 | 0.10 | Lactate->MAP, AST->MAP, Bilirubin_direct->MAP, TroponinI->MAP, Bilirubin_total->MAP |
| gat_transformer s0 | risk | 2 | 0.179 | 0.186 | 0.05 | PTT->HR, HCO3->HR, BUN->HR, O2Sat->HR, pH->HR |
| gat_transformer s0 | vitals | 1 | 0.174 | 0.186 | 0.10 | Lactate->MAP, AST->MAP, Bilirubin_direct->MAP, TroponinI->MAP, Bilirubin_total->MAP |
| gat_transformer s0 | vitals | 2 | 0.179 | 0.186 | 0.05 | PTT->HR, HCO3->HR, BUN->HR, O2Sat->HR, pH->HR |
| gat_transformer s1 | risk | 1 | 0.180 | 0.186 | 0.10 | BUN->MAP, PTT->MAP, Calcium->MAP, Alkalinephos->MAP, Bilirubin_total->MAP |
| gat_transformer s1 | risk | 2 | 0.180 | 0.186 | 0.30 | Fibrinogen->Resp, AST->Resp, Magnesium->Resp, Bilirubin_direct->Resp, BUN->Resp |
| gat_transformer s1 | vitals | 1 | 0.180 | 0.186 | 0.10 | BUN->MAP, Calcium->MAP, PTT->MAP, Lactate->MAP, TroponinI->MAP |
| gat_transformer s1 | vitals | 2 | 0.180 | 0.186 | 0.30 | Fibrinogen->Resp, AST->Resp, BUN->Resp, Magnesium->Resp, HCO3->Resp |
| gat_transformer s2 | risk | 1 | 0.167 | 0.186 | 0.10 | Lactate->MAP, TroponinI->MAP, Alkalinephos->MAP, Fibrinogen->MAP, Bilirubin_total->MAP |
| gat_transformer s2 | risk | 2 | 0.168 | 0.186 | 0.10 | BUN->MAP, PTT->MAP, Creatinine->MAP, Lactate->MAP, AST->MAP |
| gat_transformer s2 | vitals | 1 | 0.167 | 0.186 | 0.10 | TroponinI->MAP, Lactate->MAP, AST->MAP, Alkalinephos->MAP, Calcium->MAP |
| gat_transformer s2 | vitals | 2 | 0.171 | 0.186 | 0.05 | Creatinine->MAP, BUN->MAP, Temp->MAP, Potassium->MAP, Calcium->MAP |

## Seed stability of the mean attention map (Spearman, off-diagonal)

| Experiment | Snapshot | Seeds | Layer 1 | Layer 2 |
|---|---|---|---|---|
| gat_clinical_prior | risk | [0, 1] | 1.00 | 1.00 |
| gat_clinical_prior | risk | [0, 2] | 1.00 | 1.00 |
| gat_clinical_prior | risk | [1, 2] | 1.00 | 1.00 |
| gat_clinical_prior | vitals | [0, 1] | 1.00 | 1.00 |
| gat_clinical_prior | vitals | [0, 2] | 1.00 | 1.00 |
| gat_clinical_prior | vitals | [1, 2] | 1.00 | 1.00 |
| gat_correlation | risk | [0, 1] | 1.00 | 1.00 |
| gat_correlation | risk | [0, 2] | 1.00 | 1.00 |
| gat_correlation | risk | [1, 2] | 1.00 | 1.00 |
| gat_correlation | vitals | [0, 1] | 1.00 | 1.00 |
| gat_correlation | vitals | [0, 2] | 1.00 | 1.00 |
| gat_correlation | vitals | [1, 2] | 1.00 | 1.00 |
| gat_none | risk | [0, 1] | nan | nan |
| gat_none | risk | [0, 2] | nan | nan |
| gat_none | risk | [1, 2] | nan | nan |
| gat_none | vitals | [0, 1] | nan | nan |
| gat_none | vitals | [0, 2] | nan | nan |
| gat_none | vitals | [1, 2] | nan | nan |
| gat_random | risk | [0, 1] | -0.03 | -0.03 |
| gat_random | risk | [0, 2] | -0.07 | -0.07 |
| gat_random | risk | [1, 2] | -0.03 | -0.03 |
| gat_random | vitals | [0, 1] | -0.03 | -0.03 |
| gat_random | vitals | [0, 2] | -0.07 | -0.07 |
| gat_random | vitals | [1, 2] | -0.03 | -0.03 |
| gat_transformer | risk | [0, 1] | 0.85 | 0.73 |
| gat_transformer | risk | [0, 2] | 0.79 | 0.75 |
| gat_transformer | risk | [1, 2] | 0.87 | 0.80 |
| gat_transformer | vitals | [0, 1] | 0.86 | 0.75 |
| gat_transformer | vitals | [0, 2] | 0.82 | 0.70 |
| gat_transformer | vitals | [1, 2] | 0.89 | 0.77 |
