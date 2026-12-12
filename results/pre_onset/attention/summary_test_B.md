# GAT attention analysis (test_B, 4000 windows per group)

Entropy: mean normalised row entropy, 1 = uniform over allowed neighbours. ρ(recv, obs): Spearman between attention a variable receives and its observed rate. Ablated = graph-branch output replaced by its mean (vitals MAE in normalised units).

| Run | Snapshot (ep.) | Entropy L1 / L2 | ρ(recv, obs) L1 / L2 | AUROC → ablated | AUPRC → ablated | Vitals MAE → ablated |
|---|---|---|---|---|---|---|
| gat_clinical_prior s0 | risk (11) | 0.908 / 0.971 | 0.540 / 0.098 | 0.659 → 0.670 | 0.400 → 0.403 | 0.620 → 0.646 |
| gat_clinical_prior s0 | vitals (19) | 0.914 / 0.956 | 0.544 / -0.098 | 0.646 → 0.659 | 0.396 → 0.401 | 0.611 → 0.644 |
| gat_clinical_prior s1 | risk (20) | 0.913 / 0.990 | 0.457 / -0.061 | 0.652 → 0.662 | 0.396 → 0.392 | 0.607 → 0.643 |
| gat_clinical_prior s1 | vitals (19) | 0.915 / 0.988 | 0.468 / 0.006 | 0.647 → 0.656 | 0.401 → 0.395 | 0.613 → 0.650 |
| gat_clinical_prior s2 | risk (14) | 0.873 / 0.924 | 0.408 / 0.262 | 0.658 → 0.666 | 0.402 → 0.396 | 0.619 → 0.653 |
| gat_clinical_prior s2 | vitals (27) | 0.879 / 0.922 | 0.375 / 0.209 | 0.662 → 0.672 | 0.417 → 0.409 | 0.608 → 0.655 |
| gat_correlation s0 | risk (16) | 0.941 / 0.985 | 0.102 / -0.096 | 0.664 → 0.671 | 0.411 → 0.406 | 0.615 → 0.648 |
| gat_correlation s0 | vitals (29) | 0.921 / 0.960 | 0.148 / -0.028 | 0.644 → 0.649 | 0.402 → 0.395 | 0.603 → 0.645 |
| gat_correlation s1 | risk (28) | 0.917 / 0.951 | 0.205 / -0.079 | 0.643 → 0.657 | 0.405 → 0.403 | 0.610 → 0.652 |
| gat_correlation s1 | vitals (28) | 0.917 / 0.951 | 0.205 / -0.079 | 0.643 → 0.657 | 0.405 → 0.403 | 0.610 → 0.652 |
| gat_correlation s2 | risk (16) | 0.929 / 0.957 | 0.106 / -0.081 | 0.660 → 0.670 | 0.406 → 0.398 | 0.607 → 0.648 |
| gat_correlation s2 | vitals (27) | 0.918 / 0.962 | 0.110 / -0.057 | 0.662 → 0.671 | 0.403 → 0.402 | 0.605 → 0.648 |
| gat_none s0 | risk (11) | – / – | – / – | 0.673 → 0.674 | 0.412 → 0.406 | 0.620 → 0.651 |
| gat_none s0 | vitals (17) | – / – | – / – | 0.659 → 0.660 | 0.408 → 0.395 | 0.605 → 0.645 |
| gat_none s1 | risk (6) | – / – | – / – | 0.683 → 0.686 | 0.434 → 0.433 | 0.619 → 0.643 |
| gat_none s1 | vitals (15) | – / – | – / – | 0.663 → 0.662 | 0.401 → 0.393 | 0.613 → 0.648 |
| gat_none s2 | risk (27) | – / – | – / – | 0.656 → 0.659 | 0.407 → 0.404 | 0.601 → 0.646 |
| gat_none s2 | vitals (28) | – / – | – / – | 0.651 → 0.657 | 0.398 → 0.394 | 0.600 → 0.647 |
| gat_random s0 | risk (22) | 0.822 / 0.980 | 0.648 / 0.190 | 0.633 → 0.645 | 0.395 → 0.395 | 0.617 → 0.654 |
| gat_random s0 | vitals (27) | 0.813 / 0.978 | 0.658 / 0.221 | 0.640 → 0.649 | 0.397 → 0.398 | 0.612 → 0.650 |
| gat_random s1 | risk (26) | 0.743 / 0.925 | 0.595 / 0.329 | 0.650 → 0.664 | 0.416 → 0.415 | 0.608 → 0.653 |
| gat_random s1 | vitals (25) | 0.736 / 0.928 | 0.609 / 0.337 | 0.643 → 0.652 | 0.388 → 0.386 | 0.611 → 0.656 |
| gat_random s2 | risk (20) | 0.801 / 0.898 | 0.683 / 0.362 | 0.656 → 0.663 | 0.407 → 0.396 | 0.606 → 0.654 |
| gat_random s2 | vitals (24) | 0.787 / 0.853 | 0.685 / 0.410 | 0.657 → 0.669 | 0.401 → 0.400 | 0.610 → 0.658 |
| gat_transformer s0 | risk (30) | 0.841 / 0.917 | 0.918 / 0.684 | 0.651 → 0.663 | 0.408 → 0.408 | 0.613 → 0.668 |
| gat_transformer s0 | vitals (30) | 0.841 / 0.917 | 0.918 / 0.684 | 0.651 → 0.663 | 0.408 → 0.408 | 0.613 → 0.668 |
| gat_transformer s1 | risk (22) | 0.831 / 0.887 | 0.875 / 0.688 | 0.662 → 0.662 | 0.411 → 0.399 | 0.619 → 0.683 |
| gat_transformer s1 | vitals (28) | 0.821 / 0.867 | 0.881 / 0.674 | 0.650 → 0.657 | 0.402 → 0.393 | 0.608 → 0.674 |
| gat_transformer s2 | risk (8) | 0.880 / 0.893 | 0.877 / 0.782 | 0.664 → 0.669 | 0.411 → 0.400 | 0.633 → 0.661 |
| gat_transformer s2 | vitals (15) | 0.868 / 0.858 | 0.877 / 0.551 | 0.666 → 0.672 | 0.413 → 0.406 | 0.620 → 0.650 |

## Learned graph vs clinical prior

| Run | Snapshot | Layer | Mass on prior edges | Uniform would give | Top-20 precision | Top edges |
|---|---|---|---|---|---|---|
| gat_transformer s0 | risk | 1 | 0.164 | 0.186 | 0.10 | pH->MAP, BaseExcess->MAP, PTT->MAP, Lactate->MAP, AST->MAP |
| gat_transformer s0 | risk | 2 | 0.175 | 0.186 | 0.05 | PTT->HR, HCO3->HR, pH->HR, FiO2->HR, BaseExcess->HR |
| gat_transformer s0 | vitals | 1 | 0.164 | 0.186 | 0.10 | pH->MAP, BaseExcess->MAP, PTT->MAP, Lactate->MAP, AST->MAP |
| gat_transformer s0 | vitals | 2 | 0.175 | 0.186 | 0.05 | PTT->HR, HCO3->HR, pH->HR, FiO2->HR, BaseExcess->HR |
| gat_transformer s1 | risk | 1 | 0.171 | 0.186 | 0.05 | PTT->DBP, BUN->DBP, Alkalinephos->DBP, Bilirubin_total->DBP, Lactate->DBP |
| gat_transformer s1 | risk | 2 | 0.174 | 0.186 | 0.25 | Fibrinogen->Resp, HCO3->Resp, Magnesium->Resp, AST->Resp, BUN->Resp |
| gat_transformer s1 | vitals | 1 | 0.171 | 0.186 | 0.10 | Calcium->DBP, BUN->DBP, PTT->DBP, pH->DBP, Alkalinephos->DBP |
| gat_transformer s1 | vitals | 2 | 0.175 | 0.186 | 0.20 | Fibrinogen->Resp, Magnesium->Resp, BUN->Resp, AST->Resp, HCO3->Resp |
| gat_transformer s2 | risk | 1 | 0.161 | 0.186 | 0.10 | Lactate->MAP, BaseExcess->MAP, Alkalinephos->MAP, Fibrinogen->MAP, WBC->MAP |
| gat_transformer s2 | risk | 2 | 0.164 | 0.186 | 0.10 | BUN->MAP, Potassium->MAP, PTT->MAP, Lactate->MAP, HCO3->MAP |
| gat_transformer s2 | vitals | 1 | 0.160 | 0.186 | 0.10 | HCO3->MAP, FiO2->MAP, AST->MAP, BaseExcess->MAP, Lactate->MAP |
| gat_transformer s2 | vitals | 2 | 0.167 | 0.186 | 0.30 | Temp->MAP, Calcium->MAP, HCO3->Resp, Potassium->MAP, BaseExcess->Resp |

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
| gat_random | risk | [1, 2] | -0.02 | -0.02 |
| gat_random | vitals | [0, 1] | -0.03 | -0.03 |
| gat_random | vitals | [0, 2] | -0.07 | -0.07 |
| gat_random | vitals | [1, 2] | -0.02 | -0.02 |
| gat_transformer | risk | [0, 1] | 0.87 | 0.70 |
| gat_transformer | risk | [0, 2] | 0.85 | 0.69 |
| gat_transformer | risk | [1, 2] | 0.90 | 0.79 |
| gat_transformer | vitals | [0, 1] | 0.88 | 0.70 |
| gat_transformer | vitals | [0, 2] | 0.86 | 0.65 |
| gat_transformer | vitals | [1, 2] | 0.90 | 0.77 |
