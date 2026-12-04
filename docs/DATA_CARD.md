# Data Card: UCI AI4I 2020 Predictive Maintenance Dataset

## 1. Dataset overview

| Field | Description |
|---|---|
| Dataset name | AI4I 2020 Predictive Maintenance Dataset |
| Source | UCI Machine Learning Repository |
| DOI | [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) |
| Dataset type | Synthetic industrial predictive maintenance data |
| Original records | 10,000 |
| Original columns | 14 |
| Failure records | 339 |
| Overall failure rate | 3.39% |
| Primary task | Binary machine-failure classification |
| Intended project use | Educational analysis and model evaluation |

## 2. Purpose and context

The AI4I 2020 dataset is used in this project to demonstrate a predictive maintenance workflow. The project examines whether machine operating measurements can help identify records associated with machine failure.

The hypothetical stakeholder is a maintenance manager interested in identifying machines that may warrant additional inspection. There is no real sponsoring organization, and the stakeholder needs described in the project are assumptions rather than documented operational requirements.

The dataset is synthetic. Its records do not establish how a model would perform on actual industrial equipment or in a particular manufacturing environment.

## 3. Data contents

The original dataset contains 10,000 records and 14 columns. It includes machine operating measurements, machine identifiers or product information, a failure target, and individual failure-mode indicators.

The five operating measurements used as model predictors are:

| Feature | Description |
|---|---|
| Air temperature | Machine air temperature measurement |
| Process temperature | Machine process temperature measurement |
| Rotational speed | Machine rotational speed |
| Torque | Machine torque measurement |
| Tool wear | Machine tool-wear measurement |

The target variable is the machine-failure indicator. The project evaluates whether the five operating measurements can identify records associated with failure.

Identifiers such as UID and Product ID are excluded from the predictors. Individual failure-mode indicators (TWF, HDF, PWF, OSF, and RNF) are also excluded because they could introduce target leakage.

## 4. Data source and collection

The dataset is publicly available through the UCI Machine Learning Repository. The project accesses the data through the public dataset source or the `ucimlrepo` Python package.

The project does not collect new machine sensor readings. It uses the published synthetic dataset for reproducible educational analysis.

**Source:** UCI Machine Learning Repository, AI4I 2020 Predictive Maintenance Dataset. https://doi.org/10.24432/C5HS5C

## 5. Data quality and preprocessing

The original dataset contains 10,000 records, including 339 failure records (3.39%). The dataset includes both operating measurements and failure-related fields.

The project applies preprocessing before model training. Identifiers and failure-mode indicators are excluded from the model predictors to reduce the risk of leakage. The data are divided into training, validation, and test partitions.

| Partition | Records | Failure records |
|---|---:|---:|
| Training | 6,400 | 217 |
| Validation | 1,600 | 54 |
| Test | 2,000 | 68 |
| **Total** | **10,000** | **339** |

The partitions use stratified sampling with random state 42. The validation partition is used to select the classification cutoff. The test partition is reserved for final evaluation.

The project also includes preprocessing and pipeline tests to check expected behavior and detect certain pipeline failures. Passing these tests supports reproducibility of the implemented workflow; it does not establish that the synthetic data represent real equipment.

## 6. Known limitations

- **Synthetic data:** The dataset is not a substitute for measurements collected from actual industrial equipment.
- **Limited representativeness:** The records may not represent the operating conditions, equipment types, environments, or failure patterns of a particular organization.
- **Failure generation:** The dataset includes procedurally determined failure cases and a smaller number of randomly assigned instances. These labels may not reflect the full complexity of real equipment failures.
- **Class imbalance:** Only 3.39% of the original records are failures, so a model can appear accurate while missing important failure cases.
- **Limited operational context:** The dataset does not establish maintenance costs, downtime, inspection capacity, or the consequences of individual predictions in a real facility.
- **No demonstrated fairness across machine types:** The project has not established that model performance is consistent across the dataset's machine types.

## 7. Appropriate and inappropriate uses

### Appropriate uses

- Educational demonstrations of predictive maintenance classification.
- Reproducible experimentation with preprocessing and model evaluation.
- Comparing a trained classifier against a simple baseline.
- Examining recall, precision, F1 score, and false alarm rate.
- Demonstrating how predictions could inform further investigation in a simulated maintenance workflow.

### Inappropriate uses

- Making actual maintenance, production, repair, replacement, or safety decisions.
- Replacing physical inspections, established safety procedures, or qualified maintenance personnel.
- Treating a negative prediction as proof that a machine is safe or will not fail.
- Claiming that results on this synthetic dataset establish performance on real industrial equipment.
- Treating overall model performance as proof that the model works equally well across machine types.

## 8. Privacy, licensing, and access

The project uses a public synthetic dataset and does not require personal information to perform its analysis. The team documented cleanup of files that could expose personal information during project development.

The dataset is accessed through the UCI Machine Learning Repository. Users should review the source's current terms and licensing information before redistributing the dataset or using it outside this educational project.

## 9. Recommended future work

Before considering any real-world application, the dataset and resulting model would need to be evaluated using representative real equipment data. Future work should also examine performance across machine types, investigate the stability of results across different data splits, and evaluate whether the available measurements and failure labels reflect the intended operational environment.
