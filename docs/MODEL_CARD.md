# Model Card: Predictive Maintenance Failure Classification

## 1. Model overview

| Field | Description |
|---|---|
| Project | CIS 480 Predictive Maintenance |
| Model name | Logistic Regression Predictive Maintenance Classifier |
| Model type | Supervised binary classification |
| Framework | Python and scikit-learn |
| Dataset | UCI AI4I 2020 Predictive Maintenance Dataset |
| Target variable | Machine failure |
| Selected classification cutoff | 0.66 |
| Class weighting | Balanced |
| Random state | 42 |
| Model status | Educational prototype; not approved for real-world deployment |

## 2. Intended purpose

The model demonstrates whether machine operating measurements can help identify records associated with machine failure.

Its intended role is to support an educational demonstration of how classification predictions could help prioritize further investigation in a simulated maintenance workflow. The project compares a trained classifier against an all-no-failure baseline and evaluates the tradeoff between detecting failures and generating unnecessary alerts.

The model is not a production-ready predictive maintenance system. It has not been validated using representative real-world equipment data.

## 3. Training data and features

The model was trained and evaluated using the synthetic UCI AI4I 2020 Predictive Maintenance Dataset. The original dataset contains 10,000 records, including 339 failure records.

The model uses five operating measurements:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

The target is the binary machine-failure indicator.

UID and Product ID are excluded because they are identifiers rather than intended operating measurements. The individual failure-mode indicators (TWF, HDF, PWF, OSF, and RNF) are excluded to avoid target leakage.

## 4. Training and evaluation methodology

The dataset was divided using stratified sampling with random state 42.

| Partition | Records | Failure records |
|---|---:|---:|
| Training | 6,400 | 217 |
| Validation | 1,600 | 54 |
| Test | 2,000 | 68 |
| **Total** | **10,000** | **339** |

The Logistic Regression classifier uses balanced class weights to account for the relatively small number of failure records.

The classification cutoff was selected using the validation partition, not the test partition. The project selected 0.66 as the highest-recall cutoff meeting the team's 10% false alarm guideline on validation data.

The final test partition was reserved for evaluating the selected model.

## 5. Test-set performance

At the selected cutoff of 0.66, the model produced the following results:

| Metric | Test result |
|---|---:|
| True negatives | 1,736 |
| False positives | 196 |
| False negatives | 19 |
| True positives | 49 |
| Recall | 72.06% |
| False alarm rate | 10.14% |
| Precision | 20.00% |
| F1 score | 0.3131 |

The model identified 49 of the 68 actual failures in the test set. It missed 19 failures.

It also generated 196 false alarms among 1,932 healthy machines. Of the 245 total alerts, 49 were actual failures. This means approximately four out of five alerts were false positives.

The observed false alarm rate of 10.14% is slightly above the team's 10% guideline. The guideline is a project-defined evaluation target, not a documented requirement from an actual maintenance organization.

## 6. Model interpretation

The model uses five machine operating measurements to estimate the likelihood of a machine-failure record.

The project found torque, rotational speed, and tool wear to be the measurements most associated with failure in the model's interpretation. These relationships should not be treated as proof of causation or as evidence that changing a measurement will prevent a failure.

The model's predictions are classifications based on learned patterns in the synthetic dataset. They do not establish the actual condition or safety of a machine.

## 7. Baseline comparison

The project compares the trained classifier against a simple baseline that always predicts no failure.

The purpose of the baseline is to show whether a trained model can identify failures that a simple no-failure prediction strategy would miss.

The trained model identified 49 of the 68 test failures. However, its false alarm burden and missed failures show why recall alone is not enough to establish model quality.

Precision, recall, F1 score, and false alarm rate should be considered together when interpreting the results.

## 8. Intended and prohibited uses

### Intended uses

- Demonstrate a machine-failure classification workflow for educational purposes.
- Compare model predictions against known outcomes.
- Evaluate recall, precision, F1 score, and false alarm rate.
- Demonstrate how model outputs could inform further investigation in a simulated maintenance workflow.
- Support reproducible learning about preprocessing, model training, threshold selection, and evaluation.

### Prohibited uses

- Do not use the model to make actual maintenance, production, repair, replacement, or safety decisions.
- Do not use predictions to replace physical inspections, established safety procedures, or qualified maintenance personnel.
- Do not assume a negative prediction means a machine is safe or will not fail.
- Do not claim the model is validated for real industrial equipment.
- Do not report recall alone as sufficient evidence of model quality.
- Do not describe the 10% false alarm guideline as met when the observed test rate is 10.14%.

## 9. Limitations and risks

### Synthetic data and generalization

The AI4I 2020 dataset is synthetic. The project has not demonstrated that the model will perform similarly on actual industrial equipment. Real operating conditions, machine types, environments, and failure patterns may differ.

### Missed failures

The model missed 19 of 68 actual failures in the test set. If a prediction were treated as a definitive assessment, a missed failure could go uninvestigated.

### False alarms

The model generated 196 false alarms among 1,932 healthy machines. Unnecessary inspections could consume staff time and reduce confidence in alerts.

### Limited test sample

The test set contained only 68 failures. Performance estimates may vary with different data splits. An earlier multi-seed comparison produced recall values ranging from 58.82% to 80.88%; those results were optimistic because each cutoff was tuned on its own test split.

### Failure-rule boundary behavior

A boundary test found that the model does not consistently reproduce the individual failure rules for machines near known thresholds. This reinforces that the model should not be treated as a direct representation of actual machine-failure logic.

### Machine-type evaluation

The project reports overall performance but has not established whether recall is consistent across machine types. Additional evaluation is needed before making claims about performance across those groups.

## 10. Human oversight and safety

This model is an educational decision-support prototype only. It must not independently determine maintenance actions or machine safety.

In any real maintenance environment, qualified personnel would need to review equipment using physical inspections, established procedures, and other relevant operational information. Normal inspections must continue regardless of model predictions.

A negative prediction must never be interpreted as proof that a machine is safe.

## 11. Deployment and release status

**Current status: Not approved for real-world deployment.**

The project demonstrates a reproducible educational workflow, but its current evidence does not establish operational suitability.

Before any real-world use could be considered, the model would require:

1. Validation using representative real-world machine data.
2. Evaluation across different machine types and operating conditions.
3. Further testing across independent data splits.
4. Stakeholder review of the false alarm rate and acceptable inspection workload.
5. Appropriate safety and release review.
6. A documented decision by responsible stakeholders.

The selected cutoff of 0.66 is for the educational demonstration. It should not be treated as an approved operational threshold.

## 12. Reproducibility and supporting artifacts

The project repository contains supporting materials for reviewing and reproducing the workflow:

| Artifact | Purpose |
|---|---|
| [`src/pipeline.py`](https://github.com/CIS480-G3/CIS480_TeamProj/blob/main/src/pipeline.py) | Runs the predictive maintenance pipeline. |
| [`data/sample/sample_input.csv`](https://github.com/CIS480-G3/CIS480_TeamProj/blob/main/data/sample/sample_input.csv) | Provides sample input for testing. |
| [`README.md`](https://github.com/CIS480-G3/CIS480_TeamProj/blob/main/README.md) | Explains setup and reproduction steps. |
| [`docs/GOVERNANCE.md`](https://github.com/CIS480-G3/CIS480_TeamProj/blob/main/docs/GOVERNANCE.md) | Documents intended use, prohibited uses, and release conditions. |
| [`docs/DATA_CARD.md`](https://github.com/CIS480-G3/CIS480_TeamProj/blob/main/docs/DATA_CARD.md) | Documents the dataset and its limitations. |
| [`docs/MODEL_CARD.md`](https://github.com/CIS480-G3/CIS480_TeamProj/blob/main/docs/MODEL_CARD.md) | Documents the classifier, results, and restrictions. |
| Test suite | Checks pipeline behavior and metric calculations. |

The team recorded a clean-clone test with 16 passing tests at an earlier project milestone and later reported 28 total tests. The final release should be independently verified to confirm the current test count and reproduce the reported results.
