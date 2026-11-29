# tests for the preprocessing in pipeline.py
# calls the real function
# saves to a temp folder to protect real data
import pandas as pd
import pytest

import pipeline

# columns the processed data should have
EXPECTED_PROCESSED_COLUMNS = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "Type_H",
    "Type_L",
    "Type_M",
]

# columns that should be removed
REMOVED_COLUMNS = ["UID", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


# run the pipeline once and load both files
@pytest.fixture(scope="module")
def pipeline_output(tmp_path_factory):
    out = tmp_path_factory.mktemp("pipeline_output")
    with pytest.MonkeyPatch.context() as patch:
        # point the pipeline at the temp folder
        patch.setattr(pipeline, "RAW_DATA_DIR", out / "raw")
        patch.setattr(pipeline, "PROC_DATA_DIR", out / "processed")
        patch.setattr(pipeline, "RAW_DATA", out / "raw" / "ai4i2020.csv")
        patch.setattr(
            pipeline, "PROCESSED_DATA", out / "processed" / "ai4i2020_processed.csv"
        )
        # run the real pipeline step
        pipeline.fetch_dataset_to_csv()
        raw = pipeline.load_data("raw")
        processed = pipeline.load_data("processed")
    return raw, processed


# columns should match exactly, in order
def test_processed_columns_match_expected(pipeline_output):
    _, processed = pipeline_output
    assert list(processed.columns) == EXPECTED_PROCESSED_COLUMNS


# ids and failure columns should be gone
def test_processed_removes_identifier_and_failure_mode_columns(pipeline_output):
    _, processed = pipeline_output
    for column in REMOVED_COLUMNS:
        assert column not in processed.columns


# row count should not change
def test_processed_row_count_matches_raw(pipeline_output):
    raw, processed = pipeline_output
    assert len(processed) == len(raw)


# no missing values after processing
def test_processed_has_no_missing_values(pipeline_output):
    _, processed = pipeline_output
    assert processed.isnull().sum().sum() == 0


# processing should not add duplicates
def test_processing_does_not_add_duplicate_rows(pipeline_output):
    raw, processed = pipeline_output
    # raw columns that are left after dropping ids
    raw_features = raw[["Type", "Air temperature", "Process temperature",
                        "Rotational speed", "Torque", "Tool wear",
                        "Machine failure"]]
    assert processed.duplicated().sum() <= raw_features.duplicated().sum()


# each row should have exactly one type
def test_type_is_one_hot_encoded(pipeline_output):
    _, processed = pipeline_output
    type_columns = ["Type_H", "Type_L", "Type_M"]
    assert (processed[type_columns].sum(axis=1) == 1).all()


# target should only be 0 or 1
def test_machine_failure_is_binary(pipeline_output):
    _, processed = pipeline_output
    assert set(processed["Machine failure"].unique()) <= {0, 1}
