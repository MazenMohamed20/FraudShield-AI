"""Tests for the preprocessing helpers in ``src/preprocessing.py``.

Run from the repo root:

    python -m unittest discover -s tests -v

The raw credit-card dataset is not in the repo, so every test builds a small
synthetic frame with the same columns (Time, Amount, a few V features, Class)
and passes it to the functions directly. Nothing here reads the Kaggle CSV or
writes to the author's local paths.
"""

import contextlib
import io
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import (
    apply_smote,
    feature_scaling,
    remove_duplicates,
    split_data,
    split_features_target,
)


def quiet(function, *args, **kwargs):
    """Run a function that prints progress banners and keep the output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def make_frame(rows=200, frauds=20, seed=7):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "Time": rng.integers(0, 172_800, rows),
            "V1": rng.normal(0, 1, rows),
            "V2": rng.normal(0, 1, rows),
            "V3": rng.normal(0, 1, rows),
            "Amount": rng.uniform(1, 500, rows).round(2),
            "Class": [1] * frauds + [0] * (rows - frauds),
        }
    )
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


class RemoveDuplicatesTests(unittest.TestCase):

    def test_drops_repeated_rows_and_reindexes(self):
        frame = make_frame(rows=20, frauds=2)
        doubled = pd.concat([frame, frame], ignore_index=True)
        result = quiet(remove_duplicates, doubled)
        self.assertEqual(len(result), len(frame))
        self.assertEqual(list(result.index), list(range(len(frame))))

    def test_keeps_the_frame_when_there_are_no_duplicates(self):
        frame = make_frame(rows=20, frauds=2)
        result = quiet(remove_duplicates, frame)
        self.assertEqual(len(result), 20)


class SplitFeaturesTargetTests(unittest.TestCase):

    def test_target_is_the_class_column(self):
        frame = make_frame(rows=50, frauds=5)
        features, target = quiet(split_features_target, frame)
        self.assertNotIn("Class", features.columns)
        self.assertEqual(target.name, "Class")
        self.assertEqual(int(target.sum()), 5)


class SplitDataTests(unittest.TestCase):

    def test_takes_a_fifth_for_the_test_split(self):
        frame = make_frame(rows=200, frauds=20)
        features, target = quiet(split_features_target, frame)
        X_train, X_test, y_train, y_test = quiet(split_data, features, target)
        self.assertEqual(len(X_train), 160)
        self.assertEqual(len(X_test), 40)

    def test_keeps_the_fraud_share_in_both_splits(self):
        frame = make_frame(rows=200, frauds=20)
        features, target = quiet(split_features_target, frame)
        _, _, y_train, y_test = quiet(split_data, features, target)
        self.assertEqual(int(y_train.sum()), 16)
        self.assertEqual(int(y_test.sum()), 4)

    def test_the_same_seed_gives_the_same_split(self):
        frame = make_frame(rows=200, frauds=20)
        features, target = quiet(split_features_target, frame)
        first = quiet(split_data, features, target)
        second = quiet(split_data, features, target)
        self.assertTrue(first[0].equals(second[0]))


class FeatureScalingTests(unittest.TestCase):

    def setUp(self):
        frame = make_frame(rows=200, frauds=20)
        features, target = quiet(split_features_target, frame)
        self.X_train, self.X_test, _, _ = quiet(split_data, features, target)

    def test_time_and_amount_are_scaled(self):
        train, _, scaler = quiet(feature_scaling, self.X_train, self.X_test)
        expected = scaler.transform(self.X_train[["Time", "Amount"]])
        self.assertTrue(np.allclose(train[["Time", "Amount"]].to_numpy(), expected))
        self.assertFalse(
            np.allclose(
                train["Amount"].to_numpy(),
                self.X_train["Amount"].to_numpy(),
            )
        )

    def test_other_columns_are_left_alone(self):
        train, _, _ = quiet(feature_scaling, self.X_train, self.X_test)
        self.assertTrue(train["V1"].equals(self.X_train["V1"]))
        self.assertTrue(train["V2"].equals(self.X_train["V2"]))

    def test_the_scaler_is_fitted_on_the_training_split(self):
        _, _, scaler = quiet(feature_scaling, self.X_train, self.X_test)
        expected = self.X_train[["Time", "Amount"]].median().to_numpy()
        self.assertTrue(np.allclose(scaler.center_, expected))

    def test_the_test_split_is_transformed_with_the_training_statistics(self):
        _, test, scaler = quiet(feature_scaling, self.X_train, self.X_test)
        expected = scaler.transform(self.X_test[["Time", "Amount"]])
        self.assertTrue(np.allclose(test[["Time", "Amount"]].to_numpy(), expected))

    def test_the_inputs_are_not_modified(self):
        before = self.X_train.copy()
        quiet(feature_scaling, self.X_train, self.X_test)
        self.assertTrue(self.X_train.equals(before))


class SmoteTests(unittest.TestCase):

    def test_balances_the_two_classes(self):
        frame = make_frame(rows=200, frauds=20)
        features, target = quiet(split_features_target, frame)
        X_train, _, y_train, _ = quiet(split_data, features, target)
        _, balanced = quiet(apply_smote, X_train, y_train)
        counts = balanced.value_counts()
        self.assertEqual(counts[0], counts[1])

    def test_keeps_the_original_rows(self):
        frame = make_frame(rows=200, frauds=20)
        features, target = quiet(split_features_target, frame)
        X_train, _, y_train, _ = quiet(split_data, features, target)
        X_balanced, y_balanced = quiet(apply_smote, X_train, y_train)
        self.assertEqual(len(X_balanced), len(y_balanced))
        self.assertGreaterEqual(len(X_balanced), len(X_train))


if __name__ == "__main__":
    unittest.main()
