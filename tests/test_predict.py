"""Tests for ``src/predict/predict.py``, the single-transaction helper.

Run from the repo root:

    python -m unittest discover -s tests -v

The model and the scaler live outside the repo, so these tests never load a
real file: ``joblib.load`` is replaced with a stub that returns whatever the
test hands it, and the scaler is a real ``RobustScaler`` fitted on a few rows.
"""

import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import predict as predict_module


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def transaction_frame(rows=3):
    return pd.DataFrame(
        {
            "Time": [10, 20, 30][:rows],
            "V1": [0.1, 0.2, 0.3][:rows],
            "Amount": [100.0, 200.0, 300.0][:rows],
        }
    )


class FakeModel:
    def __init__(self, prediction=1, probability=0.87):
        self.prediction = prediction
        self.probability = probability
        self.seen = None

    def predict(self, frame):
        self.seen = frame
        return np.array([self.prediction])

    def predict_proba(self, frame):
        return np.array([[1 - self.probability, self.probability]])


class LoadModelTests(unittest.TestCase):

    def test_returns_the_loaded_model(self):
        # The function used to end with a bare ``return``, so callers got
        # None and the first prediction raised AttributeError.
        sentinel = object()
        with mock.patch.object(predict_module.joblib, "load", return_value=sentinel):
            self.assertIs(quiet(predict_module.load_model), sentinel)

    def test_returns_the_loaded_scaler(self):
        sentinel = object()
        with mock.patch.object(predict_module.joblib, "load", return_value=sentinel):
            self.assertIs(quiet(predict_module.load_scaler), sentinel)


class PreprocessTransactionTests(unittest.TestCase):

    def setUp(self):
        fit_frame = pd.DataFrame({"Time": [0, 10, 20, 30], "Amount": [1.0, 2.0, 3.0, 4.0]})
        self.scaler = RobustScaler().fit(fit_frame)

    def test_scales_time_and_amount(self):
        raw = transaction_frame()
        result = quiet(predict_module.preprocess_transaction, raw, self.scaler)
        expected = self.scaler.transform(raw[["Time", "Amount"]])
        self.assertTrue(np.allclose(result[["Time", "Amount"]].to_numpy(), expected))

    def test_leaves_the_other_columns_alone(self):
        raw = transaction_frame()
        result = quiet(predict_module.preprocess_transaction, raw, self.scaler)
        self.assertTrue(result["V1"].equals(raw["V1"]))

    def test_does_not_modify_the_input_frame(self):
        raw = transaction_frame()
        before = raw.copy()
        quiet(predict_module.preprocess_transaction, raw, self.scaler)
        self.assertTrue(raw.equals(before))


class PredictTransactionTests(unittest.TestCase):

    def test_returns_the_label_and_the_probability(self):
        model = FakeModel(prediction=1, probability=0.87)
        label, probability = quiet(
            predict_module.predict_transaction,
            model,
            transaction_frame(),
        )
        self.assertEqual(label, 1)
        self.assertAlmostEqual(probability, 0.87)

    def test_hands_the_frame_to_the_model(self):
        model = FakeModel()
        frame = transaction_frame()
        quiet(predict_module.predict_transaction, model, frame)
        self.assertTrue(model.seen.equals(frame))


if __name__ == "__main__":
    unittest.main()
