"""Original tests assisted by OpenAI tools, 2026-12-08; no live downloads."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from volmemory.data import read_sp500, split_sp500, write_data_metadata
from volmemory.metrics import autocorrelation, block_bootstrap_moments, return_metrics


class DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sp500.csv"

    def csv(self, text):
        self.path.write_text(text, encoding="utf-8")
        return self.path

    def test_fred_missing_holiday_is_removed_before_return(self):
        frame = read_sp500(self.csv("observation_date,SP500\n2022-12-30,100\n2023-01-02,.\n2023-01-03,110\n"))
        self.assertEqual(len(frame), 2)
        self.assertTrue(np.isnan(frame.log_return.iloc[0]))
        self.assertAlmostEqual(frame.log_return.iloc[1], np.log(1.1))
        self.assertEqual(frame.attrs["missing_rows_removed"], 1)

    def test_boundary_return_survives_split(self):
        frame = read_sp500(self.csv("DATE,VALUE\n2022-12-29,99\n2022-12-30,100\n2023-01-03,110\n2023-01-04,121\n"))
        split = split_sp500(frame)
        self.assertEqual(len(split["train"]), 2)
        self.assertAlmostEqual(split["validation"].log_return.iloc[0], np.log(1.1))

    def test_duplicate_dates_are_rejected_even_for_missing_price(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            read_sp500(self.csv("DATE,VALUE\n2022-12-29,99\n2022-12-30,.\n2022-12-30,100\n"))

    def test_unsorted_dates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "chronological"):
            read_sp500(self.csv("DATE,VALUE\n2022-12-30,100\n2022-12-29,99\n"))

    def test_nonpositive_or_nonnumeric_prices_are_rejected(self):
        for value in ("0", "-1", "inf", "broken"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                read_sp500(self.csv(f"DATE,VALUE\n2022-12-29,99\n2022-12-30,{value}\n"))

    def test_missing_file_never_creates_synthetic_data(self):
        with self.assertRaises(FileNotFoundError):
            read_sp500(self.path)
        self.assertFalse(self.path.exists())

    def test_metadata_hash_and_dates_describe_actual_bytes(self):
        self.csv("DATE,VALUE\n2022-12-29,99\n2022-12-30,100\n")
        metadata = write_data_metadata(self.path, downloaded_at="2026-12-08T12:00:00+03:00")
        self.assertEqual(metadata["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(metadata["first_observed_date"], "2022-12-29")
        self.assertEqual(metadata["usable_return_rows"], 1)
        self.assertEqual(json.loads(self.path.with_suffix(".metadata.json").read_text()), metadata)

    def test_empty_requested_period_is_an_error(self):
        frame = read_sp500(self.csv("DATE,VALUE\n2022-12-29,99\n2022-12-30,100\n"))
        with self.assertRaisesRegex(ValueError, "validation"):
            split_sp500(frame)


class ReturnMetricTests(unittest.TestCase):
    def test_simple_known_moments(self):
        # 0..6: sample variance = 14/3; corrected Fisher kurtosis = -1.2.
        values = np.arange(7, dtype=float)
        metrics = return_metrics(values, annualization=1)
        self.assertAlmostEqual(metrics["realized_volatility"], np.sqrt(14 / 3))
        self.assertAlmostEqual(metrics["excess_kurtosis"], -1.2)
        self.assertAlmostEqual(metrics["return_acf_1"], 4 / 7)
        # ACF numerators for lags 1..5 are 16, 5, -4, -10, -12; denominator 28.
        self.assertAlmostEqual(metrics["abs_acf_1_5"], -1 / 28)

    def test_lag_acf_uses_full_sample_centering(self):
        self.assertAlmostEqual(autocorrelation(np.arange(7), lag=2), 5 / 28)

    def test_constant_returns_leave_undefined_moments_undefined(self):
        metrics = return_metrics(np.zeros(10))
        self.assertEqual(metrics["realized_volatility"], 0)
        for key in ("excess_kurtosis", "abs_acf_1_5", "return_acf_1"):
            self.assertTrue(np.isnan(metrics[key]))

    def test_small_or_nonfinite_samples_raise(self):
        for values in (np.zeros(6), [1, 2, 3, 4, 5, 6, np.nan], [1, 2, 3, 4, 5, 6, np.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                return_metrics(values)

    def test_block_bootstrap_is_reproducible_and_reports_counts(self):
        values = np.sin(np.arange(80) * 0.8) * (0.01 + np.arange(80) / 10000)
        a = block_bootstrap_moments(values, repetitions=12, block_length=10, seed=13)
        b = block_bootstrap_moments(values, repetitions=12, block_length=10, seed=13)
        self.assertEqual(a, b)
        self.assertTrue(all(count == 12 for count in a["valid_counts"].values()))


if __name__ == "__main__":
    unittest.main()
