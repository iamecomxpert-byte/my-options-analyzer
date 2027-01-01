"""Checks for the volume profile. Run with: python -m unittest test_volume_profile"""
import unittest

import numpy as np
import pandas as pd

import volume_profile as v


def bars(rows, freq="D"):
    index = pd.date_range("2026-09-01 15:00", periods=len(rows), freq=freq, tz="America/New_York")
    return pd.DataFrame(rows, columns=["Low", "High", "Close", "Volume"], index=index)


class Profile(unittest.TestCase):
    def test_all_shares_are_counted_and_the_busiest_price_is_found(self):
        p = v.build_profile(bars([(100, 140, 120, 400), (110, 111, 110.5, 5000)]))
        self.assertAlmostEqual(p["steps"]["share"].sum(), 100)
        self.assertAlmostEqual(p["busiest"], 110.5)
        self.assertEqual((p["low"], p["high"]), (110, 111))

    def test_range_grows_towards_the_busier_side_until_70_percent(self):
        # 40 one-dollar steps: 30% at 120-121, then 25% above it, 20% above that, and 15% and 10% below
        p = v.build_profile(bars([(120, 121, 120, 30), (121, 122, 121, 25), (122, 123, 122, 20), (119, 120, 119, 15), (118, 119, 118, 10), (100, 100, 100, 1e-9), (140, 140, 140, 1e-9)]))
        self.assertAlmostEqual(p["low"], 120)
        self.assertAlmostEqual(p["high"], 123)
        self.assertEqual(int(p["steps"]["inside"].sum()), 3)

    def test_bars_with_no_range_keep_their_shares_even_at_the_top(self):
        p = v.build_profile(bars([(10, 20, 15, 100), (20, 20, 20, 300)]))
        self.assertGreater(p["steps"]["share"].iloc[-1], 74)
        self.assertAlmostEqual(p["steps"]["share"].sum(), 100)

    def test_only_the_last_days_are_used_with_one_close_a_day(self):
        rows = [(1, 2, 1.5, 9e9)] * 24 + [(50, 60, 55, 10)] * 24 * 63
        p = v.build_profile(bars(rows, "h"), days=40)
        self.assertEqual((p["days"], len(p["closes"])), (40, 40))
        self.assertGreaterEqual(p["steps"]["from"].iloc[0], 50)

    def test_missing_data_gives_nothing(self):
        for bad in (None, pd.DataFrame(), bars([(1, 2, 1, 0)]), bars([(5, 5, 5, 10)]), bars([(np.nan, 2, 1, 5)])):
            self.assertIsNone(v.build_profile(bad))

    def test_words(self):
        p = v.build_profile(bars([(100, 140, 120, 400), (110, 111, 110.5, 5000)]))
        self.assertIn("XYZ is at $105.00, below the $110.00 to $111.00 range", v.describe("XYZ", 105, p))
        self.assertIn("above the", v.describe("XYZ", 130, p))
        self.assertIn("inside the", v.describe("XYZ", 110.4, p))

    def test_it_draws(self):
        for chart in v.draw(v.build_profile(bars([(100, 140, 120, 400), (110, 111, 110.5, 5000)]))):
            self.assertIn("layer", chart.to_dict())


if __name__ == "__main__":
    unittest.main()
