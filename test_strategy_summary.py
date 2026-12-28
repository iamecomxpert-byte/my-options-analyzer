"""Checks for the dashboard strategy summary. Run with: python -m unittest test_strategy_summary"""
import unittest
from datetime import date

import strategy_summary as s

TODAY = date(2026, 12, 28)
CALM = dict(strict_verdict="✅ BUY", strict_passed=5, weighted_verdict="✅ BUY", weighted_confidence=84.0)
MIXED = dict(CALM, weighted_verdict="❌ DROP", weighted_confidence=30)
BUY = dict(
    signal_bucket="BUY", setup_type="TREND", entry_status="BUY NOW", gate_reason="Good score in an uptrend",
    entry_zone_low=150.1, entry_zone_high=153.91, stop_loss=140.21, target_price=157.43, alloc_usd=500,
)


def saturday(bucket, day=26, setup_type=""):
    return dict(status="ok", bucket=bucket, run_date=date(2026, 12, day), setup_type=setup_type)


def build(rec, market=CALM, price=152.4, **kwargs):
    return s.build_summary(rec, price, market, today=TODAY, **kwargs)


class SummaryRules(unittest.TestCase):
    def test_buy_shows_the_plan_in_dollars(self):
        x = build(BUY, saturday=saturday("BUY", setup_type="TREND"))
        self.assertEqual(x["action"], "BUY NOW · Trend BUY")
        self.assertEqual((x["plan"]["shares"], round(x["plan"]["loss"]), round(x["plan"]["gain"])), (3, 37, 15))
        self.assertEqual((x["notes"], x["rows"][2][2]), ([], "Same as today"))

    def test_market_verdicts_never_create_a_buy(self):
        for bucket in ("WATCH", "ALMOST", "SELL"):
            x = build(dict(signal_bucket=bucket))
            self.assertNotIn("BUY NOW", x["action"])
            self.assertIsNone(x["plan"])

    def test_market_verdicts_never_cancel_a_buy(self):
        x = build(BUY, MIXED)
        self.assertTrue(x["action"].startswith("BUY NOW"))
        self.assertEqual(len(x["notes"]), 1)

    def test_saturday_buy_that_no_longer_holds(self):
        x = build(dict(signal_bucket="ALMOST"), saturday=saturday("BUY"))
        self.assertIn("already bought", x["notes"][0])
        self.assertIn("Changed", x["rows"][2][2])

    def test_buy_that_is_new_since_saturday(self):
        self.assertIn("New since", build(BUY, saturday=saturday("WATCH"))["rows"][2][2])

    def test_old_saturday_signal_is_not_compared(self):
        x = build(dict(signal_bucket="WATCH"), saturday=saturday("BUY", 10))
        self.assertEqual((x["notes"], x["rows"][2][2]), ([], "Too old to compare"))

    def test_missing_data_is_never_a_buy(self):
        for x in (build(BUY, missing=["price history"]), build(BUY, price=None), build(dict(BUY, stop_loss=None))):
            self.assertTrue(x["action"].startswith("NOT ENOUGH DATA"))
            self.assertIsNone(x["plan"])

    def test_missing_option_prices_add_a_caution(self):
        self.assertIn("Option prices", build(BUY, options_loaded=False)["notes"][0])

    def test_wait_for_price(self):
        x = build(dict(BUY, entry_status="WAIT FOR PRICE"), price=160)
        self.assertTrue(x["action"].startswith("BUY AT PRICE"))
        self.assertIn("$160.00", x["next_step"])
        self.assertLessEqual(x["plan"]["spend"], 500)

    def test_share_costs_more_than_the_allocation(self):
        x = build(dict(BUY, alloc_usd=125))
        self.assertEqual((x["plan"]["shares"], x["plan"]["spend"]), (0, 125))


class SaturdayRows(unittest.TestCase):
    HEAD = ["Run_Date", "Ticker", "Signal", "Source", "Setup_Type"]

    def test_newest_saturday_row_wins_and_daily_rows_are_ignored(self):
        found = s.parse_saturday_rows([
            self.HEAD,
            ["2026-12-19", "A", "WATCH | x", "", ""],
            ["26/12/2026", "a", "BUY | y", "Saturday", "DIP"],
            ["2026-12-28", "A", "ALMOST | z", "Daily", ""],
            ["not a date", "A", "SELL | q", "Saturday", ""],
        ], "A")
        self.assertEqual((found["bucket"], found["setup_type"], found["run_date"]), ("BUY", "DIP", date(2026, 12, 26)))

    def test_nothing_usable(self):
        self.assertEqual(s.parse_saturday_rows([self.HEAD, ["2026-12-26", "A", "NO_DATA"]], "A")["status"], "none")
        self.assertEqual(s.parse_saturday_rows([], "A")["status"], "none")
        self.assertEqual(s.parse_saturday_rows([["other"]], "A")["status"], "error")


if __name__ == "__main__":
    unittest.main()
