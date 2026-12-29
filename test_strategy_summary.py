"""Checks for the dashboard strategy summary. Run with: python -m unittest test_strategy_summary"""
import unittest
from datetime import date

import strategy_summary as s

TODAY = date(2026, 12, 28)
CALM = dict(strict_verdict="✅ BUY", strict_passed=5, weighted_verdict="✅ BUY", weighted_confidence=84.0)
MIXED = dict(CALM, weighted_verdict="❌ DROP", weighted_confidence=30)
BUY = dict(
    signal_bucket="BUY", setup_type="DIP", earnings_days_until=40, entry_status="BUY NOW", gate_reason="Good score in an uptrend",
    entry_zone_low=150.1, entry_zone_high=153.91, stop_loss=140.21, target_price=157.43, alloc_usd=500,
)


def saturday(bucket, day=26, setup_type=""):
    return dict(status="ok", bucket=bucket, run_date=date(2026, 12, day), setup_type=setup_type)


def build(rec, market=CALM, price=152.4, **kwargs):
    return s.build_summary(rec, price, market, today=TODAY, **kwargs)


class SummaryRules(unittest.TestCase):
    def test_buy_shows_the_plan_in_dollars(self):
        x = build(BUY, saturday=saturday("BUY", setup_type="DIP"))
        self.assertEqual(x["action"], "BUY NOW · Dip BUY")
        self.assertEqual((x["plan"]["shares"], round(x["plan"]["loss"]), round(x["plan"]["gain"])), (3, 37, 15))
        self.assertEqual(x["rows"][2][2], "Same as today")
        self.assertTrue(x["money_buy_now"])
        self.assertIn("didn't beat", x["notes"][0])
        self.assertIn("risk 8.0% to aim for 3.3%", " ".join(x["notes"]))

    def test_zero_dollars_is_a_practice_trade(self):
        for status in ("BUY NOW", "WAIT FOR PRICE"):
            x = build(dict(BUY, setup_type="TREND", alloc_usd=0.0, entry_status=status))
            self.assertEqual(x["action"], "PRACTICE ONLY · Trend BUY")
            self.assertFalse(x["money_buy_now"])
            self.assertIn("don't put money in", x["next_step"])
            self.assertIn("Don't suggest investing money", x["ai_rule"])
            self.assertEqual((x["plan"]["spend"], x["plan"]["loss"]), (0, 0))

    def test_earnings_warnings(self):
        self.assertIn("in 3 days", " ".join(build(dict(BUY, earnings_days_until=3))["notes"]))
        self.assertIn("No earnings date", " ".join(build(dict(BUY, earnings_days_until=None))["notes"]))

    def test_market_verdicts_never_create_a_buy(self):
        for bucket in ("WATCH", "ALMOST", "SELL"):
            x = build(dict(signal_bucket=bucket))
            self.assertNotIn("BUY NOW", x["action"])
            self.assertIsNone(x["plan"])

    def test_market_verdicts_never_cancel_a_buy(self):
        x = build(BUY, MIXED)
        self.assertTrue(x["action"].startswith("BUY NOW"))
        self.assertIn("not fully supportive", " ".join(x["notes"]))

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
        for x in (build(BUY, missing=["price history"]), build(BUY, price=None), build(BUY, price=float("nan")),
                  build(dict(BUY, target_price=float("nan"))), build(dict(BUY, stop_loss=None))):
            self.assertTrue(x["action"].startswith("NOT ENOUGH DATA"))
            self.assertIsNone(x["plan"])

    def test_missing_option_prices_add_a_caution(self):
        self.assertIn("Option prices", " ".join(build(BUY, options_loaded=False)["notes"]))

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


class LookTest(unittest.TestCase):
    PLAN = dict(stop=90.0, low=98.0, high=101.0, target=110.0, price=100.0)

    def test_words_stay_and_emoji_go(self):
        self.assertEqual(s.plain("⚠️ Changed since Saturday"), "Changed since Saturday")
        self.assertEqual(s.plain("🟢 Dip BUY NOW, up to $250"), "Dip BUY NOW, up to $250")
        self.assertEqual(s.factor_line("❌ RSI: high"), "- :red[Against]: RSI: high")

    def test_price_line_shows_the_plan(self):
        line = s.price_line(self.PLAN)
        for text in ("Stop &#36;90.00", "Now &#36;100.00", "Target &#36;110.00", "left:50.0%"):
            self.assertIn(text, line)

    def test_price_outside_the_plan_stays_on_the_line(self):
        self.assertIn("left:100.0%", s.price_line({**self.PLAN, "price": 120.0}))

    def test_card_escapes_text(self):
        self.assertIn("&lt;b&gt;", s.card("#000", "<b>"))


if __name__ == "__main__":
    unittest.main()
