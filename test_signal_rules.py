"""Checks for the recommendation rules. Run with: python -m unittest test_signal_rules"""
import unittest
from datetime import date, datetime
from unittest import mock

import numpy as np
import pandas as pd

import analysis_engine as ae
import daily_tracker
import saturday_signals

CFG = ae.AnalyzerConfig()


def decide(**changes):
    data = dict(
        price=100.0, rsi=52.0, ema_status="Bullish Cross", ema20=99.0, atr_pct=2.0,
        bollinger_pos=60.0, iv_hv_spread=-6.0, beta=1.0, pcr=0.9, vix=16.0,
        market_verdict="WAIT", market_confidence=60, economic_events=[], upcoming_earnings=None,
        above_sma_200=True, sma_200=90.0, gate_status="PASS", sentiment_score=None,
    )
    data.update(changes)
    return ae.get_trading_recommendation(data, CFG)


OVERSOLD = dict(rsi=28.0, bollinger_pos=10.0, ema_status="Bearish Separation", ema20=108.0)


class DecisionRules(unittest.TestCase):
    def check(self, rec, bucket, setup, alloc):
        self.assertEqual((rec["signal_bucket"], rec["setup_type"], rec["alloc_usd"]), (bucket, setup, alloc))

    def test_trend_buy(self):
        rec = decide()
        self.check(rec, "BUY", "TREND", 0.0)
        self.assertTrue(rec["is_practice"])

    def test_sizes_when_practice_is_switched_off(self):
        with mock.patch.object(ae, "PRACTICE_SETUPS", ()):
            self.check(decide(), "BUY", "TREND", 500.0)
            self.check(decide(beta=1.8), "BUY", "TREND", 250.0)
            self.check(decide(**OVERSOLD), "BUY", "DIP", 250.0)
            below = decide(**OVERSOLD, above_sma_200=False, gate_status="BELOW_200SMA")
            self.check(below, "BUY", "DIP", 125.0)
            self.assertFalse(below["is_practice"])

    def test_trend_stop_and_target(self):
        rec = decide()  # price 100, one ATR is $2
        self.assertEqual((rec["stop_loss"], rec["target_price"], rec["max_hold_days"]), (96.0, 112.0, 60))
        waiting = decide(ema20=95.0)  # zone 95 to 97, so measured from 97
        self.assertEqual((waiting["stop_loss"], waiting["target_price"]), (93.0, 109.0))

    def test_price_equal_to_the_zone_edge_in_cents_is_buy_now(self):
        self.assertEqual(decide(price=102.004, ema20=99.963)["entry_status"], "BUY NOW")

    def test_dip_stop_and_target_are_unchanged(self):
        rec = decide(**OVERSOLD)
        self.assertEqual((rec["stop_loss"], rec["target_price"], rec["max_hold_days"]), (92.0, 106.2, None))

    def test_trend_entry_zone(self):
        rec = decide()
        self.assertEqual((rec["entry_zone_low"], rec["entry_zone_high"]), (99.0, 101.0))
        self.assertEqual(rec["entry_status"], "BUY NOW")
        self.assertEqual(decide(ema20=95.0)["entry_status"], "WAIT FOR PRICE")

    def test_dip_buy_ignores_bearish_average(self):
        rec = decide(**OVERSOLD)
        self.check(rec, "BUY", "DIP", 0.0)
        self.assertEqual((rec["is_practice"], rec["recommendation"]), (True, "🔵 DIP BUY (PRACTICE)"))
        self.assertEqual(rec["entry_status"], "BUY NOW")
        self.assertEqual((rec["entry_zone_low"], rec["entry_zone_high"]), (97.0, 102.0))

    def test_dip_limits(self):
        base = dict(ema_status="Bearish Separation", iv_hv_spread=-12.0, pcr=0.5)
        self.assertEqual(decide(**base, rsi=34.9, bollinger_pos=34.9)["setup_type"], "DIP")
        self.assertEqual(decide(**base, rsi=37.9, bollinger_pos=24.9)["setup_type"], "DIP")
        self.assertEqual(decide(**base, rsi=37.9, bollinger_pos=30)["signal_bucket"], "ALMOST")

    def test_good_score_missing_a_condition_is_almost_ready(self):
        for change in (
            dict(above_sma_200=False, gate_status="BELOW_200SMA"),
            dict(above_sma_200=None, sma_200=None, gate_status="INSUFFICIENT_DATA"),
            dict(gate_status="WAIT_FOR_CONFIRMATION"),
            dict(ema_status="Bearish Separation", iv_hv_spread=-12.0, pcr=0.5),
        ):
            self.check(decide(**change), "ALMOST", "", 0.0)

    def test_leaning_buy_is_not_a_buy(self):
        rec = decide(rsi=62.0, iv_hv_spread=0.0)  # net score 1.0, needs 1.5
        self.assertEqual(rec["net_score"], 1.0)
        self.check(rec, "ALMOST", "", 0.0)

    def test_avoid_and_watch_get_no_money(self):
        self.check(decide(rsi=75, bollinger_pos=90, ema_status="Bearish Separation"), "SELL", "", 0.0)
        self.check(decide(ema_status="Neutral", iv_hv_spread=0), "WATCH", "", 0.0)

    def test_news_veto(self):
        self.check(decide(sentiment_score=-0.5), "WATCH", "", 0.0)
        self.check(decide(sentiment_score=-0.49), "BUY", "TREND", 0.0)

    def test_past_earnings_do_not_lower_the_score(self):
        self.assertEqual(decide(upcoming_earnings={"days_until": -5})["net_score"], decide()["net_score"])
        self.assertLess(decide(upcoming_earnings={"days_until": 5})["net_score"], decide()["net_score"])


class InputRules(unittest.TestCase):
    def test_part_day_volume_is_ignored(self):
        days = pd.bdate_range(end="2026-12-22", periods=30, tz=ae.NEW_YORK)
        hist = pd.DataFrame({"Volume": [100.0] * 28 + [200.0, 10.0]}, index=days)
        at = lambda hour: datetime(2026, 12, 22, hour, tzinfo=ae.NEW_YORK)
        self.assertEqual(ae.completed_volume_ratio(hist, at(10)), round(200 / 105, 2))
        self.assertEqual(ae.completed_volume_ratio(hist, at(17)), round(10 / 100.5, 2))
        self.assertEqual(
            ae.completed_volume_ratio(hist, datetime(2026, 12, 23, 9, tzinfo=ae.NEW_YORK)), round(10 / 100.5, 2)
        )

    def test_expiry_nearest_90_days(self):
        expiries = ["2027-01-02", "2027-03-19", "2027-06-18"]
        self.assertEqual(ae.pick_decision_expiry(expiries, date(2026, 12, 28)), "2027-03-19")


class DailyList(unittest.TestCase):
    def item(self, ticker, score, alloc=500.0, bucket="BUY"):
        return {"ticker": ticker, "rec": {"signal_bucket": bucket, "net_score": score, "alloc_usd": alloc}}

    def test_top_two_by_score_within_budget(self):
        items = [self.item("A", 2), self.item("B", 5), self.item("C", 4), self.item("D", 9, 0.0, "ALMOST")]
        chosen, others, _ = ae.select_daily_list(items, CFG)
        self.assertEqual([(i["ticker"], i["alloc_usd"]) for i in chosen], [("B", 500.0), ("C", 500.0)])
        self.assertEqual([(i["ticker"], i["alloc_usd"]) for i in others], [("A", 0.0)])

    def test_practice_trades_do_not_use_the_budget(self):
        practice = self.item("P", 9, 0.0)
        practice["rec"]["is_practice"] = True
        chosen, others, tracked = ae.select_daily_list([practice, self.item("A", 2)], CFG)
        self.assertEqual([[i["ticker"] for i in group] for group in (chosen, others, tracked)], [["A"], [], ["P"]])

    def test_total_never_exceeds_budget(self):
        cfg = ae.AnalyzerConfig(weekly_budget=600.0, max_positions_per_week=3)
        chosen, _, _ = ae.select_daily_list([self.item(t, 3, 250.0) for t in "ABC"], cfg)
        self.assertEqual([i["alloc_usd"] for i in chosen], [250.0, 250.0, 100.0])


class FakeSheet:
    def __init__(self, rows):
        self.rows, self.updates = rows, []

    def get_all_values(self):
        return self.rows

    def update_cell(self, *args):
        self.updates.append(args)



PRICES = pd.DataFrame({"Close": [50.0, 50.0]})


def fake_evaluate(ticker, *_):
    if ticker == "BAD":
        raise RuntimeError("download failed")
    choices = {
        "T1": {}, "T2": {"rsi": 44.0}, "T3": {"iv_hv_spread": -12.0},
        "ALM": {"rsi": 62.0, "iv_hv_spread": 0.0}, "DIP": OVERSOLD,
        "AVO": dict(rsi=75, bollinger_pos=90, ema_status="Bearish Separation"),
    }
    return {"payload": {"price": 100.0, "gate_status": "PASS"}, "rec": decide(**choices[ticker])}


@mock.patch.object(ae, "PRACTICE_SETUPS", ("TREND",))  # one real-money BUY, three practice
class Emails(unittest.TestCase):
    names = ["T1", "T2", "T3", "ALM", "DIP", "AVO", "BAD"]

    def test_daily_tracker(self):
        header = ["Ticker", "Active (Yes/No)", "Status", "Last_Signal", "Last_Alert_Date", "Active_Stop", "Active_Target"]
        sheet = FakeSheet(
            [header, ["OWN", "YES", "ENTERED", "", "", "60", "90"]]
            + [[n, "YES", "ALERTED_BUY" if n == "T1" else "WATCH", "", "", "", ""] for n in self.names]
        )
        sheet.spreadsheet = None
        sent, recorded = [], []
        with mock.patch.object(daily_tracker, "get_watchlist_sheet", lambda: sheet), \
             mock.patch.object(daily_tracker, "evaluate_ticker", fake_evaluate), \
             mock.patch.object(daily_tracker, "fetch_market_context", lambda: (None, 16.0)), \
             mock.patch.object(daily_tracker.yf, "Ticker", lambda t: mock.Mock(history=lambda period: PRICES)), \
             mock.patch.object(daily_tracker.trade_log, "record_signals", lambda _, rows, source: recorded.extend(rows)), \
             mock.patch.object(
                 daily_tracker.trade_log, "overdue_trend_trades", lambda *_: [("SLOW", date(2026, 9, 1), 84)]), \
             mock.patch.object(daily_tracker, "send_summary_email", lambda *a: sent.append(a)):
            daily_tracker.main()
        subject, _, text = sent[0]
        self.assertEqual(
            [(r["Ticker"], r["Alloc_USD"], r["Setup_Type"]) for r in recorded],
            [("DIP", 250.0, "DIP"), ("T3", 0.0, "TREND"), ("T2", 0.0, "TREND"), ("T1", 0.0, "TREND")],
        )
        self.assertIn("1 BUY / 2 EXIT", subject)
        self.assertIn("OWN: STOP HIT", text)  # still sent although BAD failed
        buys = text.split("TODAY'S BUY LIST:")[1].split("ALSO QUALIFIED:")
        self.assertEqual([line.split(":")[0] for line in buys[0].strip().splitlines()], ["DIP"])
        self.assertEqual(buys[1].count("$0 practice"), 3)
        self.assertIn("SLOW: TIME LIMIT", text)
        self.assertIn("ALM — 🟡 ALMOST READY", text.split("ALMOST READY:")[1])
        self.assertIn("BAD [WATCH] — No signal data", text)
        self.assertIn((3, 3, "WATCH"), sheet.updates)  # T1 fell off the shortlist

    def test_saturday_signals(self):
        with mock.patch.object(saturday_signals, "evaluate_ticker", fake_evaluate):
            rows = saturday_signals.build_rows(self.names, CFG, None, 16.0, "2026-12-28")
        self.assertEqual([r["Ticker"] for r in rows[:2]], ["DIP", "T3"])
        self.assertEqual(sum(r["Alloc_USD"] for r in rows), 250.0)
        self.assertEqual([r["bucket"] for r in rows].count("BUY"), 4)
        self.assertEqual([r["Setup_Type"] for r in rows[:2]], ["DIP", "TREND"])
        self.assertEqual({r["Ticker"]: r["Signal"] for r in rows}["BAD"], "NO_DATA")


class PracticeMode(unittest.TestCase):
    def test_no_buy_suggests_money(self):
        with mock.patch.object(saturday_signals, "evaluate_ticker", fake_evaluate):
            rows = saturday_signals.build_rows(Emails.names, CFG, None, 16.0, "2026-12-28")
        buys = [r for r in rows if r["bucket"] == "BUY"]
        self.assertEqual([r["Ticker"] for r in buys], ["T3", "DIP", "T2", "T1"])
        self.assertEqual({(r["Alloc_USD"], r["practice"]) for r in buys}, {(0.0, True)})
        self.assertFalse(any("None" in r["Reason"] for r in buys))


class TrendTimeLimit(unittest.TestCase):
    def test_only_open_trend_trades_past_the_limit(self):
        header = ["Ticker", "Setup_Type", "Traded", "Entry_Date", "Exit_Date", "Exit_Price"]
        rows = [
            header,
            ["OLD", "TREND", "Yes", "2026-10-05", "", ""],      # 60 weekdays before 28 December
            ["NEW", "TREND", "Yes", "2026-10-06", "", ""],
            ["DIP", "DIP", "Yes", "2026-06-01", "", ""],
            ["DONE", "TREND", "Yes", "2026-06-01", "2026-07-01", 10],
            ["SKIP", "TREND", "No", "2026-06-01", "", ""],
        ]
        ws = mock.Mock(get_all_values=lambda **_: rows)
        found = daily_tracker.trade_log.overdue_trend_trades(
            mock.Mock(worksheet=lambda _: ws), date(2026, 12, 28), 60
        )
        self.assertEqual(found, [("OLD", date(2026, 10, 5), 60)])


class FullPipeline(unittest.TestCase):
    def test_evaluate_ticker_from_prices(self):
        rng = np.random.default_rng(1)
        days = pd.bdate_range(end="2026-12-24", periods=251, tz=ae.NEW_YORK)
        close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 251)))
        hist = pd.DataFrame({"High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1e6}, index=days)
        spy = pd.Series(rng.normal(0, 0.01, 251), index=days)
        options = {"pcr": 0.7, "iv_hv_spread": 0.0, "atm_iv": 0.2, "skew_pct": 1.0}
        with mock.patch.object(ae.yf, "Ticker", lambda t: mock.Mock(history=lambda period: hist)), \
             mock.patch.object(ae, "fetch_options_metrics", lambda *a, **k: options), \
             mock.patch.object(ae, "fetch_upcoming_earnings_date", lambda t: None):
            plain = ae.evaluate_ticker("X", CFG, spy, 16.0, {"sentiment_score": 0.0})
            good_news = ae.evaluate_ticker("X", CFG, spy, 16.0, {"sentiment_score": 0.9})
        self.assertEqual(plain["rec"]["net_score"], good_news["rec"]["net_score"])
        self.assertIn(plain["rec"]["signal_bucket"], ("BUY", "ALMOST", "WATCH", "SELL"))


if __name__ == "__main__":
    unittest.main()
