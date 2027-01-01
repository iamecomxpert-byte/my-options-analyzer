"""Checks for the recommendation rules. Run with: python -m unittest test_signal_rules"""
import unittest
from datetime import date, datetime
from unittest import mock

import numpy as np
import pandas as pd
from gspread.utils import a1_to_rowcol

import analysis_engine as ae
import daily_tracker
import saturday_signals
from market_note import market_line

CFG = ae.AnalyzerConfig()


def decide(**changes):
    data = dict(
        price=100.0, rsi=52.0, ema_status="Bullish Cross", ema20=99.0, atr_pct=2.0,
        bollinger_pos=60.0, iv_hv_spread=-6.0, beta=1.0, pcr=0.9, vix=16.0,
        market_verdict="WAIT", market_confidence=60, economic_events=[], upcoming_earnings={"days_until": 40},
        above_sma_200=True, market_up=True, sma_200=90.0, gate_status="PASS", sentiment_score=None,
    )
    data.update(changes)
    return ae.get_trading_recommendation(data, CFG)


OVERSOLD = dict(rsi=28.0, bollinger_pos=10.0, ema_status="Bearish Separation", ema20=108.0)


class DecisionRules(unittest.TestCase):
    def check(self, rec, bucket, setup, alloc):
        self.assertEqual((rec["signal_bucket"], rec["setup_type"], rec["alloc_usd"]), (bucket, setup, alloc))

    def test_trend_buy(self):
        rec = decide()
        self.check(rec, "BUY", "TREND", 250.0)
        self.assertEqual((rec["entry_status"], rec["missing"], rec["is_practice"]), ("BUY NOW", [], False))
        self.assertEqual((rec["entry_zone_low"], rec["entry_zone_high"]), (99.0, 101.0))

    def test_dip_buy_ignores_the_moving_averages_crossing(self):
        rec = decide(**OVERSOLD)
        self.check(rec, "BUY", "DIP", 250.0)
        self.assertEqual((rec["entry_zone_low"], rec["entry_zone_high"]), (97.0, 102.0))

    def test_dip_limits(self):
        for rsi, bollinger, setup in ((34.9, 34.9, "DIP"), (37.9, 24.9, "DIP"), (37.9, 30, ""), (35, 35, "")):
            rec = decide(ema_status="Bearish Separation", rsi=rsi, bollinger_pos=bollinger)
            self.assertEqual(rec["setup_type"], setup)

    def test_same_exits_for_both(self):
        for rec in (decide(), decide(**OVERSOLD)):  # price 100, one ATR is $2
            self.assertEqual((rec["stop_loss"], rec["target_price"], rec["max_hold_days"]), (90.0, 110.0, 90))

    def test_each_missing_condition_blocks_a_buy(self):
        for change, words in (
            (dict(market_up=False), "S&P 500 is below"),
            (dict(market_up=None), "could not be checked"),
            (dict(above_sma_200=False), "below its 200-day average ($90.0)"),
            (dict(above_sma_200=None, sma_200=None), "less than 200 days"),
            (dict(ema20=95.0), "outside its buy zone ($95.00 to $97.00)"),
            (dict(ema20=103.0), "outside its buy zone"),
            (dict(ema_status="Bearish Separation"), "not in an uptrend"),
            (dict(upcoming_earnings={"days_until": 7}), "earnings are 7 days away"),
            (dict(upcoming_earnings={"days_until": 0}), "earnings are today"),
        ):
            rec = decide(**change)
            self.check(rec, "ALMOST", "", 0.0)
            self.assertEqual((len(rec["missing"]), rec["entry_status"]), (1, ""))
            self.assertIn(words, rec["missing"][0])
        for days in (8, -1):
            self.check(decide(upcoming_earnings={"days_until": days}), "BUY", "TREND", 250.0)

    def test_a_buy_shows_the_earnings_date_or_a_warning(self):
        rec = decide(upcoming_earnings=None)
        self.check(rec, "BUY", "TREND", 250.0)
        self.assertIn("check it before buying", rec["gate_reason"])
        rec = decide(upcoming_earnings={"date": "2027-01-28", "days_until": 31})
        self.assertIn("Next earnings: 2027-01-28", rec["gate_reason"])

    def test_dips_need_the_long_term_uptrend_too(self):
        self.check(decide(**OVERSOLD, above_sma_200=False), "ALMOST", "", 0.0)
        self.check(decide(**OVERSOLD, market_up=False), "ALMOST", "", 0.0)

    def test_two_missing_conditions(self):
        self.check(decide(market_up=False, above_sma_200=False), "WATCH", "", 0.0)
        weak = dict(rsi=75, bollinger_pos=90, ema_status="Bearish Separation", above_sma_200=False)
        self.check(decide(**weak), "SELL", "", 0.0)

    def test_the_score_does_not_decide(self):
        rec = decide(iv_hv_spread=20.0, pcr=1.5, rsi=62.0)
        self.assertLess(rec["net_score"], 0)
        self.check(rec, "BUY", "TREND", 250.0)

    def test_price_equal_to_the_zone_edge_in_cents_is_buy_now(self):
        self.assertEqual(decide(price=102.004, ema20=99.963)["entry_status"], "BUY NOW")

    def test_news_veto(self):
        rec = decide(sentiment_score=-0.5)
        self.check(rec, "WATCH", "", 0.0)
        self.assertEqual((rec["missing"], rec["entry_status"]), (["very negative news"], ""))
        self.check(decide(sentiment_score=-0.49), "BUY", "TREND", 250.0)

    def test_practice_switch(self):
        with mock.patch.object(ae, "PRACTICE_SETUPS", ("TREND",)):
            self.check(decide(), "BUY", "TREND", 0.0)
            self.check(decide(**OVERSOLD), "BUY", "DIP", 250.0)


class InputRules(unittest.TestCase):
    def test_market_line(self):
        rising, falling = pd.Series([0.001] * 250), pd.Series([-0.001] * 250)
        self.assertRegex(market_line(rising), r"^S&P 500: \d+\.\d% above .*BUYs are allowed")
        self.assertRegex(market_line(falling), r"^S&P 500: \d+\.\d% below .*no stock can be a BUY")
        self.assertIn("less than 0.1% below", market_line(pd.Series([0.0] * 250)))
        self.assertIn("could not be checked", market_line(None))

    def test_market_is_up(self):
        self.assertIs(ae.market_is_up(pd.Series([0.001] * 250)), True)
        self.assertIs(ae.market_is_up(pd.Series([-0.001] * 250)), False)
        self.assertIsNone(ae.market_is_up(pd.Series([0.001] * 199)))
        self.assertIsNone(ae.market_is_up(pd.Series(dtype=float)))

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


class Retries(unittest.TestCase):
    def test_yahoo_is_asked_twice(self):
        good = {"days_until": 40}
        for name, call, answers in (
            ("_read_earnings_date", lambda: ae.fetch_upcoming_earnings_date("X"), [None, good]),
            ("_read_options_metrics", lambda: ae.fetch_options_metrics("X", 1.0),
             [{"options_loaded": False}, {"options_loaded": True}]),
        ):
            with mock.patch.object(ae, name, side_effect=answers), mock.patch.object(ae.time, "sleep"):
                self.assertEqual(call(), answers[1])

    def test_failed_options_are_flagged(self):
        broken = mock.Mock(option_chain=mock.Mock(side_effect=RuntimeError), options=["2027-03-19"])
        with mock.patch.object(ae.yf, "Ticker", lambda _: broken), mock.patch.object(ae.time, "sleep"):
            self.assertFalse(ae.fetch_options_metrics("X", 100.0)["options_loaded"])
        self.assertIn("Option data was missing", daily_tracker.describe_buy("X", decide(options_loaded=False), 100.0, 250.0))
        self.assertNotIn("Option data", daily_tracker.describe_buy("X", decide(), 100.0, 250.0))


class DailyList(unittest.TestCase):
    def item(self, ticker, score, alloc=250.0, bucket="BUY", setup="TREND"):
        return {"ticker": ticker, "rec": {
            "signal_bucket": bucket, "net_score": score, "alloc_usd": alloc, "setup_type": setup}}

    def test_two_a_week_dips_first(self):
        items = [
            self.item("A", 2), self.item("B", 5), self.item("C", 1, setup="DIP"), self.item("D", 9, 0.0, "ALMOST"),
        ]
        chosen, others, _ = ae.select_daily_list(items, CFG)
        self.assertEqual([(i["ticker"], i["alloc_usd"]) for i in chosen], [("C", 250.0), ("B", 250.0)])
        self.assertEqual([(i["ticker"], i["alloc_usd"]) for i in others], [("A", 0.0)])

    def test_trades_already_taken_this_week_count(self):
        def chosen(spent, trades):
            items = [self.item("A", 2), self.item("B", 1)]
            return [(i["ticker"], i["alloc_usd"]) for i in ae.select_daily_list(items, CFG, spent, trades)[0]]

        self.assertEqual(chosen(240.0, 1), [("A", 250.0)])
        self.assertEqual(chosen(400.0, 1), [("A", 100.0)])
        self.assertEqual(chosen(300.0, 2), [])
        self.assertEqual(chosen(600.0, 1), [])

    def test_practice_trades_do_not_use_the_budget(self):
        practice = self.item("P", 9, 0.0)
        practice["rec"]["is_practice"] = True
        chosen, others, tracked = ae.select_daily_list([practice, self.item("A", 2)], CFG)
        self.assertEqual([[i["ticker"] for i in group] for group in (chosen, others, tracked)], [["A"], [], ["P"]])

    def test_total_never_exceeds_budget(self):
        cfg = ae.AnalyzerConfig(weekly_budget=600.0, max_positions_per_week=3)
        chosen, _, _ = ae.select_daily_list([self.item(t, 3) for t in "ABC"], cfg)
        self.assertEqual([i["alloc_usd"] for i in chosen], [250.0, 250.0, 100.0])


class FakeSheet:
    spreadsheet = None

    def __init__(self, rows):
        self.rows, self.updates = rows, []

    def get_all_values(self):
        return self.rows

    def batch_update(self, changes, value_input_option=None):
        for change in changes:
            self.updates.append((*a1_to_rowcol(change["range"]), change["values"][0][0]))


PRICES = pd.DataFrame({"Close": [50.0, 50.0]})


def fake_evaluate(ticker, *_):
    if ticker == "BAD":
        raise RuntimeError("download failed")
    choices = {
        "T1": {}, "T2": {"rsi": 44.0}, "DIP": OVERSOLD, "ALM": {"above_sma_200": False},
        "AVO": dict(rsi=75, bollinger_pos=90, ema_status="Bearish Separation", above_sma_200=False),
    }
    return {"payload": {"price": 100.0, "gate_status": "PASS"}, "rec": decide(**choices[ticker])}


NAMES = ["T1", "T2", "ALM", "DIP", "AVO", "BAD"]


class DailyEmail(unittest.TestCase):
    search = staticmethod(lambda *_, **__: mock.Mock(news=[]))

    def run_tracker(self, week_usage, options=(), logged=lambda *_: [], prices=None):
        header = ["Ticker", "Active (Yes/No)", "Status", "Last_Signal", "Last_Alert_Date", "Active_Stop", "Active_Target"]
        sheet = FakeSheet(
            [header, ["OWN", "YES", "ENTERED", "", "", "60", "90"]]
            + [[n, "YES", "ALERTED_BUY" if n == "T1" else "WATCH", "", "", "", ""] for n in NAMES]
        )
        sent, recorded = [], []
        log = daily_tracker.trade_log
        with mock.patch.object(daily_tracker, "get_watchlist_sheet", lambda: sheet), \
             mock.patch.object(daily_tracker, "evaluate_ticker", fake_evaluate), \
             mock.patch.object(daily_tracker, "fetch_market_context", lambda: (None, 16.0)), \
             mock.patch.object(daily_tracker.yf, "Ticker", lambda t: mock.Mock(history=lambda period: PRICES if prices is None else prices)), \
             mock.patch.object(log, "record_signals", lambda _, rows, source: recorded.extend(rows)), \
             mock.patch.object(log, "overdue_trades", lambda *_: [("SLOW", date(2026, 9, 1), 84)]), \
             mock.patch.object(log, "week_usage", week_usage), \
             mock.patch.object(log, "options_to_sell", lambda *_: options), \
             mock.patch.object(log, "open_trades", logged), \
             mock.patch.object(daily_tracker.buy_news.yf, "Search", self.search), \
             mock.patch.object(daily_tracker, "send_summary_email", lambda *a: sent.append(a)):
            daily_tracker.main()
        subject, self.html, text = sent[0]
        buys = text.split("TODAY'S BUY LIST:")[1].split("ALSO QUALIFIED:")[0]
        return subject, text, buys, recorded, sheet

    def test_full_email(self):
        subject, text, buys, recorded, sheet = self.run_tracker(lambda *_: (0.0, 0, set()))
        self.assertEqual(
            [(r["Ticker"], r["Alloc_USD"], r["Setup_Type"]) for r in recorded],
            [("DIP", 250.0, "DIP"), ("T2", 250.0, "TREND"), ("T1", 0.0, "TREND")],
        )
        self.assertIn("2 BUY / 2 EXIT", subject)
        self.assertIn("S&P 500:", text.split("EXIT ALERTS:")[0])
        self.assertIn("This week so far: 0 of 2 trades, $0 of $500.", buys)
        self.assertIn("DIP: 🟢 DIP BUY | BUY NOW | $250", buys)
        self.assertIn("Close after 90 trading days", buys)
        self.assertIn("T1: 🟢 TREND BUY | BUY NOW | $0 (outside", text)
        self.assertIn("OWN: STOP HIT", text)  # still sent although BAD failed
        self.assertIn("SLOW: TIME LIMIT", text)
        self.assertIn("ALM — 🟡 ALMOST READY", text.split("ALMOST READY:")[1])
        self.assertIn("BAD [WATCH] — No signal data", text)
        self.assertIn((3, 3, "WATCH"), sheet.updates)  # T1 fell off the shortlist

    def test_news_is_shown_but_changes_nothing(self):
        story = {"title": "Probe <b>hits</b> DIP", "publisher": "Wire", "link": "https://x.test/a",
                 "providerPublishTime": datetime.now().timestamp(), "relatedTickers": ["DIP"]}
        plain = self.run_tracker(lambda *_: (0.0, 0, set()))

        def search(ticker, **_):
            if ticker == "T2":
                raise RuntimeError("blocked")
            return mock.Mock(news=[story])

        self.search = search
        with mock.patch.object(daily_tracker.buy_news.time, "sleep"):
            shown = self.run_tracker(lambda *_: (0.0, 0, set()))
        self.assertEqual((plain[0], plain[3], plain[4].updates), (shown[0], shown[3], shown[4].updates))
        self.assertIn("Probe <b>hits</b> DIP (Wire)", shown[2])
        self.assertIn('<a href="https://x.test/a">Probe &lt;b&gt;hits&lt;/b&gt; DIP</a>', self.html)
        self.assertIn("News could not be loaded", shown[2].split("T2:")[1])
        self.assertIn("No headlines found", shown[1].split("T1:")[1])

    def test_option_reminders(self):
        subject, text, _, _, _ = self.run_tracker(lambda *_: (0.0, 0, set()), [
            ("GONE", date(2027, 1, 1), -3), ("SOON", date(2027, 1, 15), 11)
        ])
        self.assertIn("4 EXIT", subject)
        self.assertIn("GONE: OPTION EXPIRED on 2027-01-01", text)
        self.assertIn("SOON: SELL OPTION, it expires on 2027-01-15 (11 days left)", text)

    def test_logged_trades(self):
        def trade(ticker, **changes):
            return {"ticker": ticker, "option": False, "entered": date(2026, 12, 21), "stop": 40.0,
                    "target": 70.0, "own_levels": False, "missing": [], **changes}

        days = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
        prices = pd.DataFrame({
            "Close": [50.0] * 4, "Low": [20.0, 30.0, 44.0, 49.0], "High": [99.0, 90.0, 56.0, 51.0],
        }, index=days)
        logged = [
            trade("QUIET"), trade("LOW", stop=45.0), trade("HIGH", target=55.0),
            trade("TODAY", stop=45.0, entered=date(2026, 12, 24)),  # the low came before the purchase
            trade("GAP", stop=None, missing=["My_Stop"]),
            trade("OPT", option=True, stop=60.0, missing=["Option_Expiry"]),
            trade("OWN", stop=60.0),  # already watched from the Watchlist tab
        ]
        subject, text, _, _, _ = self.run_tracker(lambda *_: (0.0, 0, set()), logged=lambda *_: logged, prices=prices)
        exits, rest = text.split("FIX THESE")
        fixes = rest.split("TODAY'S BUY LIST:")[0]
        self.assertIn("LOW: STOP HIT, your stop is $45.00, the low was $44.00", exits)
        self.assertIn("HIGH: TARGET HIT, your target is $55.00, the high was $56.00", exits)
        self.assertEqual(exits.count("OWN:"), 1)
        for name in ("QUIET:", "TODAY:", "GAP:", "OPT:"):
            self.assertNotIn(name, exits)
        self.assertIn("QUIET [YOUR TRADE] — $50.00 (watching stop $40.00, target $70.00)", text)
        self.assertIn("GAP: fill in My_Stop", fixes)
        self.assertIn("OPT: fill in Option_Expiry", fixes)
        self.assertIn("[2 TO FIX] [ACTION]", subject)

    def test_no_price_is_flagged(self):
        logged = [{"ticker": "ABC", "option": False, "entered": date(2026, 12, 21), "stop": 40.0,
                   "target": 70.0, "own_levels": False, "missing": []}]
        subject, text, _, _, _ = self.run_tracker(
            lambda *_: (0.0, 0, set()), logged=lambda *_: logged, prices=pd.DataFrame())
        self.assertIn("ABC: no price today, so check its stop and target yourself", text)
        self.assertIn("OWN: no price today", text)
        self.assertIn("2 TO FIX", subject)

    def test_week_already_used(self):
        subject, _, buys, _, _ = self.run_tracker(lambda *_: (480.0, 2, set()))
        self.assertIn("0 BUY", subject)
        self.assertIn("2 of 2 trades, $480 of $500", buys)

    def test_open_trade_is_not_suggested_again(self):
        _, text, buys, _, _ = self.run_tracker(lambda *_: (250.0, 1, {"DIP"}))
        self.assertNotIn("DIP:", buys)
        self.assertIn("T2:", buys)
        self.assertNotIn("T1:", buys)
        self.assertIn("DIP — still a BUY, but you already have an open trade", text)

    def test_sheet_problem_does_not_stop_the_email(self):
        def broken(*_):
            raise RuntimeError("sheet down")

        _, text, buys, _, _ = self.run_tracker(broken, logged=broken)
        self.assertIn("Your logged trades could not be read today", text)
        self.assertIn("check your weekly limit yourself", buys)
        self.assertIn("DIP:", buys)


class SaturdayEmail(unittest.TestCase):
    def test_rows(self):
        with mock.patch.object(saturday_signals, "evaluate_ticker", fake_evaluate):
            rows = saturday_signals.build_rows(NAMES, CFG, None, 16.0, "2026-12-28")
        self.assertEqual([r["Ticker"] for r in rows[:4]], ["DIP", "T2", "T1", "ALM"])
        self.assertEqual([r["Alloc_USD"] for r in rows[:4]], [250.0, 250.0, 0.0, 0.0])
        self.assertIn("Target 110.0 | Close after 90 trading days", rows[0]["Reason"])
        self.assertEqual({r["Ticker"]: r["Signal"] for r in rows}["BAD"], "NO_DATA")


    def test_email_shows_news_but_the_sheet_does_not(self):
        sent, recorded = [], []
        book = mock.Mock()
        book.worksheet.return_value.get_all_values.return_value = [["Ticker", "Active (Yes/No)"]] + [[n, "YES"] for n in NAMES]
        story = {"title": "DIP falls", "publisher": "Wire", "link": "", "relatedTickers": ["DIP"],
                 "providerPublishTime": datetime.now().timestamp()}
        with mock.patch.dict("os.environ", {"SHEETS_SPREADSHEET_ID": "x", "DRY_RUN": ""}), \
             mock.patch.object(saturday_signals, "get_sheet_client", lambda: mock.Mock(open_by_key=lambda _: book)), \
             mock.patch.object(saturday_signals, "evaluate_ticker", fake_evaluate), \
             mock.patch.object(saturday_signals, "fetch_market_context", lambda: (None, 16.0)), \
             mock.patch.object(saturday_signals.trade_log, "record_signals", lambda _, rows, src: recorded.extend(rows) or (1, 0, 0)), \
             mock.patch.object(saturday_signals.buy_news.yf, "Search", lambda *_, **__: mock.Mock(news=[story])), \
             mock.patch.object(saturday_signals, "send_email", lambda *a: sent.append(a)):
            saturday_signals.main()
        _, html, text = sent[0]
        self.assertIn("DIP falls (Wire)", text)
        self.assertIn("DIP falls (Wire)", html)
        self.assertEqual(text.count("No headlines found"), 2)  # T1 and T2, not the stocks that aren't BUYs
        self.assertNotIn("DIP falls", str(recorded))


class TradeLog(unittest.TestCase):
    def test_only_open_trades_past_the_limit(self):
        header = ["Ticker", "Setup_Type", "Traded", "Entry_Date", "Exit_Date", "Exit_Price", "Instrument"]
        rows = [
            header,
            ["OLD", "TREND", "Yes", "2026-11-02", "", "", "Stock"],      # 40 weekdays before 28 December
            ["NEW", "TREND", "Yes", "2026-11-03", "", ""],
            ["DIP", "DIP", "Yes", "2026-11-02", "", ""],
            ["DONE", "TREND", "Yes", "2026-06-01", "2026-07-01", 10],
            ["SKIP", "TREND", "No", "2026-06-01", "", ""],
            ["OPT", "TREND", "Yes", "2026-06-01", "", "", "Call option"],
        ]
        ws = mock.Mock(get_all_values=lambda **_: rows)
        found = daily_tracker.trade_log.overdue_trades(mock.Mock(worksheet=lambda _: ws), date(2026, 12, 28), 40)
        self.assertEqual(found, [("OLD", date(2026, 11, 2), 40), ("DIP", date(2026, 11, 2), 40)])

    def test_week_usage(self):
        names = ["Ticker", "Traded", "Entry_Date", "Exit_Date", "Exit_Price", "Invested_USD", "Instrument"]
        rows = [
            names,
            ["A", "Yes", "2026-12-28", "", "", 240, "Stock"],                # Monday
            ["B", "Yes", "2026-12-29", "2026-12-30", 12, 250],      # closed, but still used the limit
            ["C", "Yes", "2026-12-27", "", "", 250],                # last week, still open
            ["D", "No", "2026-12-29", "", "", 250],
            ["E", "", "", "", "", ""],
            ["F", "Yes", "2026-12-29", "", "", 3900, "Call option"],  # options are kept separate
        ]
        ws = mock.Mock(get_all_values=lambda **_: rows)
        log = daily_tracker.trade_log
        with mock.patch.object(log, "open_signals_tab", lambda _: (ws, {n: i for i, n in enumerate(names)})):
            self.assertEqual(log.week_usage(None, date(2026, 12, 30)), (490.0, 2, {"A", "C"}))


class OptionExpiry(unittest.TestCase):
    def test_only_open_options_near_expiry(self):
        log = daily_tracker.trade_log
        names = ["Ticker", *log.TRADE_COLUMNS]

        def row(ticker, expiry, traded="Yes", instrument="Call option", exit_date=""):
            cells = {"Ticker": ticker, "Traded": traded, "Instrument": instrument,
                     "Exit_Date": exit_date, "Option_Expiry": expiry}
            return [cells.get(n, "") for n in names]

        rows = [
            names, row("BLANK", ""), row("EDGE", "2027-01-31"), row("LATER", "2027-02-01"), row("GONE", "2026-12-31"),
            row("SOLD", "2027-01-15", exit_date="2027-01-01"), row("STOCK", "2027-01-15", instrument="Stock"),
            row("NOT", "2027-01-15", traded="No"),
        ]
        ws = mock.Mock(get_all_values=lambda **_: rows)
        with mock.patch.object(log, "open_signals_tab", lambda _: (ws, {n: i for i, n in enumerate(names)})):
            found = log.options_to_sell(None, date(2027, 1, 1), 30)
        self.assertEqual(found, [("GONE", date(2026, 12, 31), -1), ("EDGE", date(2027, 1, 31), 30)])


class OpenTrades(unittest.TestCase):
    def test_levels_and_missing_details(self):
        log = daily_tracker.trade_log
        names = ["Ticker", "Stop_Loss", "Target_Price", *log.TRADE_COLUMNS]
        full = {"Stop_Loss": 90, "Target_Price": 120, "Traded": "Yes", "Instrument": "Stock",
                "Entry_Date": 46384, "Entry_Price": 100, "Quantity": 2}

        def row(ticker, **changes):
            cells = {**full, "Ticker": ticker, **changes}
            return [cells.get(n, "") for n in names]

        rows = [
            names, row("PLAIN"), row("MINE", My_Stop=95, My_Target="$110"), row("TYPO", My_Stop="abc"),
            row("HALF", Traded="", Entry_Date="", Quantity=""), row("CALL", Instrument="Call option"),
            row("NONE", Stop_Loss="", Target_Price=""),
            row("SOLD", Exit_Date=46385), row("NO", Traded="No"), ["IDEA", 90, 120],
        ]
        ws = mock.Mock(get_all_values=lambda **_: rows)
        with mock.patch.object(log, "open_signals_tab", lambda _: (ws, {n: i for i, n in enumerate(names)})):
            found = {t["ticker"]: t for t in log.open_trades(None)}
        self.assertEqual({k: (t["stop"], t["target"], t["missing"]) for k, t in found.items()}, {
            "PLAIN": (90.0, 120.0, []),
            "MINE": (95.0, 110.0, []),
            "TYPO": (90.0, 120.0, ["My_Stop"]),
            "HALF": (90.0, 120.0, ["Traded", "Quantity", "Entry_Date"]),
            "CALL": (90.0, 120.0, ["Option_Expiry"]),
            "NONE": (None, None, ["My_Stop", "My_Target"]),
        })


class IndicatorValues(unittest.TestCase):
    def test_blank_without_option_data(self):
        payload = {"rsi": 50.0, "vix": 16.0, "pcr": 0.85, "iv_hv_spread": 0.0, "skew_pct": 0.0,
                   "market_verdict": "BUY", "options_loaded": False}
        values = daily_tracker.trade_log.indicator_values(payload, {"net_score": 3.0})
        self.assertEqual((values["RSI"], values["VIX"]), (50.0, 16.0))
        for name in ("Score", "IV_HV", "Put_Call", "Skew", "Verdict"):
            self.assertEqual(values[name], "")
        payload.update(options_loaded=True, pcr=0.6, iv_hv_spread=4.0)
        values = daily_tracker.trade_log.indicator_values(payload, {"net_score": 3.0})
        self.assertEqual((values["Score"], values["IV_HV"], values["Put_Call"], values["Skew"]), (3.0, 4.0, 0.6, 0.0))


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
