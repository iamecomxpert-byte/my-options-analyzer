"""Checks for the "My stocks today" list. Run with: python -m unittest test_daily_list"""
import unittest
from datetime import date
from unittest import mock

import daily_list as dl
from analysis_engine import AnalyzerConfig

CFG = AnalyzerConfig()


def stock(ticker, bucket="WATCH", score=0.0, practice=False, owned=False, stop=None, target=None, **extra):
    rec = dict(
        signal_bucket=bucket, net_score=score, gate_reason="Good score, but x", factor_details=["❌ RSI: high", "⚪ PCR: ok"],
        entry_status="BUY NOW", earnings_days_until=30, setup_type="TREND" if bucket == "BUY" else "", is_practice=practice,
        entry_zone_low=95.0, entry_zone_high=101.0, stop_loss=90.0, target_price=120.0, alloc_usd=0 if practice else 250,
    )
    rec.update(extra)
    return dict(ticker=ticker, owned=owned, stop=stop, target=target, payload={"price": 100.0, "pcr": 0.7}, rec=rec)


def dict_set(item):
    item["alloc_usd"] = 250.0
    return item


class Rows(unittest.TestCase):
    def test_order_is_closest_to_a_buy_first(self):
        rows = dl.build_rows([
            stock("AVOID", "SELL", -3), stock("LOW", score=-1), stock("HIGH", score=0.9), stock("NEAR", "ALMOST", 2),
            stock("PRAC", "BUY", 2, practice=True), stock("BUY", "BUY", 2), stock("OWN", owned=True, stop=80, target=130),
            dict(ticker="GONE", payload=None, rec=None),
        ], CFG)
        self.assertEqual([r["ticker"] for r in rows], ["OWN", "BUY", "PRAC", "NEAR", "HIGH", "LOW", "AVOID", "GONE"])

    def test_practice_buys_never_show_money(self):
        row = dl.build_rows([stock("A", "BUY", 2, practice=True)], CFG)[0]
        self.assertEqual(row["label"], "🔵 PRACTICE Trend BUY ($0)")
        self.assertIn("0 to buy with money, 1 practice BUY,", dl.headline([row]))

    def test_money_buys_stay_within_the_budget(self):
        rows = dl.build_rows([stock(t, "BUY", s) for t, s in (("A", 4), ("B", 3), ("C", 2))], CFG)
        self.assertEqual([r["rank"] for r in rows], [1, 1, 3])
        self.assertIn("up to $250", rows[0]["label"])

    def test_owned_stocks_flag_stops_targets_and_gaps(self):
        cases = [((110, 130), "STOP HIT"), ((80, 95), "TARGET HIT"), ((80, 130), "HOLD"), ((None, 130), "NO ALARM")]
        for (stop, target), expected in cases:
            row = dl.build_rows([stock("A", owned=True, stop=stop, target=target)], CFG)[0]
            self.assertIn(expected, row["label"])
        gone = dl.build_rows([dict(ticker="A", owned=True, payload=None, rec=None)], CFG)[0]
        self.assertIn("NO PRICE", gone["label"])

    def test_reasons_and_score(self):
        row = dl.build_rows([stock("A", score=0.5)], CFG)[0]
        self.assertEqual(row["score_text"], "+0.5")
        self.assertIn("RSI: high", row["note"])
        self.assertNotIn("PCR", row["note"])

    def test_missing_conditions_set_the_reason_and_order(self):
        rows = dl.build_rows([
            stock("TWO", score=5, missing=["a", "b"]), stock("ONE", score=-1, missing=["below its 200-day average"]),
        ], CFG)
        self.assertEqual([r["ticker"] for r in rows], ["ONE", "TWO"])
        self.assertEqual(rows[0]["note"], "Missing: below its 200-day average")

    def test_buys_keep_the_engine_order(self):
        items = [stock("A", "BUY", 1), stock("B", "BUY", 9)]
        with mock.patch.object(dl, "select_daily_list", side_effect=lambda e, *_: ([dict_set(x) for x in e], [], [])):
            rows = dl.build_rows(items, CFG)
        self.assertEqual([r["ticker"] for r in rows], ["A", "B"])

    def test_caution_matches_the_kind_of_buy(self):
        money = dl.build_rows([stock("A", "BUY", 2)], CFG)
        practice = dl.build_rows([stock("A", "BUY", 2, practice=True)], CFG)
        self.assertIn("59%", dl.caution(money))
        self.assertNotIn("59%", dl.caution(practice))
        self.assertIn("tracking only", dl.caution(practice))

    def test_trades_already_made_this_week_count(self):
        items = lambda: [stock(t, "BUY", s) for t, s in (("A", 4), ("B", 3), ("C", 2))]
        rows = dl.build_rows(items(), CFG, spent=250, trades=1, open_tickers={"A"})
        self.assertEqual({r["ticker"]: r["rank"] for r in rows}, {"A": 3, "B": 1, "C": 3})
        self.assertIn("already have a trade", next(r for r in rows if r["ticker"] == "A")["label"])

    def test_data_gaps_are_shown(self):
        item = stock("A", "BUY", 2, earnings_days_until=None, options_loaded=False)
        note = dl.build_rows([item], CFG)[0]["note"]
        self.assertIn("No earnings date", note)
        self.assertIn("score is incomplete", note)

    def test_loss_at_stop(self):
        rows = dl.build_rows([stock(t, "BUY", n) for t, n in (("A", 4), ("B", 3), ("C", 2))] + [stock("D")], CFG)
        self.assertEqual([r.get("loss") for r in rows], [25.0, 25.0, 25.0, None])  # stop is 10% below the price
        self.assertIn("\\$25 on \\$250", dl.as_table(rows))
        self.assertNotIn("loss", dl.build_rows([stock("A", "BUY", 2, practice=True)], CFG)[0])

    def test_same_industry_warning(self):
        rows = dl.build_rows([stock("HD", "BUY", 4), stock("LOW", "BUY", 3), stock("SO", "BUY", 2), stock("KSS")], CFG)
        found = dl.industry_warnings(rows, {"HD": "Shops", "LOW": "Shops", "SO": "Power", "KSS": "Shops"})
        self.assertEqual(len(found), 1)
        self.assertIn("HD and LOW are in the same industry (Shops)", found[0])
        self.assertIn("No industry was found for SO", dl.industry_warnings(rows, {"HD": "Shops", "LOW": "Homes"})[0])
        self.assertEqual(dl.industry_warnings([], {}), [])

    def test_table_cannot_be_broken_by_symbols(self):
        row = dl.build_rows([stock("A", "ALMOST", gate_reason="below $90 | x")], CFG)[0]
        self.assertIn("below \\$90 / x", dl.as_table([row]))


class Inputs(unittest.TestCase):
    def test_typed_tickers(self):
        self.assertEqual(dl.clean_tickers("nvda, msft NVDA;brk-b\nBF.B"), ["NVDA", "MSFT", "BRK-B", "BF.B"])

    def test_default_list_survives_the_text_box(self):
        self.assertEqual(len(dl.DEFAULT_TICKERS), 58)
        self.assertEqual(dl.clean_tickers(", ".join(dl.DEFAULT_TICKERS)), dl.DEFAULT_TICKERS)
        self.assertLessEqual(len(dl.DEFAULT_TICKERS), dl.MAX_TYPED)

    def test_watchlist(self):
        found = dl.parse_watchlist([
            ["Ticker", "Active (Yes/No)", "Status", "Active_Stop", "Active_Target"],
            ["nvda", "Yes", "ENTERED", "$1,100.50", "1300"], ["MSFT", "No", "", "", ""], ["AAPL", "yes", "WATCH"],
        ])
        self.assertEqual([(s["ticker"], s["owned"], s["stop"]) for s in found], [("NVDA", True, 1100.5), ("AAPL", False, None)])

    def test_long_watchlists_are_not_cut(self):
        rows = [["Ticker", "Active (Yes/No)"]] + [[f"T{i}", "Yes"] for i in range(150)]
        self.assertEqual(len(dl.parse_watchlist(rows)), 150)

    def test_week_usage_reads_the_sheet_rows(self):
        head = ["Ticker", "Traded", "Entry_Date", "Exit_Date", "Exit_Price", "Invested_USD", "Instrument"]
        rows = [head, ["A", "Yes", "2026-12-29", "", "", "$250.00"], ["B", "Yes", "2026-12-28", "2026-12-30", "5", "240"],
                ["C", "Yes", "2026-12-24", "", "", "100"], ["D", "No", "2026-12-29", "", "", ""],
                ["E", "Yes", "2026-12-29", "", "", "$3,900.00", "Call option"]]
        self.assertEqual(dl.parse_week_usage(rows, date(2026, 12, 30)), (490.0, 2, {"A", "C"}))
        self.assertEqual(dl.parse_week_usage([], date(2026, 12, 30)), (0.0, 0, set()))

    def test_one_failure_does_not_stop_the_list(self):
        def fake(ticker, *_):
            if ticker == "BAD":
                raise RuntimeError
            return {"payload": {"price": 1.0, "pcr": 0.7, "upcoming_earnings": {}}, "rec": {"ok": 1}}
        with mock.patch.object(dl, "fetch_market_context", return_value=(None, 16.0)), \
                mock.patch.object(dl, "evaluate_ticker", side_effect=fake), \
                mock.patch.object(dl.time, "sleep"):
            found = dl.evaluate_list([{"ticker": "BAD"}, {"ticker": "OK"}], CFG)
        self.assertEqual([e["rec"] is None for e in found], [True, False])


if __name__ == "__main__":
    unittest.main()
