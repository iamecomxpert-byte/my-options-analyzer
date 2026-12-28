"""Checks for the "My stocks today" list. Run with: python -m unittest test_daily_list"""
import unittest
from unittest import mock

import daily_list as dl
from analysis_engine import AnalyzerConfig

CFG = AnalyzerConfig()


def stock(ticker, bucket="WATCH", score=0.0, practice=False, owned=False, stop=None, target=None, **extra):
    rec = dict(
        signal_bucket=bucket, net_score=score, gate_reason="Good score, but x", factor_details=["❌ RSI: high", "⚪ PCR: ok"],
        entry_status="BUY NOW", setup_type="TREND" if bucket == "BUY" else "", is_practice=practice,
        entry_zone_low=95.0, entry_zone_high=101.0, stop_loss=90.0, target_price=120.0, alloc_usd=0 if practice else 500,
    )
    rec.update(extra)
    return dict(ticker=ticker, owned=owned, stop=stop, target=target, payload={"price": 100.0}, rec=rec)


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
        self.assertIn("up to $500", rows[0]["label"])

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
        with mock.patch.object(dl, "select_daily_list", side_effect=lambda e, c: ([dict_set(x) for x in e], [], [])):
            rows = dl.build_rows(items, CFG)
        self.assertEqual([r["ticker"] for r in rows], ["A", "B"])

    def test_caution_matches_the_kind_of_buy(self):
        money = dl.build_rows([stock("A", "BUY", 2)], CFG)
        practice = dl.build_rows([stock("A", "BUY", 2, practice=True)], CFG)
        self.assertIn("56%", dl.caution(money))
        self.assertNotIn("56%", dl.caution(practice))
        self.assertIn("tracking only", dl.caution(practice))

    def test_table_cannot_be_broken_by_symbols(self):
        row = dl.build_rows([stock("A", "ALMOST", gate_reason="below $90 | x")], CFG)[0]
        self.assertIn("below \\$90 / x", dl.as_table([row]))


class Inputs(unittest.TestCase):
    def test_typed_tickers(self):
        self.assertEqual(dl.clean_tickers("nvda, msft NVDA;brk-b\nBF.B"), ["NVDA", "MSFT", "BRK-B", "BF.B"])

    def test_watchlist(self):
        found = dl.parse_watchlist([
            ["Ticker", "Active (Yes/No)", "Status", "Active_Stop", "Active_Target"],
            ["nvda", "Yes", "ENTERED", "$1,100.50", "1300"], ["MSFT", "No", "", "", ""], ["AAPL", "yes", "WATCH"],
        ])
        self.assertEqual([(s["ticker"], s["owned"], s["stop"]) for s in found], [("NVDA", True, 1100.5), ("AAPL", False, None)])

    def test_one_failure_does_not_stop_the_list(self):
        def fake(ticker, *_):
            if ticker == "BAD":
                raise RuntimeError
            return {"payload": {"price": 1.0}, "rec": {"ok": 1}}
        with mock.patch.object(dl, "fetch_market_context", return_value=(None, 16.0)), \
                mock.patch.object(dl, "evaluate_ticker", side_effect=fake):
            found = dl.evaluate_list([{"ticker": "BAD"}, {"ticker": "OK"}], CFG)
        self.assertEqual([e["rec"] is None for e in found], [True, False])


if __name__ == "__main__":
    unittest.main()
