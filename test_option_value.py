"""Checks for the option expected result. Run with: python -m unittest test_option_value"""
import unittest

import numpy as np
import pandas as pd

import option_value as ov

RATE = 0.043


def result(strike=100, days=90, option_vol=0.35, stock_vol=0.35, spread=0.0, target=100, stop=30):
    mid = ov.call_price(100, strike, days / 365, option_vol, RATE)
    return ov.expected_result(100, strike, days, mid - spread / 2, mid + spread / 2, stock_vol, RATE, target, stop)


def simulate(strike, days, option_vol, stock_vol, target, stop, runs=60000):
    """Independent check: play out many random price paths."""
    rng = np.random.default_rng(7)
    entry = ov.call_price(100, strike, days / 365, option_vol, RATE)
    hold = ov.holding_days(days) / 365
    steps = round(hold * 252)
    dt, log_price = hold / steps, np.zeros(runs)
    live, profit = np.ones(runs, bool), np.zeros(runs)
    hits = [0, 0]
    for day in range(1, steps + 1):
        log_price += (RATE - stock_vol**2 / 2) * dt + stock_vol * np.sqrt(dt) * rng.standard_normal(runs)
        option = ov.call_price(100 * np.exp(log_price), strike, days / 365 - day * dt, option_vol, RATE)
        up, down = live & (option >= entry * (1 + target / 100)), live & (option <= entry * (1 - stop / 100))
        hits[0] += up.sum()
        hits[1] += down.sum()
        sold = live if day == steps else up | down
        profit[sold] = option[sold] * np.exp(-RATE * day * dt) - entry
        live = live & ~sold
    return hits[0] / runs, hits[1] / runs, profit.mean() / entry


class ExpectedResult(unittest.TestCase):
    def test_fairly_priced_option_has_no_edge_whatever_the_settings(self):
        for target, stop in ((100, 30), (50, 50), (150, 10)):
            self.assertAlmostEqual(result(target=target, stop=stop)["ev_pct"], 0, delta=0.002)

    def test_spread_is_taken_off_in_full(self):
        self.assertAlmostEqual(result()["ev"] - result(spread=0.4)["ev"], 0.4, places=3)

    def test_cheap_options_gain_and_expensive_ones_lose(self):
        self.assertGreater(result(stock_vol=0.45)["ev"], 0)
        self.assertLess(result(stock_vol=0.25)["ev"], 0)

    def test_matches_an_independent_simulation(self):
        for strike, days, option_vol, stock_vol in ((100, 90, 0.35, 0.45), (105, 45, 0.6, 0.45), (110, 37, 0.5, 0.5)):
            mine = result(strike, days, option_vol, stock_vol)
            p_target, p_stop, average = simulate(strike, days, option_vol, stock_vol, 100, 30)
            self.assertAlmostEqual(mine["ev_pct"], average, delta=0.02)
            self.assertAlmostEqual(mine["p_target"], p_target, delta=0.08)
            self.assertAlmostEqual(mine["p_stop"], p_stop, delta=0.08)

    def test_chances_add_up_to_one(self):
        r = result(110, 37, 0.5, 0.4)
        self.assertAlmostEqual(r["p_target"] + r["p_stop"] + r["p_neither"], 1, places=9)

    def test_no_result_without_a_usable_live_quote(self):
        ok = dict(stock=100, strike=100, days_to_expiry=90, bid=7.0, ask=7.2, stock_vol=0.35, rate=RATE,
                  target_pct=100, stop_pct=30)
        self.assertIsNotNone(ov.expected_result(**ok))
        for bad in (dict(bid=0), dict(ask=0), dict(bid=8.0), dict(stock_vol=None), dict(stock=float("nan")),
                    dict(days_to_expiry=0), dict(stock=150)):
            self.assertIsNone(ov.expected_result(**{**ok, **bad}))


class Helpers(unittest.TestCase):
    def test_volatility_uses_the_lower_figure(self):
        rng = np.random.default_rng(1)
        calm_lately = np.r_[rng.normal(0, 0.03, 230), rng.normal(0, 0.01, 20)]
        wild_lately = np.r_[rng.normal(0, 0.01, 230), rng.normal(0, 0.03, 20)]
        for moves in (calm_lately, wild_lately):
            vol = ov.cautious_volatility(pd.Series(100 * np.exp(np.cumsum(np.r_[0, moves]))))
            self.assertLess(vol, 0.3)
        self.assertIsNone(ov.cautious_volatility(pd.Series([100.0] * 30)))

    def test_best_contract_ignores_missing_quotes(self):
        a, b, c = dict(ev=2, ev_pct=0.01), dict(ev=1, ev_pct=0.05), dict(ev=None)
        self.assertIs(ov.best_by_result([a, b, c]), b)
        self.assertIsNone(ov.best_by_result([c]))

    def test_plain_words(self):
        self.assertEqual(ov.describe_result(dict(ev=-0.714)), "-$71")
        self.assertEqual(ov.describe_result(dict(ev=12.5)), "+$1,250")
        self.assertEqual(ov.describe_result(dict(ev=None)), "No live quote")


if __name__ == "__main__":
    unittest.main()
