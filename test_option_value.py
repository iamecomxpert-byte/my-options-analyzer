"""Checks for the option rules. Run with: python -m unittest test_option_value"""
import unittest

import option_value as ov

RATE = 0.04


def contract(strike=90, days=365, vol=0.35, gap=0.04, stock=100):
    mid = ov.call_price(stock, strike, days / 365, vol, RATE)
    return ov.rate_contract(stock, strike, days, mid * (1 - gap / 2), mid * (1 + gap / 2), RATE)


class Picking(unittest.TestCase):
    def test_expiry_is_closest_to_a_year(self):
        self.assertEqual(ov.pick_expiry({"a": 90, "b": 280, "c": 385, "d": 540}), "c")
        self.assertIsNone(ov.pick_expiry({"a": 90, "d": 540}))

    def test_rating_recovers_volatility_and_cost(self):
        c = contract()
        self.assertAlmostEqual(c["option_vol"], 0.35, places=4)
        self.assertAlmostEqual(c["cost"], c["ask"] * 100)
        self.assertAlmostEqual(c["spread_share"], 0.04)

    def test_dividends_are_allowed_for(self):
        mid = ov.call_price(100, 95, 1, 0.25, RATE, 0.06)
        c = ov.rate_contract(100, 95, 365, mid, mid, RATE, 0.06)
        self.assertAlmostEqual(c["option_vol"], 0.25, places=4)
        self.assertLess(c["true_delta"], ov.rate_contract(100, 95, 365, mid, mid, RATE)["true_delta"])

    def test_no_live_quote_is_never_rated(self):
        for bid, ask in ((0, 5), (None, 5), (float("nan"), 5), (6, 5)):
            self.assertIsNone(ov.rate_contract(100, 90, 365, bid, ask, RATE))

    def test_strike_is_closest_to_delta_70(self):
        best = ov.pick_contract([contract(k) for k in range(60, 141, 5)] + [None])
        self.assertAlmostEqual(best["true_delta"], 0.70, delta=0.05)
        self.assertLess(best["strike"], 100)

    def test_narrow_gap_comes_first(self):
        best = ov.pick_contract([contract(88, gap=0.3), contract(86, gap=0.03)], 0.5, 0.9)
        self.assertEqual(best["strike"], 86)


class Plan(unittest.TestCase):
    def test_sale_is_30_days_before_expiry(self):
        self.assertEqual(ov.holding_days(365), 335)
        self.assertEqual(ov.holding_days(20), 1)

    def test_results_rise_with_the_stock_and_never_lose_more_than_the_cost(self):
        c = contract()
        profits = [p for _, p in ov.results_at_sale(c)]
        self.assertEqual(profits, sorted(profits))
        self.assertGreaterEqual(profits[0], -c["cost"])
        self.assertLess(dict(ov.results_at_sale(c))[0], 0)  # time decay when the stock goes nowhere
        self.assertGreater(profits[-1], c["cost"])

    def test_results_match_a_direct_price(self):
        c = contract(gap=0.0)
        expected = (ov.call_price(120, 90, 30 / 365, 0.35, RATE) - ov.call_price(100, 90, 1, 0.35, RATE)) * 100
        self.assertAlmostEqual(dict(ov.results_at_sale(c))[20], expected, places=2)

    def test_action(self):
        c = contract()
        self.assertEqual(ov.option_action(c, True, 5000)[0], "BUY 1 CONTRACT")
        self.assertEqual(ov.option_action(c, False, 5000)[0], "DON'T BUY YET")
        self.assertEqual(ov.option_action(c, True, 500)[0], "TOO EXPENSIVE")
        self.assertEqual(ov.option_action(contract(gap=0.2), True, 5000)[0], "DON'T BUY")
        self.assertEqual(ov.option_action(None, True, 5000)[0], "NO OPTION TODAY")


if __name__ == "__main__":
    unittest.main()
