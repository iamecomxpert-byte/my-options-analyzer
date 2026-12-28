import unittest
from datetime import date, timedelta

from practice_results import NO_ENTRY, OPEN, WAITING, benchmark_change, follow_trade

SIGNAL_DAY = date(2027, 1, 4)


def bars(*rows, splits=None):
    """Each row is (open, high, low, close), starting on the signal day."""
    return [
        {"date": SIGNAL_DAY + timedelta(days=i), "open": o, "high": h, "low": l, "close": c,
         "split": (splits or {}).get(i, 0)}
        for i, (o, h, l, c) in enumerate(rows)
    ]


def follow(*rows, max_days=40, splits=None):
    return follow_trade(bars(*rows, splits=splits), SIGNAL_DAY, 90, 110, max_days)


class FollowTrade(unittest.TestCase):
    flat = (100, 101, 99, 100)

    def test_waits_for_the_next_trading_day(self):
        self.assertEqual(follow((100, 200, 1, 100)), {"result": WAITING})

    def test_enters_at_next_open_and_stays_open(self):
        trade = follow(self.flat, (101, 102, 100, 101))
        self.assertEqual((trade["result"], trade["entry"]), (OPEN, 101))
        self.assertNotIn("exit", trade)

    def test_target(self):
        trade = follow(self.flat, self.flat, (105, 112, 104, 111))
        self.assertEqual((trade["result"], trade["exit"]), ("Target hit", 110))

    def test_stop_wins_when_both_touched(self):
        trade = follow(self.flat, (100, 115, 85, 100))
        self.assertEqual((trade["result"], trade["exit"]), ("Stop hit", 90))

    def test_opening_beyond_a_level_uses_the_opening_price(self):
        self.assertEqual(follow(self.flat, self.flat, (80, 85, 79, 84))["exit"], 80)
        self.assertEqual(follow(self.flat, self.flat, (115, 116, 80, 90))["exit"], 115)

    def test_no_entry_when_it_opens_past_the_stop_or_target(self):
        self.assertEqual(follow(self.flat, (85, 95, 84, 94))["result"], NO_ENTRY)
        self.assertEqual(follow(self.flat, (112, 113, 111, 112))["result"], NO_ENTRY)

    def test_time_limit_counts_the_entry_day(self):
        rows = [self.flat, self.flat, self.flat, (100, 101, 99, 100.5)]
        trade = follow(*rows, max_days=3)
        self.assertEqual((trade["result"], trade["exit"]), ("Time limit", 100.5))
        self.assertEqual(trade["exit_date"], SIGNAL_DAY + timedelta(days=3))
        self.assertEqual(follow(*rows, max_days=4)["result"], OPEN)
        self.assertEqual(follow(*rows, max_days=None)["result"], OPEN)

    def test_split_does_not_trigger_the_stop(self):
        half = (50, 50.5, 49.5, 50)
        self.assertEqual(follow(half, half, half, splits={2: 2})["result"], OPEN)

    def test_benchmark(self):
        b = bars((10, 1, 1, 1), (1, 1, 1, 12))
        self.assertAlmostEqual(benchmark_change(b, b[0]["date"], b[1]["date"]), 0.2)
        self.assertIsNone(benchmark_change(b[:1], b[0]["date"], b[1]["date"]))


if __name__ == "__main__":
    unittest.main()
