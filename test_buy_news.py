"""Checks for the headlines beside each BUY. Run with: python -m unittest test_buy_news"""
import unittest

import buy_news

NOW = 1_800_000_000


def story(title, hours=1, related=("AMD",), **extra):
    return {"title": title, "publisher": "Wire", "link": "https://x.test", "providerPublishTime": NOW - hours * 3600,
            "relatedTickers": list(related), **extra}


class Pick(unittest.TestCase):
    def titles(self, *stories):
        return [s["title"] for s in buy_news.pick_headlines(list(stories), "AMD", NOW)]

    def test_possible_bad_news_comes_first(self):
        self.assertEqual(
            self.titles(story("New"), story("Older", 5), story("Chip export limits", 50, ("NVDA", "AMD")), story("Oldest", 9)),
            ["Chip export limits", "New", "Older"],
        )

    def test_old_unrelated_repeated_and_broken_stories_are_left_out(self):
        self.assertEqual(self.titles(
            story("Keep"), story("keep", 2), story("Old", 121), story("Other", related=("HD",)),
            story("List", related=("AMD", *"ABCDEF")), {"title": "No date", "relatedTickers": ["AMD"]}, {},
            story("No tickers", relatedTickers=None),
        ), ["Keep"])

    def test_unsafe_links_are_dropped(self):
        picked = buy_news.pick_headlines([story("A", link="javascript:alert(1)")], "AMD", NOW)
        self.assertNotIn("href", buy_news.news_html(picked))


if __name__ == "__main__":
    unittest.main()
