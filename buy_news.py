"""Recent Yahoo headlines for the BUYs in the two emails.

Information only: nothing here changes a decision, a dollar amount or the sheet.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import escape

import yfinance as yf

NEWS_DAYS = 5          # older stories are left out
MAX_HEADLINES = 3      # per stock
MAX_RELATED = 6        # a story about more stocks than this is a general list
NEWS_NOTE = (
    "Headlines are for you to read before buying. They don't change any decision. "
    "Stories that look like possible bad news come first, but important news can be missing."
)
UNAVAILABLE = "News could not be loaded, so check it yourself before buying"
NOTHING_FOUND = f"No headlines found in the last {NEWS_DAYS} days, so check the news yourself before buying"

# Only decides which headlines are listed first. Words for a price fall are left out on purpose:
# they are mostly automatic "X dips more than the market" stories, which say nothing new.
WARNING_WORDS = re.compile(
    r"\b("
    r"downgrad\w*|warn\w*|lawsuits?|sues?|sued|probes?|investigat\w*|recalls?|fraud|bans?|banned|tariffs?|sanctions?|"
    r"export|restrict\w*|curbs?|antitrust|layoffs?|misses|missed|weak|cuts? (?:guidance|forecast|outlook|dividend)|"
    r"lowers? (?:guidance|forecast|outlook)|geopolitical|bankruptcy|breach|halts?|resigns?)\b",
    re.IGNORECASE,
)


def pick_headlines(stories: list[dict], ticker: str, now: float) -> list[dict]:
    """The few recent stories about this stock: possible bad news first, then the most specific, then the newest."""
    found = {}
    for story in stories:
        title, published = " ".join(str(story.get("title") or "").split()), story.get("providerPublishTime")
        related = story.get("relatedTickers") or []
        if not title or not published or ticker not in related or len(related) > MAX_RELATED:
            continue
        if now - published > NEWS_DAYS * 86400:
            continue
        link = str(story.get("link") or "")
        found.setdefault(title.lower(), {
            "title": title if len(title) <= 160 else title[:157] + "...", "publisher": str(story.get("publisher") or "Yahoo Finance"),
            "link": link if link.startswith("https://") else "", "published": published, "related": len(related),
        })
    ranked = sorted(found.values(), key=lambda s: (not WARNING_WORDS.search(s["title"]), s["related"], -s["published"]))
    return ranked[:MAX_HEADLINES]


def fetch_headlines(tickers: list[str]) -> dict:
    """Headlines for each stock. None means Yahoo could not be reached, which is not the same as no news."""
    def find(ticker):
        for attempt in range(2):
            if attempt:
                time.sleep(1)
            try:
                return pick_headlines(yf.Search(ticker, max_results=1, news_count=50).news or [], ticker, time.time())
            except Exception as exc:  # news must never stop the email
                print(f"News error: {type(exc).__name__}")
        return None

    tickers = list(dict.fromkeys(tickers))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(tickers, pool.map(find, tickers)))


def _day(story: dict) -> str:
    return datetime.fromtimestamp(story["published"], timezone.utc).strftime("%d %b")


def news_text(stories: list[dict] | None) -> str:
    """Indented lines for the plain-text email."""
    if not stories:
        return f"\n    News: {UNAVAILABLE if stories is None else NOTHING_FOUND}."
    return "".join(f"\n    News {_day(s)}: {s['title']} ({s['publisher']})" for s in stories)


def news_html(stories: list[dict] | None) -> str:
    """The same lines for the HTML email. Titles come from outside, so they are escaped."""
    if not stories:
        return f"<br><small>📰 {UNAVAILABLE if stories is None else NOTHING_FOUND}.</small>"
    lines = []
    for s in stories:
        title = escape(s["title"])
        if s["link"]:
            title = f'<a href="{escape(s["link"])}">{title}</a>'
        lines.append(f"<br><small>📰 {_day(s)}: {title} ({escape(s['publisher'])})</small>")
    return "".join(lines)
