"""Strategy summary shown at the top of the Dashboard tab.

It does no market maths. It takes decisions made elsewhere and turns them into one action:
- Today's decision (analysis_engine) is the only signal that sets the action.
- The strict and weighted market verdicts are background. They never create or cancel a BUY.
- Saturday's saved signal is shown for comparison only.
- If important data is missing, the answer is "NOT ENOUGH DATA", never a BUY.
- A BUY with $0 allocated is a practice trade: follow it, but don't put money in.
"""
import json
import math
from datetime import date, datetime
from html import escape

from analysis_engine import BUY_WIN_RATE
from trade_log import SIGNALS_TAB, to_date

COLORS = {
    "green": ("#28a745", "rgba(40, 167, 69, 0.12)"),
    "orange": ("#ff9800", "rgba(255, 152, 0, 0.12)"),
    "red": ("#dc3545", "rgba(220, 53, 69, 0.12)"),
    "blue": ("#0d6efd", "rgba(13, 110, 253, 0.10)"),
    "grey": ("#6c757d", "rgba(108, 117, 125, 0.12)"),
}
SETUP_NAMES = {"TREND": "Trend BUY", "DIP": "Dip BUY"}
BUCKET_NAMES = {"BUY": "BUY", "ALMOST": "Almost ready", "WATCH": "WAIT", "SELL": "AVOID"}
SATURDAY_MAX_AGE_DAYS = 7
EARNINGS_WARNING_DAYS = 10


def _verdict_word(verdict) -> str:
    text = str(verdict or "").upper()
    return next((w for w in ("BUY", "WAIT", "DROP") if w in text), "")


def _is_positive(value) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


def describe_market(strict_verdict, strict_passed, weighted_verdict, weighted_confidence) -> tuple[str, bool]:
    """Return (plain-English description, whether both verdicts say BUY)."""
    strict, weighted = _verdict_word(strict_verdict), _verdict_word(weighted_verdict)
    if not strict or not weighted:
        return "Not available", False
    detail = f"strict {strict} ({strict_passed} of 5), weighted {weighted} ({float(weighted_confidence):.0f}%)"
    if strict == weighted:
        label = {"BUY": "Calm", "WAIT": "Unsettled", "DROP": "Rough"}[strict]
    else:
        label = "Mixed"
    return f"{label}: {detail}", strict == weighted == "BUY"


def describe_saturday(saturday: dict | None, today_bucket: str, today: date) -> tuple[str, str, bool]:
    """Return (what Saturday said, how it compares with today, whether it is a usable Saturday signal)."""
    status = (saturday or {}).get("status", "not_connected")
    if status == "not_connected":
        return "Not connected", "Not used", False
    if status == "error":
        return "Could not read the sheet", "Not used", False
    if status != "ok":
        return "No saved signal for this stock", "Not used", False

    bucket = saturday["bucket"]
    label = SETUP_NAMES.get(saturday.get("setup_type", ""), "BUY") if bucket == "BUY" else BUCKET_NAMES.get(bucket, bucket)
    age = (today - saturday["run_date"]).days
    says = f"{label}, {'today' if age == 0 else '1 day ago' if age == 1 else f'{age} days ago'}"
    if age > SATURDAY_MAX_AGE_DAYS:
        return says, "Too old to compare", False
    if today_bucket == bucket:
        return says, "Same as today", True
    if today_bucket == "BUY":
        return says, "🆕 New since Saturday", True
    return says, "⚠️ Changed since Saturday", True


def build_summary(rec: dict, price, market: dict, saturday: dict | None = None,
                  missing: list[str] | None = None,
                  options_loaded: bool = True, today: date | None = None) -> dict:
    """Combine every signal into one action. `missing` lists important data that could not be loaded."""
    today = today or datetime.now().date()
    rec = rec or {}
    bucket = str(rec.get("signal_bucket") or "WATCH").upper()
    entry_status = str(rec.get("entry_status") or "").upper()
    setup = SETUP_NAMES.get(str(rec.get("setup_type") or "").upper(), "BUY")
    reason = str(rec.get("gate_reason") or rec.get("summary") or "").strip()
    missing = list(missing or [])
    if not _is_positive(price):
        missing.append("current price")
    is_buy = bucket == "BUY"
    if is_buy and not all(_is_positive(rec.get(k)) for k in ("entry_zone_low", "entry_zone_high", "stop_loss", "target_price")):
        missing.append("trade plan")

    market_text, market_all_buy = describe_market(**market)
    plan, notes, money_buy_now = None, [], False

    if missing:
        bucket, is_buy = "NO_DATA", False
        action, color = "NOT ENOUGH DATA · No trade", "grey"
        reason = f"Could not load: {', '.join(missing)}."
        decision_text, next_step = "Not enough data", "don't trade on this result. Try again later."
    elif is_buy:
        low, high = float(rec["entry_zone_low"]), float(rec["entry_zone_high"])
        buy_now = entry_status == "BUY NOW"
        entry = float(price) if buy_now else high
        stop, target = float(rec["stop_loss"]), float(rec["target_price"])
        alloc = float(rec["alloc_usd"]) if _is_positive(rec.get("alloc_usd")) else 0.0
        practice = alloc == 0
        money_buy_now = buy_now and not practice
        shares = int(alloc // entry)
        spend = shares * entry if shares else alloc
        plan = {
            "low": low, "high": high, "alloc": alloc, "shares": shares, "spend": spend, "in_zone": buy_now,
            "practice": practice, "stop": stop, "target": target,
            "loss_pct": (entry - stop) / entry * 100, "gain_pct": (target - entry) / entry * 100,
            "loss": spend * (entry - stop) / entry, "gain": spend * (target - entry) / entry,
        }
        zone = f"${low:.2f} and ${high:.2f}"
        decision_text = f"{setup} (practice)" if practice else setup
        if practice:
            action, color = f"PRACTICE ONLY · {setup}", "blue"
            next_step = "don't put money in. " + (
                "To practise, note today's price and follow the stop and target." if buy_now
                else f"The practice entry is a price between {zone}."
            )
            notes.append(f"{setup}s have not reliably beaten simply holding the market in past-price tests, so no money is suggested.")
        else:
            action = f"BUY NOW · {setup}" if buy_now else f"BUY AT PRICE · {setup}"
            color = "green" if buy_now else "orange"
            next_step = (
                "buy inside the zone, then set your stop and target alarms straight away."
                if buy_now else
                f"don't buy at today's price of ${float(price):.2f}. Wait until it is between {zone}, then check this page again."
            )
            notes.append("This plan is for shares, not options. "
                         f"In past-price tests this rule won about {BUY_WIN_RATE}% of trades but didn't beat simply holding the S&P 500, "
                         "so only use money you can afford to lose.")
            notes.append("The amount is for this stock alone. Count it towards your weekly budget with anything else you buy.")
        if plan["gain_pct"] < plan["loss_pct"] - 0.1:
            notes.append(f"The stop is further away than the target: you risk {plan['loss_pct']:.1f}% to aim for {plan['gain_pct']:.1f}%.")
        if rec.get("max_hold_days"):
            notes.append(f"If neither the stop nor the target is reached, close it after {int(rec['max_hold_days'])} trading days.")
        earnings_days = rec.get("earnings_days_until")
        if earnings_days is None:
            if "earnings date" not in reason:  # the engine's reason normally says it already
                notes.append("No earnings date was found. Check it yourself before buying.")
        elif 0 <= earnings_days <= EARNINGS_WARNING_DAYS:
            notes.append(f"Earnings are {'today' if earnings_days == 0 else f'in {earnings_days} day' + ('s' if earnings_days != 1 else '')}. The price can jump past your stop.")
        if not market_all_buy:
            notes.append("Market conditions are not fully supportive, so take extra care. This does not cancel the signal.")
    elif bucket == "SELL":
        action, color, decision_text = "AVOID · Don't buy", "red", "AVOID"
        next_step = "leave this stock alone for now."
    elif bucket == "ALMOST":
        action, color, decision_text = "ALMOST READY · Don't buy yet", "orange", "Almost ready"
        next_step = "keep it on your list and check again on the next trading day."
    else:
        action, color, decision_text = "WAIT · No trade today", "orange", "WAIT"
        next_step = "nothing today."

    if not options_loaded and not missing:
        notes.append("Option prices could not be loaded, so the score may be less reliable today.")

    sat_says, sat_use, sat_usable = describe_saturday(saturday, bucket, today)
    if bucket == "NO_DATA" and sat_usable:
        sat_use = "Can't compare today"
    if sat_usable and saturday["bucket"] == "BUY" and not is_buy:
        notes.append("Saturday said BUY. Don't open a new position. If you already bought, keep to the stop and target you set.")

    if money_buy_now:
        ai_rule = f"Today's decision is {action}. Don't promise a profit, and mention the stop loss."
    else:
        ai_rule = f"Today's decision is {action}. Don't suggest investing money in this stock or its options today."

    market_use = "Background" if is_buy else "Background, can't create a BUY"
    return {
        "action": action, "color": color, "reason": reason, "plan": plan, "next_step": next_step, "notes": notes,
        "ai_rule": ai_rule,
        "money_buy_now": money_buy_now,  # True only when today is a day to buy with real money
        "rows": [
            ("Today's decision", decision_text, "Decides the action"),
            ("Market conditions", market_text, market_use),
            ("Saturday signal", sat_says, sat_use),
        ],
    }


def parse_saturday_rows(values: list[list[str]], ticker: str) -> dict:
    """Find the newest saved Saturday row for a ticker, using column names so extra columns don't matter."""
    if not values:
        return {"status": "none"}
    col = {str(h).strip(): i for i, h in enumerate(values[0])}
    if not {"Run_Date", "Ticker", "Signal"} <= set(col):
        return {"status": "error"}

    def cell(row, name):
        i = col.get(name)
        return str(row[i]).strip() if i is not None and i < len(row) else ""

    newest = None
    for row in values[1:]:
        if cell(row, "Ticker").upper() != ticker.strip().upper():
            continue
        # The daily tracker writes to the same tab. Older Saturday rows have no Source.
        if cell(row, "Source").upper() not in ("", "SATURDAY"):
            continue
        run_date = to_date(cell(row, "Run_Date"))
        if run_date is None:
            continue
        bucket = cell(row, "Signal").split("|")[0].strip().upper()
        if bucket not in BUCKET_NAMES:
            continue
        # ">=" keeps the later row when Saturday's job ran more than once on the same day.
        if newest is None or run_date >= newest["run_date"]:
            newest = {"status": "ok", "bucket": bucket, "run_date": run_date,
                      "setup_type": cell(row, "Setup_Type").upper()}
    return newest or {"status": "none"}


def read_sheet_values(credentials_json, spreadsheet_id: str, tab: str = SIGNALS_TAB) -> list[list[str]]:
    """Read one tab of the Google Sheet. The access requested is read-only."""
    import gspread
    from google.oauth2.service_account import Credentials

    info = json.loads(credentials_json) if isinstance(credentials_json, str) else dict(credentials_json)
    creds = Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"]
    )
    client = gspread.authorize(creds)
    client.set_timeout(15)
    return client.open_by_key(spreadsheet_id).worksheet(tab).get_all_values()


def render_summary(st, summary: dict) -> None:
    """Draw the summary with Streamlit."""
    line, background = COLORS[summary["color"]]
    st.subheader("🧭 Strategy Summary")
    st.markdown(
        f'<div style="border:2px solid {line};background:{background};border-radius:10px;padding:16px 20px;margin-bottom:12px;">'
        f'<div style="font-size:1.6rem;font-weight:700;color:{line};">{escape(summary["action"])}</div>'
        f'<div style="font-size:1.05rem;margin-top:4px;">{escape(summary["reason"]).replace("$", "&#36;")}</div></div>',
        unsafe_allow_html=True,
    )
    plan = summary["plan"]
    if plan:
        cols = st.columns(4)
        cols[0].metric("Buy zone", f"${plan['low']:.0f} – ${plan['high']:.0f}" if plan["low"] >= 100 else f"${plan['low']:.2f} – ${plan['high']:.2f}")
        cols[0].caption(f"Exactly \\${plan['low']:.2f} to \\${plan['high']:.2f}. Price is {'inside' if plan['in_zone'] else 'outside'}.")
        cols[1].metric("Spend up to", f"${plan['alloc']:.0f}")
        cols[2].metric("Stop loss", f"${plan['stop']:.2f}")
        cols[3].metric("Target", f"${plan['target']:.2f}")
        if plan["practice"]:
            cols[1].caption("Practice only")
            cols[2].caption(f"{plan['loss_pct']:.1f}% below entry")
            cols[3].caption(f"{plan['gain_pct']:.1f}% above entry")
        else:
            cols[1].caption(f"{plan['shares']} share{'s' if plan['shares'] != 1 else ''} = \\${plan['spend']:.0f}" if plan["shares"] else "Less than one whole share")
            cols[2].caption(f"Lose about \\${plan['loss']:.0f}")
            cols[3].caption(f"Gain about \\${plan['gain']:.0f}")
    table = "| Signal | Says | How it is used |\n|---|---|---|\n"
    st.markdown(table + "\n".join("| " + " | ".join(row) + " |" for row in summary["rows"]))
    next_step = summary["next_step"].replace("$", "\\$")
    st.markdown(f"**What to do next:** {next_step}")
    for note in summary["notes"]:
        st.markdown(f"⚠️ {note}")
