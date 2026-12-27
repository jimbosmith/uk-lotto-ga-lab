"""Fetch UK Lotto draws with validated archive fallbacks."""

import csv
import html as html_lib
import logging
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

logger = logging.getLogger(__name__)
REQUEST_TIMEOUT = 12
DEFAULT_CSV = Path(__file__).parent / "uk_lotto_last_180_draws.csv"


def parse_archive_html(page: str) -> list[dict]:
    records = []
    rows = [r for r in re.findall(r"<tr[^>]*>.*?</tr>", page, re.S) if "/lotto/results-" in r]
    for r in rows:
        m_date = re.search(r"/lotto/results-(\d{2}-\d{2}-\d{4})", r)
        if not m_date:
            continue
        dt = datetime.strptime(m_date.group(1), "%d-%m-%Y").strftime("%Y-%m-%d")

        r1_balls = re.findall(r'class="[^"]*lotto-ball-round-1[^"]*">(\d+)<', r)
        r1_bonus = re.findall(r'class="[^"]*lotto-bonus-ball-round-1[^"]*">(\d+)<', r)
        r2_balls = re.findall(r'class="[^"]*lotto-ball-round-2[^"]*">(\d+)<', r)
        r2_bonus = re.findall(r'class="[^"]*lotto-bonus-ball-round-2[^"]*">(\d+)<', r)

        if not r1_balls:
            r1_balls = re.findall(r'class="[^"]*lotto-ball"[^>]*>(\d+)<', r)
            r1_bonus = re.findall(r'class="[^"]*lotto-bonus-ball"[^>]*>(\d+)<', r)

        if len(r1_balls) != 6 or len(r1_bonus) != 1:
            continue

        m_jp = re.search(r"&pound;([\d,]+)", r)
        jackpot = "£" + m_jp.group(1) if m_jp else ""

        tds = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        outcome = ""
        if tds:
            txt = re.sub(r"<[^>]+>", " ", html_lib.unescape(tds[-1]))
            txt = re.sub(r"\s+", " ", txt).strip()
            if "Rolldown" in txt or "Rolled Down" in txt:
                outcome = "Rolldown"
            elif "Rolled" in txt:
                outcome = "Rolled"
            elif "Won" in txt:
                outcome = "Won"
            else:
                outcome = txt.replace(jackpot, "").strip()

        records.append(
            {
                "draw_date": dt,
                "ball_1": r1_balls[0],
                "ball_2": r1_balls[1],
                "ball_3": r1_balls[2],
                "ball_4": r1_balls[3],
                "ball_5": r1_balls[4],
                "ball_6": r1_balls[5],
                "bonus_ball": r1_bonus[0],
                "r2_ball_1": r2_balls[0] if len(r2_balls) == 6 else "",
                "r2_ball_2": r2_balls[1] if len(r2_balls) == 6 else "",
                "r2_ball_3": r2_balls[2] if len(r2_balls) == 6 else "",
                "r2_ball_4": r2_balls[3] if len(r2_balls) == 6 else "",
                "r2_ball_5": r2_balls[4] if len(r2_balls) == 6 else "",
                "r2_ball_6": r2_balls[5] if len(r2_balls) == 6 else "",
                "r2_bonus_ball": r2_bonus[0] if len(r2_bonus) == 1 else "",
                "jackpot_gbp": jackpot,
                "outcome": outcome,
            }
        )
    return records


ROUND_KEYS = [f"ball_{n}" for n in range(1, 7)] + ["bonus_ball"]
BALL_KEYS = ROUND_KEYS + ["r2_" + key for key in ROUND_KEYS]
FIELDS = ["draw_date", *BALL_KEYS, "jackpot_gbp", "outcome"]
TWO_ROUNDS_FROM = "2026-06-10"


def page_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", page)
    return " ".join(html_lib.unescape(re.sub(r"<[^>]*>", " ", page)).split())


def parse_backup(page: str) -> list[dict]:
    """Read Lotto.net annual and LotteryUK recent archives in displayed order."""
    text = page_text(page)
    # Lotto.net: Saturday December 26th 2026. LotteryUK: Sat, 26 Dec 2026.
    dates = list(re.finditer(
        r"\b(?:Wednesday|Saturday) ([A-Za-z]+) (\d{1,2})\s*(?:st|nd|rd|th)? (\d{4})\b"
        r"|\b(?:Wed|Sat), (\d{1,2}) ([A-Za-z]{3}) (\d{4})\b", text))
    records = []
    for i, match in enumerate(dates):
        month, day, year, d, m, y = match.groups()
        date_text = f"{day or d} {(month or m)[:3]} {year or y}"
        date = datetime.strptime(date_text, "%d %b %Y").date().isoformat()
        block = text[match.end():dates[i + 1].start() if i + 1 < len(dates) else None]
        block = re.split(r"Prize Breakdown|\bCheck\b", block, maxsplit=1, flags=re.I)[0]
        jackpot = re.search(r"£\s*([\d,]+)", block)
        outcome = ""
        if "Rolldown" in block:
            outcome = "Rolldown"
        elif "Rollover" in block:
            outcome = "Rolled"
        elif "Jackpot Won" in block:
            outcome = "Won"

        # Keep each bonus ball last. Never mix the two rounds or use jackpot digits.
        parts = re.split(r"\bRound\s*[12]\b\s*:?", block, flags=re.I)
        if date >= TWO_ROUNDS_FROM:
            if len(parts) != 3:
                continue
            rounds = parts[1:]
        else:
            rounds = [re.sub(r"£\s*[\d,]+", "", parts[-1])]
        balls = []
        for group in rounds:
            group = re.sub(r"Main number|Bonus Ball", " ", group, flags=re.I)
            group = re.split(r"\bBonus\b", group, maxsplit=1, flags=re.I)[0]
            values = re.findall(r"\b\d+\b", group)
            if len(values) != 7:
                break
            balls.extend(str(int(n)) for n in values)
        if len(balls) != 7 * len(rounds):
            continue
        row = dict.fromkeys(FIELDS, "")
        row.update(zip(BALL_KEYS, balls))
        row.update(draw_date=date, jackpot_gbp="£" + jackpot[1] if jackpot else "", outcome=outcome)
        records.append(row)
    return records


def valid_draw(row: dict) -> bool:
    try:
        for prefix in ("", "r2_"):
            values = [row[prefix + key] for key in ROUND_KEYS]
            if prefix and row["draw_date"] < TWO_ROUNDS_FROM and not any(values):
                continue
            if not all(v and v.isdecimal() and 1 <= int(v) <= 59 for v in values):
                return False
            if len(set(map(int, values))) != 7:
                return False
        return True
    except (KeyError, ValueError):
        return False


def request_page(url):
    logger.info("Fetching %s (timeout %ds)", url, REQUEST_TIMEOUT)
    started = monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            body = resp.read()
            logger.info("HTTP %s from %s, %d bytes in %.2fs",
                        resp.status, url, len(body), monotonic() - started)
    except Exception:
        logger.exception("Request failed for %s after %.2fs", url, monotonic() - started)
        return ""
    return body.decode("utf-8", errors="replace")


def fill_prizes(row):
    """The LotteryUK archive lists balls only. Read prizes on the dated page."""
    date = row["draw_date"]
    page = request_page(f"https://lotteryuk.co.uk/lotto-results/{date}/")
    if not page:
        return
    text = page_text(page)
    stamp = datetime.strptime(date, "%Y-%m-%d").strftime("%a, %d %b %Y").replace(", 0", ", ")
    if stamp not in text and date not in text:
        logger.warning("Could not verify prize page date for %s", date)
        return
    amounts = re.findall(r"Draw jackpot:\s*£\s*([\d,]+)", text, re.I)
    winners = re.findall(r"Match 6\s+£[\d,.]+\s+([\d,]+)\s+£", text, re.I)
    if len(amounts) != 2 or len(winners) != 2:
        logger.warning("Incomplete prize breakdown for %s", date)
        return
    # The reported jackpot can differ slightly between rounds due to rounding.
    winning = [i for i, count in enumerate(winners) if int(count.replace(",", ""))]
    if not row["jackpot_gbp"]:
        row["jackpot_gbp"] = "£" + amounts[winning[0] if winning else 0]
    if winning:
        row["outcome"] = "Won"
    elif re.search(r"Match 2\s+£5(?:\.00)?\s", text, re.I):
        row["outcome"] = "Roll Down"
    elif re.search(r"Match 2\s+£1(?:\.00)?\s", text, re.I):
        row["outcome"] = "Rolled"
    logger.info("Prize details for %s: %s %s", date, row["jackpot_gbp"], row["outcome"])


def download(url, parser):
    page = request_page(url)
    if not page:
        return {}
    try:
        records = parser(page)
        draws = {r["draw_date"]: r for r in records if valid_draw(r)}
    except Exception:
        logger.exception("Failed to parse %s", url)
        return {}
    if draws:
        logger.info("Parsed %d valid draws from %s, latest %s", len(draws), url, max(draws))
    else:
        logger.warning("No valid draws recognised in %s", url)
    return draws


def fetch_latest_draws(limit: int = 184, save_path: Path | None = DEFAULT_CSV) -> list[dict]:
    if limit < 1:
        raise ValueError("limit must be positive")
    today = datetime.now(timezone.utc).date()
    # Expect all completed Wednesday/Saturday draws. Include today's if published.
    days = []
    day = today
    while len(days) < limit:
        day -= timedelta(days=1)
        if day.weekday() in (2, 5):
            days.append(day.isoformat())

    cached = {}
    if save_path is not None and save_path.exists():
        with save_path.open(newline="", encoding="utf-8-sig") as f:
            cached = {r["draw_date"]: r for r in csv.DictReader(f) if valid_draw(r)}
    by_date = cached.copy()
    fresh = set()
    today_key = today.isoformat()
    sources = [
        ("https://www.lottery.co.uk/lotto/results/archive-{year}", parse_archive_html),
        ("https://lotteryuk.co.uk/lotto-results/archive/", parse_backup),
        ("https://www.lotto.net/uk-lotto/results/{year}", parse_backup),
    ]
    for template, parser in sources:
        # Recheck the latest draw even when the CSV is current.
        years = {d[:4] for d in days if d not in by_date} | {days[0][:4]}
        if today.weekday() in (2, 5):
            years.add(today_key[:4])
        urls = [template.format(year=y) for y in sorted(years, reverse=True)]
        for url in dict.fromkeys(urls):
            draws = download(url, parser)
            if not draws:
                break
            for date, row in draws.items():
                if date in by_date and any(row[k] != by_date[date][k] for k in BALL_KEYS):
                    raise RuntimeError(f"Conflicting results for {date} from {url}. CSV unchanged.")
                if date not in by_date or (not by_date[date]["jackpot_gbp"] and row["jackpot_gbp"]):
                    by_date[date] = row
                fresh.add(date)
        if today.weekday() in (2, 5) and today_key in by_date and today_key != days[0]:
            days = [today_key, *days[:-1]]
        missing = [d for d in days if d not in by_date]
        if not missing and days[0] in fresh:
            break
        logger.warning("Archive insufficient: %d missing dates, latest required %s", len(missing), days[0])
    else:
        raise RuntimeError(f"Could not verify {limit} draws through {days[0]}. Existing CSV unchanged.")

    ordered = [by_date[d] for d in days]
    logger.info("Verified %d draws, %d new dates", len(ordered), len(set(days) - cached.keys()))
    for i, row in enumerate(ordered[:15]):
        # Some archive pages omit the outcome even when the jackpot is listed.
        if row["draw_date"] >= TWO_ROUNDS_FROM and (
            not row["jackpot_gbp"] or (not row["outcome"] and (i < 2 or row["draw_date"] not in cached))
        ):
            fill_prizes(row)
    if save_path is not None:
        with NamedTemporaryFile("w", dir=save_path.parent, newline="", encoding="utf-8",
                                delete=False) as f:
            tmp = Path(f.name)
            try:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(ordered)
                f.close()
                tmp.replace(save_path)
            finally:
                tmp.unlink(missing_ok=True)
    return ordered


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    draws = fetch_latest_draws()
    print(f"Updated {DEFAULT_CSV.name}: {len(draws)} draws ({draws[-1]['draw_date']} to {draws[0]['draw_date']})")
