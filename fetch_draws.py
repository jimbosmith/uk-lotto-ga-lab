"""Fetch the latest 180 UK National Lottery (Lotto) draws from lottery.co.uk."""

import csv
import html as html_lib
import logging
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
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


def fetch_latest_draws(limit: int = 184, save_path: Path | None = DEFAULT_CSV) -> list[dict]:
    now_year = datetime.now(timezone.utc).year
    years = [now_year, now_year - 1, now_year - 2]
    by_date: dict[str, dict] = {}
    for year in years:
        url = f"https://www.lottery.co.uk/lotto/results/archive-{year}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        logger.info("Fetching %s (timeout %ds)", url, REQUEST_TIMEOUT)
        started = monotonic()
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                body = resp.read()
                logger.info("HTTP %s from %s, %d bytes in %.2fs",
                            resp.status, url, len(body), monotonic() - started)
        except Exception:
            logger.exception("Request failed for %s after %.2fs", url, monotonic() - started)
            continue

        try:
            page = body.decode("utf-8", errors="ignore")
            records = parse_archive_html(page)
            for rec in records:
                by_date[rec["draw_date"]] = rec
        except Exception:
            logger.exception("Failed to parse %s", url)
            continue
        if not records:
            logger.warning("No draws recognised in %s. Check the archive page format.", url)
        else:
            logger.info("Parsed %d draws for %d (%d unique dates so far)", len(records), year, len(by_date))
        if len(by_date) >= limit:
            break

    if not by_date:
        raise RuntimeError("Could not fetch any UK Lotto draws from lottery.co.uk")

    ordered = sorted(by_date.values(), key=lambda x: x["draw_date"], reverse=True)[:limit]
    if save_path is not None:
        fieldnames = list(ordered[0].keys())
        with save_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(ordered)
    return ordered


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    draws = fetch_latest_draws()
    print(f"Updated {DEFAULT_CSV.name}: {len(draws)} draws ({draws[-1]['draw_date']} to {draws[0]['draw_date']})")
