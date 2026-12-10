"""UK National Lottery (Lotto) 7-to-8 Draw Rolling Backtester & Predictor.

Takes each rolling window of 7 consecutive draws, generates a 6-number prediction
for the 8th draw using several candidate algorithms, scores every prediction
against the actual 8th draw across all available windows, and produces a
prediction for the next draw from the latest 7 draws.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

BALL_POOL = list(range(1, 60))


def load_draws_chronological(csv_path: Path) -> list[dict]:
    """Load draws in oldest-to-newest chronological order."""
    draws = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            draws.append(
                {
                    "draw_date": row["draw_date"],
                    "balls": sorted(int(row[f"ball_{i}"]) for i in range(1, 7)),
                    "bonus": int(row["bonus_ball"]),
                }
            )
    draws.sort(key=lambda d: d["draw_date"])
    return draws


# --- Candidate 7-draw -> 8th-draw algorithms ---


def algo_hot_frequency(window: list[dict]) -> list[int]:
    """Pick the 6 most frequent balls in the 7-draw window (tie-break by recency)."""
    freq = Counter()
    last_pos = {}
    for idx, d in enumerate(window):
        for b in d["balls"]:
            freq[b] += 1
            last_pos[b] = idx
    ranked = sorted(
        BALL_POOL,
        key=lambda b: (-freq[b], -last_pos.get(b, -1), b),
    )
    return sorted(ranked[:6])


def algo_recency_weighted(window: list[dict]) -> list[int]:
    """Weight each draw in the 7-draw window linearly (1..7) and pick top 6."""
    scores = Counter()
    for idx, d in enumerate(window, start=1):
        for b in d["balls"]:
            scores[b] += idx
        scores[d["bonus"]] += idx * 0.5
    ranked = sorted(BALL_POOL, key=lambda b: (-scores[b], b))
    return sorted(ranked[:6])


def algo_overdue_cold(window: list[dict]) -> list[int]:
    """Pick 6 balls absent from the 7-draw window, preferring numbers near the window's median."""
    seen = {b for d in window for b in d["balls"]}
    unseen = [b for b in BALL_POOL if b not in seen]
    avg_ball = sum(b for d in window for b in d["balls"]) / (len(window) * 6)
    unseen.sort(key=lambda b: (abs(b - avg_ball), b))
    return sorted(unseen[:6])


def algo_delta_drift(window: list[dict]) -> list[int]:
    """Estimate each sorted ball slot (1..6) using the 7-draw mean, snapping to unique balls."""
    chosen = []
    for pos in range(6):
        mean_val = round(sum(d["balls"][pos] for d in window) / len(window))
        candidate = max(1, min(59, mean_val))
        offset = 0
        while candidate in chosen:
            offset += 1
            for try_val in (candidate + offset, candidate - offset):
                if 1 <= try_val <= 59 and try_val not in chosen:
                    candidate = try_val
                    break
        chosen.append(candidate)
    return sorted(chosen)


def algo_random_baseline(window: list[dict], rng: random.Random) -> list[int]:
    """Uniform random 6-ball baseline for comparison."""
    return sorted(rng.sample(BALL_POOL, 6))


def evaluate_algorithms(draws: list[dict], window_size: int = 7, seed: int = 42) -> dict:
    rng = random.Random(seed)
    algorithms = {
        "hot_frequency": algo_hot_frequency,
        "recency_weighted": algo_recency_weighted,
        "overdue_cold": algo_overdue_cold,
        "delta_drift": algo_delta_drift,
        "random_baseline": lambda w: algo_random_baseline(w, rng),
    }

    total_tests = len(draws) - window_size
    results = {}

    for name, fn in algorithms.items():
        match_hist = Counter()
        total_matches = 0
        best_hit = {"matches": -1, "draw_date": None, "predicted": [], "actual": []}

        for i in range(window_size, len(draws)):
            window = draws[i - window_size : i]
            target = draws[i]
            pred = fn(window)
            hits = len(set(pred) & set(target["balls"]))
            match_hist[hits] += 1
            total_matches += hits
            if hits > best_hit["matches"]:
                best_hit = {
                    "matches": hits,
                    "draw_date": target["draw_date"],
                    "predicted": pred,
                    "actual": target["balls"],
                }

        results[name] = {
            "tests": total_tests,
            "avg_matches": round(total_matches / total_tests, 4),
            "exact_6_wins": match_hist[6],
            "prize_3plus_hits": sum(match_hist[k] for k in range(3, 7)),
            "match_distribution": {str(k): match_hist[k] for k in range(7)},
            "best_hit": best_hit,
        }

    # Predict next (upcoming 8th) draw from the latest 7 draws
    latest_7 = draws[-window_size:]
    next_predictions = {}
    for name, fn in algorithms.items():
        if name == "random_baseline":
            continue
        next_predictions[name] = fn(latest_7)

    return {
        "window_size": window_size,
        "total_draws": len(draws),
        "total_rolling_tests": total_tests,
        "theoretical_random_avg_matches": round(6 * 6 / 59, 4),
        "latest_7_window": {
            "oldest": latest_7[0]["draw_date"],
            "newest": latest_7[-1]["draw_date"],
        },
        "backtest_results": results,
        "next_draw_predictions": next_predictions,
    }


def print_summary(report: dict) -> None:
    print(
        f"=== UK Lotto 7-to-8 Rolling Backtest "
        f"({report['total_rolling_tests']} test windows from {report['total_draws']} draws) ==="
    )
    print(f"Theoretical random average matches: {report['theoretical_random_avg_matches']} / 6\n")
    print(f"{'Algorithm':<20} {'Avg Hits':>9} {'3+ Hits':>8} {'6/6 Wins':>9} {'Best':>6}")
    print("-" * 56)
    for name, stats in report["backtest_results"].items():
        print(
            f"{name:<20} {stats['avg_matches']:>9.4f} {stats['prize_3plus_hits']:>8d} "
            f"{stats['exact_6_wins']:>9d} {stats['best_hit']['matches']:>4d}/6"
        )

    print(
        f"\nNext-draw predictions from latest 7 draws "
        f"({report['latest_7_window']['oldest']} to {report['latest_7_window']['newest']}):"
    )
    for name, nums in report["next_draw_predictions"].items():
        print(f"  {name:<20}: {nums}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest 7-to-8 UK Lotto prediction algorithms.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).parent / "uk_lotto_last_180_draws.csv",
    )
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "lotto_7to8_backtest.json",
    )
    args = parser.parse_args()

    draws = load_draws_chronological(args.csv)
    report = evaluate_algorithms(draws, window_size=args.window)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"\nSaved full results to: {args.out}")


if __name__ == "__main__":
    main()
