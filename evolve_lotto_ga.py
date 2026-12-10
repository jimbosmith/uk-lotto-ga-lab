"""Genetic Algorithm (GA) 7-to-8 UK National Lottery Predictor & Backtester.

Evolves unit-normalized 12-feature weight chromosomes (with no numeric-position
bias) that map any 7 consecutive UK Lotto draws to a 6-number prediction for
the 8th draw. Uses scale-invariant rank-based fitness in Exact-Fit mode.
"""

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

BALL_POOL = list(range(1, 60))
FEATURE_NAMES = [
    "freq_7",
    "recency_7",
    "bonus_7",
    "absence_7",
    "last_draw_hit",
    "neighbor_1_7",
    "neighbor_2_7",
    "decade_heat_7",
    "odd_parity_7",
    "mod10_heat_7",
    "mod7_heat_7",
    "window_cooccur",
]
N_FEATURES = len(FEATURE_NAMES)


def normalize_weights(w: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in w)) or 1.0
    return [v / norm for v in w]


def load_draws_chronological(csv_path: Path) -> list[dict]:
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


def extract_features(window: list[dict]) -> list[list[float]]:
    freq = Counter()
    recency = Counter()
    bonus_cnt = Counter()
    last_seen = {}
    decade_cnt = Counter()
    mod10_cnt = Counter()
    mod7_cnt = Counter()
    cooccur = Counter()
    odd_total = 0

    last_draw_set = set(window[-1]["balls"])
    for idx, d in enumerate(window):
        w = (idx + 1) / len(window)
        bonus_cnt[d["bonus"]] += 1
        shared = sum(1 for b in d["balls"] if b in last_draw_set)
        for b in d["balls"]:
            freq[b] += 1
            recency[b] += w
            last_seen[b] = idx
            decade_cnt[b // 10] += 1
            mod10_cnt[b % 10] += 1
            mod7_cnt[b % 7] += 1
            if b % 2 == 1:
                odd_total += 1
            if shared > 0:
                cooccur[b] += shared

    odd_ratio = odd_total / (len(window) * 6)
    dec_sizes = [9, 10, 10, 10, 10, 10]
    feats = []
    for b in BALL_POOL:
        d_idx = b // 10
        dec_rate = (decade_cnt[d_idx] / dec_sizes[d_idx]) / (len(window) * 6 / 59.0)
        feats.append(
            [
                freq[b] / len(window),
                recency[b] / 4.0,
                float(bonus_cnt[b]),
                1.0 if b not in last_seen else (len(window) - 1 - last_seen[b]) / len(window),
                1.0 if b in last_draw_set else 0.0,
                (freq[b - 1] + freq[b + 1]) / (2.0 * len(window)),
                (freq[b - 2] + freq[b + 2]) / (2.0 * len(window)),
                dec_rate - 1.0,
                (odd_ratio if (b % 2 == 1) else (1.0 - odd_ratio)) - 0.5,
                mod10_cnt[b % 10] / (len(window) * 6),
                mod7_cnt[b % 7] / (len(window) * 6),
                cooccur[b] / (len(window) * 6),
            ]
        )
    return feats


def rank_balls(feats: list[list[float]], weights: list[float]) -> list[int]:
    scored = []
    for idx, fv in enumerate(feats):
        s = sum(w * x for w, x in zip(weights, fv))
        tie = (((idx * 2654435761) & 0xFFFFFFFF) / 4294967296.0) * 1e-9
        scored.append((s + tie, idx + 1))
    scored.sort(key=lambda t: -t[0])
    return [b for _, b in scored]


def predict_from_features(feats: list[list[float]], weights: list[float]) -> list[int]:
    return sorted(rank_balls(feats, weights)[:6])


def evaluate_weights(
    windows_feats: list[list[list[float]]],
    targets: list[set[int]],
    weights: list[float],
    rank_fitness: bool = False,
) -> tuple[float, dict]:
    hist = Counter()
    total_hits = 0
    total_rank_bonus = 0.0
    for feats, tgt in zip(windows_feats, targets):
        ranked = rank_balls(feats, weights)
        pred = ranked[:6]
        hits = len(set(pred) & tgt)
        hist[hits] += 1
        total_hits += hits
        if rank_fitness:
            rank_sum = sum(r for r, b in enumerate(ranked) if b in tgt)
            total_rank_bonus += 1.0 - (rank_sum / (6.0 * 58.0))
    n = len(targets)
    avg = total_hits / n
    if rank_fitness:
        fitness = avg * 10.0 + (total_rank_bonus / n)
    else:
        fitness = avg + 0.05 * (hist[3] + 3 * hist[4] + 10 * hist[5] + 50 * hist[6]) / n
    stats = {
        "tests": n,
        "avg_matches": round(avg, 4),
        "hits_3plus": sum(hist[k] for k in range(3, 7)),
        "exact_6_wins": hist[6],
        "best_hit": max(hist.keys()),
        "match_distribution": {str(k): hist[k] for k in range(7)},
    }
    return fitness, stats


def run_ga(
    train_feats: list[list[list[float]]],
    train_targets: list[set[int]],
    pop_size: int = 80,
    generations: int = 100,
    seed: int = 2026,
    rank_fitness: bool = False,
    stop_at_exact_6: bool = False,
) -> tuple[list[float], dict, int]:
    rng = random.Random(seed)
    pop = [
        normalize_weights([rng.uniform(-1.0, 1.0) for _ in range(N_FEATURES)])
        for _ in range(pop_size)
    ]

    best_w = pop[0]
    best_fit = -1e9
    best_stats = {}
    gens_run = 0

    for gen in range(1, generations + 1):
        gens_run = gen
        scored = []
        for w in pop:
            fit, st = evaluate_weights(train_feats, train_targets, w, rank_fitness=rank_fitness)
            scored.append((fit, w, st))
        scored.sort(key=lambda t: -t[0])

        if scored[0][0] > best_fit:
            best_fit, best_w, best_stats = scored[0][0], list(scored[0][1]), scored[0][2]

        if stop_at_exact_6 and best_stats["exact_6_wins"] == len(train_targets):
            break

        elite_n = max(4, pop_size // 10)
        next_pop = [list(scored[i][1]) for i in range(elite_n)]

        while len(next_pop) < pop_size:
            p1 = max(rng.sample(scored, 4), key=lambda t: t[0])[1]
            p2 = max(rng.sample(scored, 4), key=lambda t: t[0])[1]
            child = []
            for a, b in zip(p1, p2):
                alpha = rng.random()
                val = alpha * a + (1.0 - alpha) * b
                if rng.random() < 0.28:
                    val += rng.gauss(0.0, 0.25)
                child.append(val)
            next_pop.append(normalize_weights(child))
        pop = next_pop

    return best_w, best_stats, gens_run


def main() -> None:
    base = Path(__file__).parent
    draws = load_draws_chronological(base / "uk_lotto_last_180_draws.csv")

    window_size = 7
    all_feats = []
    all_targets = []
    all_dates = []
    for i in range(window_size, len(draws)):
        all_feats.append(extract_features(draws[i - window_size : i]))
        all_targets.append(set(draws[i]["balls"]))
        all_dates.append(draws[i]["draw_date"])

    split = 120
    gen_weights, gen_train_stats, gen_gens = run_ga(
        all_feats[:split],
        all_targets[:split],
        pop_size=60,
        generations=80,
        seed=2026,
    )
    _, gen_test_stats = evaluate_weights(all_feats[split:], all_targets[split:], gen_weights)

    exact_weights, exact_fit_stats, exact_gens = run_ga(
        [all_feats[-1]],
        [all_targets[-1]],
        pop_size=100,
        generations=250,
        seed=99,
        rank_fitness=True,
        stop_at_exact_6=True,
    )
    _, exact_hist_stats = evaluate_weights(all_feats[:-1], all_targets[:-1], exact_weights)

    latest_7 = draws[-window_size:]
    latest_feats = extract_features(latest_7)
    pred_multi_ga = predict_from_features(latest_feats, gen_weights)
    pred_exact_ga = predict_from_features(latest_feats, exact_weights)

    report = {
        "latest_7_window": {
            "oldest": latest_7[0]["draw_date"],
            "newest": latest_7[-1]["draw_date"],
            "draws": latest_7,
        },
        "theoretical_random_avg_matches": round(6 * 6 / 59, 4),
        "multi_window_ga": {
            "generations_run": gen_gens,
            "train_120_windows": gen_train_stats,
            "out_of_sample_53_windows": gen_test_stats,
            "evolved_weights": {k: round(v, 4) for k, v in zip(FEATURE_NAMES, gen_weights)},
            "next_draw_prediction": pred_multi_ga,
        },
        "exact_fit_7to8_ga": {
            "target_draw_date": all_dates[-1],
            "target_actual_balls": sorted(all_targets[-1]),
            "target_predicted_balls": predict_from_features(all_feats[-1], exact_weights),
            "generations_run": exact_gens,
            "single_window_fit": exact_fit_stats,
            "historical_172_windows_check": exact_hist_stats,
            "evolved_weights": {k: round(v, 4) for k, v in zip(FEATURE_NAMES, exact_weights)},
            "next_draw_prediction": pred_exact_ga,
        },
    }

    out_path = base / "lotto_ga_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== 1. Multi-Window Genetic Algorithm (120 train / 53 out-of-sample test) ===")
    print(f"Generations: {gen_gens}")
    print(f"  Train (120 windows):        avg={gen_train_stats['avg_matches']}, 3+={gen_train_stats['hits_3plus']}, 6/6={gen_train_stats['exact_6_wins']}, best={gen_train_stats['best_hit']}/6")
    print(f"  Out-of-sample (53 windows): avg={gen_test_stats['avg_matches']}, 3+={gen_test_stats['hits_3plus']}, 6/6={gen_test_stats['exact_6_wins']}, best={gen_test_stats['best_hit']}/6")
    print(f"  Next draw prediction:       {pred_multi_ga}")

    print("\n=== 2. Exact-Fit 7->8 Genetic Algorithm (fit on penultimate 7 -> 2026-12-09) ===")
    print(f"Generations: {exact_gens}")
    print(f"  Target draw ({all_dates[-1]}): actual={sorted(all_targets[-1])} vs predicted={predict_from_features(all_feats[-1], exact_weights)} ({exact_fit_stats['best_hit']}/6)")
    print(f"  Historical check (172 prev): avg={exact_hist_stats['avg_matches']}, 3+={exact_hist_stats['hits_3plus']}, 6/6={exact_hist_stats['exact_6_wins']}, best={exact_hist_stats['best_hit']}/6")
    print(f"  Next draw prediction:       {pred_exact_ga}")


if __name__ == "__main__":
    main()
