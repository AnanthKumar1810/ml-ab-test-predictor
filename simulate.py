"""
simulate.py
Runs 12 simulated A/B experiments and reports time-to-decision metrics.

Usage:
    python simulate.py --n_experiments 12 --seed 42
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from bayesian_ab import BayesianABPredictor, ExperimentArm, SequentialBayesianTest


def simulate_experiment(
    true_rate_a: float,
    true_rate_b: float,
    daily_traffic: int,
    max_days: int,
    seed: int,
    experiment_id: int,
) -> dict:
    """Simulate one A/B experiment day-by-day."""
    rng = np.random.default_rng(seed)
    test = SequentialBayesianTest()

    cum_impr_a = cum_conv_a = 0
    cum_impr_b = cum_conv_b = 0

    for day in range(1, max_days + 1):
        daily_a = daily_traffic // 2
        daily_b = daily_traffic - daily_a

        conv_a = int(rng.binomial(daily_a, true_rate_a))
        conv_b = int(rng.binomial(daily_b, true_rate_b))

        cum_impr_a += daily_a;  cum_conv_a += conv_a
        cum_impr_b += daily_b;  cum_conv_b += conv_b

        control   = ExperimentArm("control",   cum_impr_a, cum_conv_a)
        treatment = ExperimentArm("treatment", cum_impr_b, cum_conv_b)

        result = test.update(day, control, treatment)

        if result.confidence == "high":
            break

    summary = test.summary()
    summary["experiment_id"] = experiment_id
    summary["true_rate_a"] = true_rate_a
    summary["true_rate_b"] = true_rate_b
    summary["true_winner"] = "treatment" if true_rate_b > true_rate_a else "control"
    summary["correct_decision"] = summary["final_winner"] == summary["true_winner"]
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_experiments", type=int, default=12)
    p.add_argument("--daily_traffic", type=int, default=5_000)
    p.add_argument("--max_days", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f"\n🧪 Running {args.n_experiments} simulated A/B experiments")
    print(f"   Traffic/day: {args.daily_traffic:,}  |  Max days: {args.max_days}\n")

    results = []
    for i in range(1, args.n_experiments + 1):
        rate_a = float(rng.uniform(0.02, 0.15))
        lift = float(rng.choice([-0.15, -0.05, 0.0, 0.05, 0.10, 0.20]))
        rate_b = max(0.001, rate_a * (1 + lift))

        r = simulate_experiment(rate_a, rate_b, args.daily_traffic, args.max_days, i * 7, i)
        results.append(r)

        print(
            f"  Exp {i:>2} | rate_a={rate_a:.3f} rate_b={rate_b:.3f} | "
            f"decided day {r['decided_on_day']:>2}/{args.max_days} | "
            f"winner={r['final_winner']:<12} correct={r['correct_decision']}"
        )

    # Aggregate
    avg_days = np.mean([r["decided_on_day"] for r in results])
    avg_saved = np.mean([r["days_saved_vs_classical"] for r in results])
    accuracy = np.mean([r["correct_decision"] for r in results])

    print(f"\n{'='*60}")
    print(f"  Average decision day   : {avg_days:.1f} / {args.max_days}")
    print(f"  Avg runtime saved      : {avg_saved:.1f} days")
    print(f"  Decision accuracy      : {accuracy:.1%}")
    print(f"{'='*60}\n")

    os.makedirs("results", exist_ok=True)
    with open("results/simulation_results.json", "w") as f:
        json.dump({
            "experiments": results,
            "summary": {
                "avg_decision_day": avg_days,
                "avg_days_saved": avg_saved,
                "accuracy": accuracy,
                "n_experiments": args.n_experiments,
            }
        }, f, indent=2)
    print("Results saved → results/simulation_results.json")


if __name__ == "__main__":
    main()
