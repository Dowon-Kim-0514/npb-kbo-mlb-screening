"""Run the screening logic on synthetic candidates.

    python demo.py            prints the top of a synthetic board
    python demo.py --n 200    uses more synthetic candidates

All players and values are invented. See screening/synthetic.py.
"""

from __future__ import annotations

import argparse

from screening import rank_board, review_status, screen_score
from screening.synthetic import make_synthetic_candidates


def build_demo_board(n: int = 60, seed: int = 7):
    frame = make_synthetic_candidates(n=n, seed=seed)
    frame["score"] = screen_score(
        frame["domestic"], frame["trait"], frame["league"], frame["age_factor"], frame["evidence"]
    )
    board = rank_board(frame)
    board["status"] = [
        review_status(
            r.age, r.evidence_seasons, r.source_tier_percentile, r.trait_gate,
            r.farm_primary_proxy, r.sample_reliability_score, r.evidence, r.score,
        )
        for r in board.itertuples()
    ]
    return board


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=60, help="number of synthetic candidates")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--top", type=int, default=10, help="rows to print")
    args = parser.parse_args()

    board = build_demo_board(args.n, args.seed)
    cols = ["rank", "name", "league", "age", "domestic", "trait", "score", "status"]
    print(f"Synthetic board: {len(board)} invented candidates (seed {args.seed})\n")
    print(board[cols].head(args.top).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\nReview status counts:")
    print(board["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
