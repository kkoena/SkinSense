"""User study scoring (M10): System Usability Scale + trust.

Input CSV (one row per participant):
    participant,q1,q2,...,q10,trust
with q1..q10 the standard SUS answers (1-5) and trust (1-5).

    python scripts/sus_score.py docs/user_study_responses.csv
"""
import sys

import pandas as pd


def sus(row) -> float:
    odd = sum(row[f"q{i}"] - 1 for i in (1, 3, 5, 7, 9))
    even = sum(5 - row[f"q{i}"] for i in (2, 4, 6, 8, 10))
    return (odd + even) * 2.5


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1])
    df["sus"] = df.apply(sus, axis=1)
    print(df[["participant", "sus", "trust"]].to_string(index=False))
    print(f"\nMean SUS: {df['sus'].mean():.1f} (68 = average usability) | "
          f"Mean trust: {df['trust'].mean():.2f}/5 | n = {len(df)}")
