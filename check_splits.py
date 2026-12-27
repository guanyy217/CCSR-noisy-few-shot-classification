"""Recompute Table 4's Even, Skew, Rare and Common columns from grouped counts.

Run python check_splits.py from the public checkout. Standard library only.
"""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "checks" / "split_counts.csv"
METHODS = ("Per image", "Anchor only", "Independent", "Margins", "Complete", "Equal", "CCSR")
CLASSES = {"EuroSAT": 10, "NWPU": 45, "PatternNet": 38, "RSSCN7": 7, "RSI-CB256": 35}
COLUMNS = ("even", "skew", "rare", "common")
CONDITIONS = tuple(product(CLASSES, ("uniform", "text"), (20, 40)))


def collect(rows):
    out = {}
    for row in rows:
        key = row["dataset"], row["flips"], int(row["percent"])
        method = row["method"]
        if key not in CONDITIONS or method not in METHODS or (key, method) in out:
            raise ValueError(f"Unexpected or duplicate row: {key}, {method}")
        classes = CLASSES[key[0]]
        draws = int(row["draws"])
        if draws != (10 if key[0] == "RSI-CB256" else 20):
            raise ValueError(f"Unexpected draw count: {key}")
        values, hits = {}, {}
        for col in COLUMNS:
            good, n = int(row[col + "_correct"]), int(row[col + "_n"])
            size = classes if col in ("even", "skew") else classes // 2
            if not 0 <= good <= n or n != draws * 2 * 100 * size:
                raise ValueError(f"Invalid counts: {key}, {method}, {col}")
            values[col] = 100 * Fraction(good, n)
            hits[col] = good
        other = hits["skew"] - hits["rare"] - hits["common"]
        if not 0 <= other <= draws * 2 * 100 * (classes % 2):
            raise ValueError(f"Inconsistent group counts: {key}, {method}")
        out[key, method] = values
    if len(out) != len(CONDITIONS) * len(METHODS):
        raise ValueError("Incomplete data")
    return out


def mean(seq):
    seq = list(seq)
    return sum(seq) / len(seq)


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        rows = collect(csv.DictReader(f))
    print("Table 4. Each dataset has four equally weighted settings.")
    print("Method         Even    Skew    Rare  Common")
    for method in METHODS:
        # Within a setting, all halves and draws have equal denominators.
        values = [mean(rows[k, method][col] for k in CONDITIONS) for col in COLUMNS]
        print(f"{method:12s}" + "".join(f"{float(v):8.2f}" for v in values))
    print("\nCCSR minus control, in percentage points. Signs count settings, not independent tests.")
    for ref in ("Equal", "Margins", "Complete"):
        for col in COLUMNS:
            gaps = [rows[k, "CCSR"][col] - rows[k, ref][col] for k in CONDITIONS]
            tally = [sum(op(g) for g in gaps) for op in (lambda g: g > 0, lambda g: g == 0, lambda g: g < 0)]
            print(f"{ref:9s} {col:7s} {float(mean(gaps)):+8.4f}    "
                  f"higher/tied/lower {tally[0]}/{tally[1]}/{tally[2]}")


if __name__ == "__main__":
    main()
