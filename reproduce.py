"""Fit CCSR on the frozen EuroSAT support sets and compare Table 1 values."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import ccsr

DATA = Path(__file__).parent / "data"


def verify(file, digest):
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Incorrect SHA-256 for {file.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/eurosat"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    spec = json.loads((DATA / "experiment.json").read_text(encoding="utf8"))
    verify(DATA / "support_query_features.npz", spec["fit_input_sha256"])
    params = spec["parameters"]
    scores = []
    with (
        threadpool_limits(limits=1),
        np.load(DATA / "support_query_features.npz", allow_pickle=False) as inputs,
    ):
        features, text = inputs["X"], inputs["T"]
        for split in spec["splits"]:
            tag = split["tag"]
            query = features[inputs[f"{tag}_query_ids"]]
            preds = []
            for case in split["cases"]:
                i = case["case"]
                x = features[inputs[f"{tag}_{i}_ids"]]
                observed_labels = inputs[f"{tag}_{i}_observed_labels"]
                state = ccsr.prepare(x, observed_labels, text)
                _, weights, _, steps, residual = ccsr.fit(state, params)
                if residual > 1e-8:
                    raise ValueError(f"Solver residual exceeds tolerance in {tag} case {i}")
                preds.append(ccsr.predict(ccsr.project(state, query), weights))
            np.save(args.out / f"{tag}.npy", preds, allow_pickle=False)
            print(tag, "all support configurations fitted", flush=True)

    # The query labels enter only here, after every prediction is on disk.
    verify(DATA / "query_labels.npz", spec["label_file_sha256"])
    with np.load(DATA / "query_labels.npz", allow_pickle=False) as truth:
        for split in spec["splits"]:
            tag = split["tag"]
            preds = np.load(args.out / f"{tag}.npy", allow_pickle=False)
            y = truth[tag]
            hist = np.bincount(y)
            for c, prediction in zip(split["cases"], preds, strict=True):
                value = float(100 * np.mean(np.bincount(y[y == prediction], minlength=len(hist)) / hist))
                if abs(value - c["expected_macro_accuracy"]) > 1e-10:
                    raise ValueError(f"{tag} case {c['case']} accuracy differs: {value}")
                scores.append(dict(split=tag, **c, accuracy=value))

    with (args.out / "accuracy.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    for row in spec["table_1"]:
        values = [s["accuracy"] for s in scores if s["noise"] == row["noise"] and s["rate"] == row["rate"]]
        accuracy = float(np.mean(values))
        if len(values) != 60 or f"{accuracy:.2f}" != row["paper"]:
            raise ValueError(f"Table 1 mismatch for {row}")
        print(row["noise"], row["rate"], f"{accuracy:.2f}", "PASS")
    print(f"PASS. Refit and verified {len(scores)} cases.")


if __name__ == "__main__":
    main()
