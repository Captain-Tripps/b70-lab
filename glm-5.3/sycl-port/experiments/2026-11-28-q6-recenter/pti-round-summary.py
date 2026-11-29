"""Summarize decode traces by PCI address and by captured round."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def family(kind, name):
    if kind != "K":
        return "copy" if kind == "C" else "other-command"
    known = (
        ("glm_wq_spin", "wait-spin"), ("glmf2mvE", "dense-matvec"),
        ("mvc_launchILi14", "dense-matvec-multi-q6"), ("mvc_launchILi8", "dense-matvec-multi-q8"),
        ("mvc_launch", "dense-matvec-multi"), ("moe_gate_up", "expert-gate-up"),
        ("moe_down", "expert-down"), ("moe_route", "expert-route"),
        ("dsa_score", "index-score"), ("dsa_select", "index-select"),
        ("mla_split", "attention"), ("glmf3mlaE", "attention"),
        ("glmf2hcE", "hc"), ("kda_", "kda"),
    )
    return next((group for needle, group in known if needle in name), "other-kernel")


def covered(intervals):
    total = 0
    end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(path):
    with Path(str(path) + ".rounds.csv").open(newline="") as markers:
        rounds = [tuple(map(int, row)) for row in csv.reader(markers)]
    if len(rounds) < 2 or any(a[0] + 1 != b[0] or a[1] >= b[1] for a, b in zip(rounds, rounds[1:])):
        raise ValueError(f"Invalid round markers for {path}")
    by_round = defaultdict(list)
    outside = invalid = crossing = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            start, stop = int(row["start_ns"]), int(row["end_ns"])
            if start <= 0 or stop <= start:
                invalid += 1
                continue
            group = family(row["kind"], row["name"])
            if stop <= rounds[0][1] or start >= rounds[-1][1]:
                outside += 1
                continue
            if any(start < marker < stop for _, marker, _ in rounds):
                crossing += 1
            for (index, begin, _), (_, end, accepted) in zip(rounds, rounds[1:]):
                low, high = max(start, begin), min(stop, end)
                if low < high:
                    counted_bytes = int(row["bytes"] or 0) if group == "copy" and low == start and high == stop else 0
                    by_round[index, row["pci"]].append((low, high, group, row["name"], counted_bytes))

    per_round = []
    for (index, pci), records in sorted(by_round.items()):
        (_, begin, _), (_, end, accepted) = rounds[index - rounds[0][0]:index - rounds[0][0] + 2]
        groups = Counter()
        other = Counter()
        compute, wait, copies = [], [], []
        for start, stop, group, name, _ in records:
            groups[group] += stop - start
            if group == "other-kernel":
                other[name] += stop - start
            if group == "wait-spin":
                wait.append((start, stop))
            elif group == "copy":
                copies.append((start, stop))
            elif group != "other-command":
                compute.append((start, stop))
        per_round.append({
            "round": index, "pci": pci, "wall_ms": (end - begin) / 1e6, "accepted_drafts": accepted,
            "compute_union_ms": covered(compute) / 1e6,
            "spin_union_ms": covered(wait) / 1e6,
            "copy_union_ms": covered(copies) / 1e6,
            "nonspin_union_ms": covered(compute + copies) / 1e6,
            "contained_copy_bytes": sum(row[4] for row in records),
            "family_sum_ms": {name: duration / 1e6 for name, duration in groups.most_common()},
            "other_kernels_ms": {name: duration / 1e6 for name, duration in other.most_common(10)},
        })

    return {"trace": path.name, "invalid_rows": invalid, "outside_rows": outside,
            "boundary_crossing_rows": crossing, "per_round": per_round}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.trace], indent=2))


if __name__ == "__main__":
    main()
