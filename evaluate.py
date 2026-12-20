"""Replay matched comparisons using only Python's standard library."""
import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def win(high, low):
    return float(high > low) + 0.5 * (high == low)


def interval(groups, draws=4000, seed=921):
    """Resample complete episodes/articles and reweight by pair count."""
    rng = random.Random(seed)
    values = [(sum(group), len(group)) for group in groups]
    samples = []
    for _ in range(draws):
        boot = rng.choices(values, k=len(values))
        samples.append(sum(s for s, _ in boot) / sum(n for _, n in boot))
    samples.sort()
    return samples[int(draws * .025)], samples[math.ceil(draws * .975) - 1]


def summarize(records, threshold=0.0):
    tasks = defaultdict(list)
    for row in records:
        tasks[row["task"]].append(row)
    if not tasks:
        raise ValueError("A pairs file must have at least one record")
    for task, group in tasks.items():
        clusters = defaultdict(list)
        wins = entropy = overlap = missed = false_alarms = 0
        for row in group:
            a, b, ea, eb, oa, ob = (float(row[k]) for k in (
                "supported_logit", "missing_logit", "supported_entropy",
                "missing_entropy", "supported_overlap", "missing_overlap"))
            if not all(map(math.isfinite, (a, b, ea, eb, oa, ob))):
                raise ValueError("All scores must be finite")
            clusters[row["cluster"]].append(win(b, a))
            wins += win(b, a)
            entropy += win(eb, ea)
            overlap += win(oa, ob)
            missed += b <= threshold
            false_alarms += a > threshold
        n = len(group)
        yield dict(task=task, pairs=n, clusters=len(clusters), wins=wins,
                   rate=wins / n, ci=interval(clusters.values()),
                   entropy=entropy / n, overlap=overlap / n,
                   flagged_missing=n - missed, flagged_supported=false_alarms)


def timings(records):
    by_method = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_method[r["method"]][r["prompt"]].append(float(r["ms"]))
    for method, prompts in sorted(by_method.items()):
        values = [mean(x) for x in prompts.values()]
        yield method, len(values), mean(values), median(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DATA / "pairs.csv")
    parser.add_argument("--logit-threshold", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.logit_threshold):
        parser.error("threshold must be finite")
    print(f"Flag if logit > {args.logit_threshold:g}. Intervals resample whole clusters.")
    for s in summarize(rows(args.pairs), args.logit_threshold):
        print("{task} | {wins:g}/{pairs} ({rate:.2%}) | {clusters} clusters | "
              "95% CI {ci[0]:.2%} to {ci[1]:.2%}\n"
              "  entropy {entropy:.2%} | overlap {overlap:.2%} | "
              "flagged missing {flagged_missing} | flagged supported {flagged_supported}".format(**s))
    if args.pairs == DATA / "pairs.csv":
        print("\nArchived latency, mean and median of per-prompt means")
        for method, n, avg, med in timings(rows(DATA / "latency.csv")):
            print(f"  {method}: n={n}, {avg:.2f} ms, {med:.2f} ms")
        print("\nArchived greedy-error AUROC (aggregate only)")
        for r in rows(DATA / "external.csv"):
            print("  {dataset}: {errors}/{scored} errors | prefill {prefill_auroc:.3f} | "
                  "slot {slot_entropy_auroc:.3f} | NLL {mean_nll_auroc:.3f}".format(
                      **{k: float(v) if k.endswith("auroc") else v for k, v in r.items()}))


if __name__ == "__main__":
    main()
