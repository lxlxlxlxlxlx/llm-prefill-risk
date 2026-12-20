import unittest
from collections import Counter

from evaluate import DATA, rows, summarize, timings, win
from score import overlap
from tasks import registries, two_hop


class AuditTests(unittest.TestCase):
    def test_archived_pairs(self):
        results = {r["task"]: r for r in summarize(rows(DATA / "pairs.csv"))}
        for name, n, k, wins in [("registry", 512, 128, 512), ("natural", 200, 35, 192),
                                 ("two_hop", 384, 96, 344)]:
            r = results[name]
            self.assertEqual((r["pairs"], r["clusters"], r["wins"]), (n, k, wins))
            self.assertLessEqual(r["ci"][0], r["rate"])
            self.assertGreaterEqual(r["ci"][1], r["rate"])
        self.assertEqual(results["two_hop"]["flagged_missing"], 0)
        self.assertEqual(results["two_hop"]["overlap"], .5)
        self.assertEqual(results["natural"]["flagged_missing"], 167)
        self.assertEqual(results["natural"]["flagged_supported"], 34)

    def test_generators(self):
        for make, n in [(registries, 512), (two_hop, 384)]:
            suite = make()
            self.assertEqual(len(suite), 2 * n)
            for a, b in zip(suite[::2], suite[1::2]):
                self.assertEqual(a["question"], b["question"])
                self.assertEqual([a["missing"], b["missing"]], [0, 1])
                self.assertEqual(Counter(a["context"].split()), Counter(b["context"].split()))
                if make == two_hop:
                    self.assertEqual(overlap(a), overlap(b))

    def test_latency(self):
        result = {k: (n, round(avg, 2)) for k, n, avg, _ in timings(rows(DATA / "latency.csv"))}
        self.assertEqual(result, {"plain": (32, 30.27), "c6": (32, 30.68),
                                  "greedy": (32, 586.99), "sample10": (32, 747.23)})

    def test_threshold_and_ties(self):
        self.assertEqual(win(0, 0), .5)
        one = next(rows(DATA / "pairs.csv"))
        r = next(summarize([one], threshold=float(one["missing_logit"])))
        self.assertEqual(r["flagged_missing"], 0)
        with self.assertRaises(ValueError):
            list(summarize([dict(one, missing_logit="nan")]))


if __name__ == "__main__":
    unittest.main()
