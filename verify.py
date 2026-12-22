"""Recompute ranking summaries from positive ranks. Python 3.8+, standard library."""
import csv
import gzip
import hashlib
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
BUDGETS = (50, 100, 200, 500)
SEEDS = [42, 43, 44]


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(name):
    groups = defaultdict(list)
    with gzip.open(ROOT / "data" / (name + ".csv.gz"), "rt", newline="") as src:
        for row in csv.DictReader(src):
            key = (row.get("period", "weak"), row["method"], int(row["seed"]))
            groups[key].append({k: int(v) for k, v in row.items()
                                if k not in ("period", "method", "seed") and v})
    return groups


def metrics(rows, n, p):
    ranks = sorted(r["rank"] for r in rows)
    check(len(set(ranks)) == len(rows) == p, "positive count or repeated rank")
    for r in rows:
        check(1 <= r["first"] <= r["rank"] <= r["last"] <= n, "rank bounds")
    # AP evaluates the complete score group at each positive's threshold.
    ap = mean(bisect_right(ranks, r["last"]) / r["last"] for r in rows)
    out = {"AP": ap}
    if "predicted" in rows[0]:
        k, = {r["predicted"] for r in rows}
        check(0 <= k <= n and not any(r["first"] <= k < r["last"] for r in rows),
              "threshold splits a tie")
        mid = sum((r["first"] + r["last"]) / 2 for r in rows)
        out["AUROC"] = 1 - (mid - p * (p + 1) / 2) / (p * (n - p))
        out["F1"] = 2 * bisect_right(ranks, k) / (k + p)
    for k in BUDGETS:
        h = bisect_right(ranks, k)
        out["H" + str(k)] = h
        out["P" + str(k)] = h / k
        out["R" + str(k)] = h / p
    return out


def fmt(values):
    return f"{mean(values):.4f} +/- {stdev(values):.4f}"


def weak():
    results = {}
    for i, (name, p) in enumerate(zip(["weak", "views0", "views1", "views2", "views3"],
                                       [397, 397, 406, 423, 432])):
        grouped = defaultdict(dict)
        for (_, method, seed), rows in load(name).items():
            grouped[method][seed] = metrics(rows, 15120, p)
        check(len(grouped) == [14, 29, 11, 11, 11][i], name)
        results[name] = grouped
        if i < 2:
            print("\n" + ("Table 2: AUROC, AP, F1, P@100" if not i
                          else "Tables 3, S3 and S4: AP on the main split"))
        for method, runs in grouped.items():
            check(sorted(runs) == (SEEDS if i < 2 else [42]), method)
            if i < 2:
                keys = ["AUROC", "AP", "F1", "P100"] if not i else ["AP"]
                print(method, *(fmt([r[key] for r in runs.values()]) for key in keys))
    print("\nTable S4 and view removal: mean AP over three other splits")
    for method in results["views1"]:
        print(method, "%.4f" % mean(results["views" + str(i)][method][42]["AP"]
                                    for i in (1, 2, 3)))
    print("\nChainZooming weak test: budget, mean precision, mean recall")
    for k in BUDGETS:
        print(k, *(round(mean(r[v + str(k)] for r in results["weak"]["Original_OR"].values()), 5)
                   for v in ("P", "R")))
    return results


def issuer():
    groups = load("issuer")
    check(len(groups) == 46, "issuer groups")
    with (ROOT / "Figure6_ranks.csv").open(newline="") as src:
        plotted = list(csv.DictReader(src))
    check(len(plotted) == 8, "figure rows")
    for ix, (phase, n, p, case) in enumerate([("initial", 1157332, 26, 24),
                                            ("later", 1157306, 94, 36)]):
        print("\nTable S2:", phase, "1000 x observed AP, hits at", *BUDGETS)
        print("Each line also gives mean observed precision and known recall at those budgets.")
        for m in "points logistic S T L ST SL TL STL".split():
            runs = []
            for s in ([0] if m in ("points", "logistic") else SEEDS):
                rows = groups[phase, m, s]
                check({r["case"] for r in rows} == set(range(p)), (phase, m, s))
                runs.append(metrics(rows, n, p))
                if m in ("S", "T", "L", "STL"):
                    j = ["S", "T", "L", "STL"].index(m)
                    shown = plotted[ix * 4 + j]
                    check(shown["view"] == ["Structural", "Temporal", "Long-range", "Fusion"][j]
                          and int(shown["case"]) == ix + 1
                          and int(shown[str(s)]) == next(r["rank"] for r in rows if r["case"] == case),
                          "Figure 6 mismatch")
            counts = ["/".join(str(r["H" + str(k)]) for r in runs) for k in BUDGETS]
            print(m, "%.4f" % (1000 * mean(r["AP"] for r in runs)), *counts,
                  *(v + "=" + ",".join("%.6f" % mean(r[v + str(k)] for r in runs)
                                       for k in BUDGETS) for v in ("P", "R")))
        def hits(m, s, k):
            return {r["case"] for r in groups[phase, m, s] if r["rank"] <= k}
        for s in SEEDS:
            fused = hits("STL", s, 200)
            singles = set().union(*(hits(m, s, 200) for m in "STL"))
            check(fused - singles == ({36} if ix else set()), "additional listing")
            if ix:
                check(hits("STL", s, 500) == hits("S", s, 500), "500 reviews")
                check(not hits("points", 0, 500) & hits("STL", s, 500), "rule overlap")
            else:
                check(24 in hits("L", s, 200) - fused, "missed listing")
    tied = [r for r in groups["later", "points", 0] if r["first"] <= 500]
    check(len(tied) == 3 and all((r["first"], r["last"]) == (138, 594) for r in tied),
          "rule ties")
    print("\nFigure 6 ranks, case overlap and rule tie bounds agree.")


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    weak()
    issuer()
