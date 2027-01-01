import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).parent
plan = json.loads((root / "splits.json").read_text())
train = set(
    plan["ami_initial"]
    + plan["ami_added"]
    + plan["broad_order"]
    + [key for keys in plan["mixed_candidates"].values() for key in keys]
)
groups = defaultdict(dict)
systems = ["nano_base", "nano", "2b_base", "2b_no_retry", "2b", "parakeet"]
for row in csv.DictReader((root / "counts.csv").open()):
    split, corpus, key, system = [
        row[k] for k in ("split", "corpus", "recording", "system")
    ]
    assert key.removeprefix("eval").removeprefix("IC").removeprefix("X") not in train
    name = (
        "fresh"
        if split == "fresh"
        else next(c for c in ("AMI", "ICSI", "DiPCo", "NOTSOFAR") if corpus.endswith(c))
    )
    targets = [name, "pooled_dev"] if split == "dev" else [name]
    if name == "AMI":
        targets.append("AMI test" if corpus == "FullAMI" else "AMI dev")
    for group in targets:
        arms = groups[group].setdefault(key, {})
        assert system not in arms
        arms[system] = [
            int(row[k]) for k in ("wer", "cp", "normalized_cp", "n", "normalized_n")
        ]
fresh = plan["fresh"]
assert set(groups["fresh"]) == {"evalX" + x for x in fresh["meetings"]}
assert not set(fresh["used"]) & set(fresh["meetings"])
assert not groups["fresh"].keys() & groups["pooled_dev"].keys()
assert len(groups["pooled_dev"]) == 54
assert set(groups["pooled_dev"]) == set(plan["development"])
assert sum(plan["broad_windows"].values()) == 16000
with (root / "mixed.csv").open() as f:
    mixed = list(csv.DictReader(f))
assert len(mixed) == len({(r["recording"], r["window"]) for r in mixed}) == 1000
assert all(row["recording"] in train | {"oto"} for row in mixed)
macro = []
print("Rates in percent: WER / raw cpWER / normalized cpWER")
for group, rows in groups.items():
    assert all(set(r) == set(systems) for r in rows.values())
    data = np.array([[r[s] for s in systems] for r in rows.values()])
    assert (data[:, :, 3:] == data[:, :1, 3:]).all()
    total = data.sum(0)
    rates = 100 * total[:, :3] / total[:, [3, 3, 4]]
    if group in ("AMI", "ICSI", "DiPCo", "NOTSOFAR"):
        macro.append(rates)
    print(group, len(rows), total[0, 3:].tolist())
    for name, rate in zip(systems, rates):
        print(name, *rate.round(2))
    if group == "fresh":
        sample = np.random.default_rng(fresh["seed"]).integers(
            len(rows), size=(20000, len(rows))
        )
        for i, j in [(1, 0), (4, 2), (1, 5), (4, 5), (4, 1)]:
            delta = data[:, i, :3] - data[:, j, :3]
            den = data[:, i, [3, 3, 4]]
            ci = np.percentile(
                100 * delta[sample].sum(1) / den[sample].sum(1), [2.5, 97.5], axis=0
            )
            print(
                systems[i],
                "-",
                systems[j],
                "paired 95% CI (points)",
                ci.round(2).tolist(),
            )
print("Equal corpus development mean")
for name, rate in zip(systems, np.mean(macro, 0)):
    print(name, *rate.round(2))
for size, rows in json.loads((root / "dictation.json").read_text()).items():
    for name, q in rows.items():
        print(
            size,
            name,
            q["files"],
            round(100 * q["err"] / q["n"], 2),
            round(100 * q["ne"] / q["nn"], 2),
        )
