import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein as lev

from .data import PLAN, reference
from .diarize import infer
from .infer import Transcriber, audio
from .score import measure, normal, tok, words


def dictation(engine, root):
    rows = [
        r
        for r in csv.DictReader((root / "metadata.csv").open())
        if r["file_name"].startswith("en-dictation")
    ]
    if len(rows) != 106:
        raise ValueError("Incomplete dictation set")
    totals = defaultdict(Counter)
    for i in range(0, len(rows), 3):
        part = rows[i : i + 3]
        texts = engine.dictate([audio(root / r["file_name"]) for r in part])
        for row, text in zip(part, texts, strict=True):
            ref = row["script"]
            x, y = tok(ref), tok(text)
            a, b = normal(ref).split(), normal(text).split()
            for group in [row["set"], "all"]:
                totals[group].update(
                    files=1,
                    seconds=float(row["duration_s"]),
                    n=len(x),
                    err=lev.distance(x, y),
                    nn=len(a),
                    ne=lev.distance(a, b),
                )
    return totals


def truth(root, key):
    if key.isdigit():
        rows = json.loads((root / (key + ".json")).read_text())
        return words(
            [
                [a, b, r["speaker_id"], t]
                for r in rows
                for t, a, b in r["word_timing"]
                if t
            ]
        )
    if not key.startswith("S"):
        rows = reference(root, key, evaluation=True)
        if key.startswith("B"):
            rows = [
                (a - 300, b - 300, s, t)
                for a, b, s, t in rows
                if 300 <= (a + b) / 2 < 900
            ]
        return words(rows)
    mic = "U04" if key in ["S03", "S06"] else "U01"

    def seconds(v):
        h, m, s = v[mic].split(":")
        return 3600 * int(h) + 60 * int(m) + float(s) - 300

    ref = []
    for row in json.loads((root / (key + ".json")).read_text()):
        a = seconds(row["start_time"])
        b = seconds(row["end_time"])
        tokens = re.sub(r"\[[^]]*\]|<[^>]*>", " ", row["words"]).split()
        for i, t in enumerate(tokens):
            u = a + (b - a) * i / len(tokens)
            v = a + (b - a) * (i + 1) / len(tokens)
            if 0 <= (u + v) / 2 < 600:
                ref.append([u, v, row["speaker_id"], t])
    return words(ref)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["nano", "2b", "parakeet"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local")
    parser.add_argument("--weights")
    parser.add_argument("--nemotron", nargs=2)
    parser.add_argument("--dictation", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    if args.dev and args.dictation:
        parser.error("Choose one evaluation split")
    if args.size == "parakeet":
        if not args.local or args.dictation:
            parser.error("Parakeet requires --local MODEL.nemo and meeting mode")
        from . import parakeet

        parakeet.load(args.local)
    else:
        engine = Transcriber(args.size, args.device, args.local, args.weights)
    if args.dictation:
        result = dictation(engine, args.data)
    else:
        from .codec import codec

        result = {}
        keys = PLAN["development"] if args.dev else PLAN["fresh"]["meetings"]
        for recording in keys:
            key = (
                recording.removeprefix("eval")
                .removeprefix("IC")
                .removeprefix("X")
                .removeprefix("D")
            )
            x = audio(args.data / (key + ".wav"))
            if key.startswith(("B", "S")):
                x = x[300 * 16000 : 900 * 16000]
            if key not in PLAN["ami_validation"]:
                x = codec(x)
            path = args.data / (key + ".npy")
            if not path.exists():
                if not args.nemotron:
                    parser.error(
                        "Supply --nemotron LIBRARY GGUF to generate missing probabilities"
                    )
                p = infer(x, *args.nemotron)
                tmp = path.with_suffix(".part.npy")
                np.save(tmp, p)
                tmp.replace(path)
            prob = np.load(path)
            if args.size == "parakeet":
                arms = {"parakeet": parakeet.run(x, prob)}
            else:
                arms = engine.meeting(x, prob)
            ref = truth(args.data, key)
            result[key] = {arm: measure(ref, hyp) for arm, hyp in arms.items()}
        for arm in arms:
            total = sum((Counter(q[arm]) for q in result.values()), Counter())
            print(
                arm,
                *(
                    round(
                        100
                        * total[m]
                        / total["normalized_n" if m == "normalized_cp" else "n"],
                        2,
                    )
                    for m in ["wer", "cp", "normalized_cp"]
                ),
            )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    main()
