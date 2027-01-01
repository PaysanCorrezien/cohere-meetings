import csv
import json
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from .diarize import infer
from .infer import audio, pool
from .post import windows

PLAN = json.loads(
    (Path(__file__).resolve().parents[1] / "research/splits.json").read_text()
)


def reference(root, key, *, evaluation=False):
    icsi = key.startswith("B")
    rows = []
    with zipfile.ZipFile(root / ("icsi.zip" if icsi else "ami.zip")) as z:
        prefix = ("ICSIplus/Words/" if icsi else "words/") + key + "."
        for f in sorted(z.namelist()):
            if not f.startswith(prefix) or not f.endswith(".words.xml"):
                continue
            for t in ET.fromstring(z.read(f)):
                if (
                    t.tag != "w"
                    or t.get("punc")
                    or (icsi and t.get("c") != "W")
                    or not t.text
                    or not t.get("starttime")
                    or not t.get("endtime")
                ):
                    continue
                rows.append(
                    (
                        float(t.get("starttime")),
                        float(t.get("endtime")),
                        f.split(".")[1],
                        t.text,
                    )
                )
    if not rows:
        raise ValueError(f"No words for {key}")
    if evaluation and not icsi:
        return rows
    return sorted(rows)


def ami(root, keys, nemotron):
    groups = []
    with zipfile.ZipFile(root / "labels.zip") as labels:
        prefix = labels.namelist()[0].split("/")[0]
        for key in keys:
            wav = root / (key + ".wav")
            ref = reference(root, key)
            n = sf.info(wav).frames // 160
            path = root / (key + ".npy")
            if not path.exists():
                if not nemotron:
                    raise ValueError(f"Missing probabilities for {key}")
                np.save(path, infer(audio(wav), *nemotron).astype(np.float16))
            prob = np.load(path)[:n].astype(np.float32)
            h = np.zeros((len(prob), 4), bool)
            for line in (
                labels.read(f"{prefix}/AMI/train/{key}.rttm").decode().splitlines()
            ):
                f = line.split()
                start, duration = map(float, f[3:5])
                h[
                    round(start * 100) : round((start + duration) * 100),
                    "ABCD".index(f[7][-1]),
                ] = True
            mapping = dict(
                zip(*linear_sum_assignment(-(h.astype(np.float32).T @ prob)))
            )
            for a, b, cols in windows(h):
                group = []
                for col in cols:
                    target = prob[a:b, mapping[col]]
                    text = " ".join(
                        t
                        for u, v, s, t in ref
                        if s == "ABCD"[col]
                        and a <= 50 * (u + v) < b
                        and not t.startswith("<")
                    )
                    if text and (target > 0.5).sum() >= 10:
                        group.append((wav, a, b, pool(target), text))
                if group:
                    groups.append(group)
    return groups


def room(root, keys, processor, seed=None):
    rng = random.Random(seed)
    groups = []
    for key in keys:
        if seed is None:
            rng = random.Random(key)
        wav = root / (key + ".wav")
        duration = sf.info(wav).duration
        bytime = defaultdict(list)
        for a, b, s, w in reference(root, key):
            if w.startswith("<") or b < a:
                continue
            bytime[int((a + b) / 20)].append((a, b, s, w))
        for j, words in bytime.items():
            speakers = sorted({w[2] for w in words})
            if len(speakers) < 2 or j < 0 or j * 10 + 10 > duration:
                continue
            group = []
            for speaker in speakers:
                mask = np.zeros(1000, np.float32)
                text = []
                for a, b, s, w in words:
                    if speaker != s:
                        continue
                    text.append(w)
                    left = max(0, round((a - 10 * j) * 100) - rng.randint(2, 12))
                    right = min(1000, round((b - 10 * j) * 100) + rng.randint(2, 12))
                    mask[left:right] = 1
                if mask.sum() < 10:
                    continue
                t = " ".join(text)
                if (
                    0
                    < len(processor.tokenizer.encode(t, add_special_tokens=False))
                    <= 89
                ):
                    group.append(
                        (
                            wav,
                            1000 * j,
                            1000 * (j + 1),
                            pool(gaussian_filter1d(mask, 3)),
                            t,
                        )
                    )
            if len(group) >= 2:
                groups.append(group)
    return groups


def mixed(root, processor):
    oto = {}
    stereo = np.memmap(root / "stereo.bin", dtype="int16", mode="r").reshape(
        -1, 2, 160000
    )
    with (root / "labels.jsonl").open() as labels:
        for i, line in enumerate(labels):
            targets = json.loads(line)
            if len(targets) == 2:
                oto[i] = [
                    (stereo[i], 0, 1000, np.asarray(c, np.float32), ids[6:-1])
                    for c, ids in targets
                ]
    with (Path(__file__).resolve().parents[1] / "research/mixed.csv").open() as f:
        manifest = list(csv.DictReader(f))
    lookup = {("oto", i): group for i, group in oto.items()}
    for keys in PLAN["mixed_candidates"].values():
        for group in room(root, keys, processor):
            wav, start = group[0][:2]
            lookup[wav.stem, start // 1000] = group
    for step in range(250):
        rows = []
        for idx in [499 - step * 2, 498 - step * 2, 749 - step, 999 - step]:
            item = manifest[idx]
            group = lookup[item["recording"], int(item["window"])]
            rows.extend(group[int(item[col])] for col in ("first", "second"))
        yield rows


def waveform(row):
    source, a, b, _, _ = row
    if isinstance(source, Path):
        x, sr = sf.read(source, start=a * 160, frames=(b - a) * 160, dtype="float32")
        if sr != 16000 or x.ndim != 1:
            raise ValueError(str(source))
        return x
    if source.ndim == 2:
        return source.astype("float32").sum(axis=0) / 65536
    return source
