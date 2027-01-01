import collections
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import resample_poly

from .adapter import load

root = Path(sys.argv[1])
spec = {"shards": [17, 74, 119, 150]}
n = 0
keep = 0
redacted = 0
sessions = 0
with (root / "stereo.bin").open("wb") as out, (root / "masks.bin").open("wb") as masks:
    for idx in spec["shards"]:
        with tarfile.open(root / f"shard-{idx:06d}.tar") as archive:
            for member in archive:
                if not member.name.endswith(".flac") or n >= 1800:
                    continue
                meta = json.load(archive.extractfile(member.name[:-5] + ".json"))
                source = sf.SoundFile(io.BytesIO(archive.extractfile(member).read()))
                assert (
                    source.samplerate == 48000
                    and source.channels == 2
                    and meta["language"] == "en"
                )
                sessions += 1
                for j in range(min(len(source) // 480000, 1800 - n)):
                    x = source.read(480000, dtype="float32")
                    n += 1
                    if any(
                        r["start_sec"] < 10 * j + 10 and r["end_sec"] > 10 * j
                        for r in meta["redacted_segments"]
                    ):
                        redacted += 1
                        continue
                    x = resample_poly(x, 1, 3, axis=0).T.copy()
                    e = np.sqrt((x.reshape(2, 1000, 160) ** 2).mean(-1))
                    high = np.percentile(e, 95, axis=1)
                    low = np.percentile(e, 15, axis=1)
                    if high.min() < 0.0006 or np.any(high < low * 2.5):
                        continue
                    active = e > np.maximum(high * 0.08, low * 2.8)[:, None]
                    if active.sum(1).min() < 25:
                        continue
                    if abs(np.corrcoef(x)[0, 1]) > 0.35:
                        continue
                    smooth = gaussian_filter1d(
                        maximum_filter1d(active.astype("float32"), 13, axis=1),
                        3,
                        axis=1,
                    )
                    np.pad(smooth, ((0, 0), (4, 12))).reshape(2, 127, 8).mean(2).tofile(
                        masks
                    )
                    x *= np.minimum(0.04 / high, 0.93 / np.max(abs(x), axis=1))[:, None]
                    (x * 32767).astype("int16").tofile(out)
                    keep += 1
                print(sessions, n, keep, redacted)
assert n == 1800
(root / "sample.json").write_text(
    json.dumps(
        {"sessions": sessions, "windows": n, "eligible": keep, "redacted": redacted}
    )
)

p, m = load("2b", "cuda")


def request(x):
    return p.apply_transcription_request(
        x, language="en", transcript_mode="verbatim"
    ).to(m.device, dtype=m.dtype)


audio = np.memmap(root / "stereo.bin", dtype="int16", mode="r").reshape(-1, 2, 160000)
masks = np.memmap(root / "masks.bin", dtype="float32", mode="r").reshape(-1, 2, 127)
assert len(audio) == len(masks)
prompt = [13764, 7, 4, 5, 221, 62]
out = root / "labels.jsonl"
done = 0
start = time.monotonic()
with out.open("w") as dest, torch.inference_mode():
    for i in range(done, len(audio), 4):
        waves = audio[i : i + 4].astype("float32") / 32768
        q = request(list(waves.reshape(-1, 160000)))
        g = m.generate(**q, max_new_tokens=88)
        decoded = p.decode(g, skip_special_tokens=True)
        for j in range(len(waves)):
            pair = decoded[2 * j : 2 * j + 2]
            targets = []
            for channel, text in enumerate(pair):
                ids = p.tokenizer.encode(text, add_special_tokens=False)
                tokens = text.casefold().split()
                triples = collections.Counter(zip(tokens, tokens[1:], tokens[2:]))
                seconds = masks[i + j, channel].sum() * 0.08
                if (
                    not tokens
                    or len(ids) >= 87
                    or len(tokens) > seconds * 6 + 3
                    or max(triples.values(), default=0) > 2
                ):
                    break
                targets.append([masks[i + j, channel].tolist(), prompt + ids + [3]])
            if len(targets) != 2 or pair[0].strip().lower() == pair[1].strip().lower():
                targets = []
            dest.write(json.dumps(targets) + "\n")
        dest.flush()
        if (i - done) % 80 == 0:
            print(
                i,
                len(audio),
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() // 2**20,
            )
