import json
import random
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


class LibriMixtures:
    def __init__(self, folder):
        self.clips = []
        self.schedule = []
        for path in sorted(Path(folder).glob("*.json")):
            samples = np.memmap(path.with_suffix(".pcm"), mode="r", dtype=np.int16)
            for speaker, text, offset, size, uid in json.loads(path.read_text()):
                self.clips.append((speaker, text, samples[offset : offset + size]))
        if not self.clips:
            raise ValueError("Missing LibriSpeech clips")
        print(
            "libri clips, speakers, hours",
            len(self.clips),
            len({x[0] for x in self.clips}),
            sum(len(x[2]) for x in self.clips) / 57600000,
            flush=True,
        )

    def draw(self):
        if not self.schedule:
            self.schedule = [1, 2, 2, 2, 3, 3, 3, 3, 3, 3]
            random.shuffle(self.schedule)
        count = self.schedule.pop()
        chosen = random.sample(self.clips, count)
        while len({x[0] for x in chosen}) < count:
            chosen = random.sample(self.clips, count)
        mixture = np.zeros(128000, dtype=np.float32)
        target = random.randrange(count)
        order = sorted(range(count), key=lambda j: len(chosen[j][2]), reverse=True)
        for pos, index in enumerate(order):
            _speaker, text, samples = chosen[index]
            waveform = samples.astype(np.float32)
            waveform *= 10 ** (random.uniform(-4, 4) / 20) / (
                np.sqrt(np.mean(waveform**2)) + 1e-6
            )
            last = (len(mixture) - len(waveform)) // 160
            if count == 1 or pos == 2:
                start = random.randint(0, last)
            elif pos == 0:
                start = random.randint(0, last // 3)
            else:
                start = random.randint(2 * last // 3, last)
            mixture[start * 160 : start * 160 + len(waveform)] += waveform
            if index == target:
                energy = np.sqrt(
                    np.mean(
                        waveform[: len(waveform) // 160 * 160].reshape(-1, 160) ** 2,
                        axis=1,
                    )
                )
                activity = np.zeros(800, dtype=np.float32)
                activity[start : start + len(energy)] = energy > np.percentile(
                    energy, 90
                ) * random.uniform(0.025, 0.12)
                activity = maximum_filter1d(activity, random.choice([7, 11, 15, 19]))
                activity = gaussian_filter1d(activity, random.uniform(1, 4))
                activity = np.roll(activity, random.randint(-4, 4))
                activity = activity * random.uniform(0.84, 1) + random.uniform(0, 0.035)
                activity = np.clip(activity, 0, 1)
                mask = np.pad(activity, (4, 12)).reshape(-1, 8).mean(1)
                transcript = text
        mixture *= random.uniform(0.4, 0.96) / (np.abs(mixture).max() + 1e-6)
        return mixture, mask, transcript
