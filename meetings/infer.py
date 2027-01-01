import argparse
import json

import numpy as np
import soundfile as sf
import torch

from .adapter import BASES, Adapter, load
from .diarize import infer
from .post import assign_words, finish, segments, windows
from .score import words


def audio(path):
    x, rate = sf.read(path, dtype="float32")
    if rate != 16000 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite 16 kHz mono audio")
    return x


def pool(prob):
    y = np.pad(prob, (4, 12))
    return y[: len(y) // 8 * 8].reshape(-1, 8).mean(1)


class Transcriber:
    def __init__(self, size, device, local=None, weights=None):
        self.size = size
        self.processor, self.model = load(size, device, local)
        self.adapter = Adapter(self.model)
        self.adapter.restore(size, weights)

    @torch.inference_mode()
    def dictate(self, waves):
        p, m = self.processor, self.model
        self.adapter.activity = None
        q = p.apply_transcription_request(
            waves, language="en", transcript_mode="clean"
        ).to(m.device, dtype=m.dtype)
        idx = q.pop("audio_chunk_index")
        return p.decode(
            m.generate(**q, max_new_tokens=384),
            skip_special_tokens=True,
            audio_chunk_index=idx,
        )

    @torch.inference_mode()
    def meeting(self, x, prob, batch=None):
        if (
            prob.ndim != 2
            or prob.shape[1] != 8
            or abs(len(prob) - len(x) / 160) >= 5
            or not np.isfinite(prob).all()
            or prob.min() < 0
            or prob.max() > 1
        ):
            raise ValueError("Expected one row of eight probabilities per 10 ms")
        active = prob[: len(x) // 160] > 0.5
        d = segments(active)
        spans = list(windows(active))
        prob = prob.astype(np.float16).astype(np.float32)
        batch = batch or (24 if self.size == "2b" else 8)
        if batch < 1:
            raise ValueError("Batch must be positive")

        def decode(rows, adapt):
            out = []
            p, m = self.processor, self.model
            for i in range(0, len(rows), batch):
                group = rows[i : i + batch]
                waves = [x[a * 160 : b * 160] for a, b, _ in group]
                q = p.apply_transcription_request(
                    waves, language="en", transcript_mode="verbatim"
                ).to(m.device, dtype=m.dtype)
                mask = q.attention_mask
                width = int(mask.sum(1).max())
                mask = mask[:, :width]
                if adapt:
                    conditions = [torch.tensor(pool(prob[a:b, s])) for a, b, s in group]
                    self.adapter.activity = torch.nn.utils.rnn.pad_sequence(
                        conditions, batch_first=True
                    ).to(m.device)
                try:
                    g = m.generate(
                        input_features=q.input_features[:, :width],
                        attention_mask=mask,
                        decoder_input_ids=q.decoder_input_ids,
                        max_new_tokens=88,
                        return_alignment_logits=True,
                    )
                finally:
                    self.adapter.activity = None
                text = p.decode(g.sequences, skip_special_tokens=True)
                aligned = p.align_word_timestamps(
                    text, g.alignment_logits, mask, language="en"
                )
                for (start, end, s), seq, alignment in zip(
                    group, text, aligned, strict=True
                ):
                    a, b = start / 100, end / 100
                    ws = [
                        [a + u, a + v, item["text"]]
                        for item in alignment["chunks"]
                        for u, v in [item["timestamp"]]
                    ]
                    for missing in alignment["unaligned_words"]:
                        idx = missing["index"]
                        at = ws[idx - 1][1] if idx else a
                        ws.insert(idx, [at, at, missing["text"]])
                    if not ws and seq.strip():
                        ws = [[a, b, seq]]
                    if adapt:
                        out.extend(
                            words([[u, v, int(s) + 1, token] for u, v, token in ws])
                        )
                    else:
                        out.extend(assign_words([[a, b, seq, ws]], d))
            return sorted(out, key=lambda item: item[0])

        base = decode([(a, b, None) for a, b, _ in spans], False)
        targets = decode(
            [(a, b, s) for a, b, ss in spans if len(ss) > 1 for s in ss], True
        )
        outputs = {
            "base": base,
            "adapted": finish(base, targets, spans, active, self.size == "2b"),
        }
        if self.size == "2b":
            outputs["no_retry"] = finish(base, targets, spans, active, False)
        return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=BASES)
    parser.add_argument("wav")
    parser.add_argument("output")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--local")
    parser.add_argument("--weights")
    parser.add_argument("--batch", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--activity")
    mode.add_argument("--nemotron", nargs=2, metavar=("LIBRARY", "GGUF"))
    mode.add_argument("--dictation", action="store_true")
    args = parser.parse_args()
    x = audio(args.wav)
    engine = Transcriber(args.size, args.device, args.local, args.weights)
    if args.dictation:
        result = engine.dictate([x])[0]
    else:
        prob = np.load(args.activity) if args.activity else infer(x, *args.nemotron)
        result = engine.meeting(x, prob, args.batch)["adapted"]
    with open(args.output, "x") as out:
        json.dump(result, out)


if __name__ == "__main__":
    main()
