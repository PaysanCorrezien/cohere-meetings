import re

import numpy as np
import torch
from nemo.collections.asr.models.multitalker_asr_models import (
    EncDecMultiTalkerRNNTBPEModel,
)


def load(path):
    global m
    m = EncDecMultiTalkerRNNTBPEModel.restore_from(str(path), map_location="cpu").eval()
    torch.manual_seed(3)
    m.encoder.bfloat16()
    m.spk_kernels.bfloat16()
    m.bg_spk_kernels.bfloat16()
    m.cuda()
    m.preprocessor.featurizer.dither = 0
    print(m.encoder.streaming_cfg)


def extract(h, s):
    tokens = h.y_sequence.tolist()
    times = list(map(int, h.timestamp))
    assert len(tokens) == len(times)
    chunks = []
    for i, t in zip(tokens, times):
        piece = m.cfg.labels[i]
        if piece.startswith("▁") or not chunks:
            chunks.append([t, t, ""])
        chunks[-1][1] = t
        chunks[-1][2] += piece.replace("▁", "")
    return [
        [(a + b) * 0.04, s, v, a * 0.08, b * 0.08]
        for a, b, w in chunks
        for v in re.findall(r"[^\W_]+(?:'[^\W_]+)*", w.replace("’", "'").lower())
    ]


@torch.inference_mode()
def run(wave, p):
    audio = torch.from_numpy(wave).cuda()[None]
    p = p.astype(np.float16).astype(np.float32)
    if not (p > 0.5).any():
        return []
    assert abs(len(p) - audio.size(1) / 160) < 5
    speakers = np.where((p > 0.5).any(0))[0]
    mel, _l = m.preprocessor(
        input_signal=audio, length=torch.tensor([audio.size(1)], device="cuda")
    )
    frames = (audio.size(1) + 1279) // 1280
    p = (
        np.pad(p, ((0, max(0, frames * 8 - len(p))), (0, 0)))[: frames * 8]
        .reshape(frames, 8, 8)
        .mean(1)
    )
    fg = torch.tensor(p[:, speakers].T, device="cuda", dtype=torch.float32)
    bg = ((fg > 0.5).sum(0) - (fg > 0.5).int() > 0).bfloat16()
    len(speakers)
    features = []
    for start in range(0, frames, 280):
        end = min(start + 280, frames)
        left = max(0, start - 4)
        x = mel[:, :, left * 8 : end * 8].transpose(1, 2).bfloat16()
        z, _ = m.encoder.pre_encode(
            x=x, lengths=torch.tensor([x.size(1)], device="cuda")
        )
        features.append(z[0, start - left : end - left])
    features = torch.cat(features)
    assert len(features) == frames
    result = []
    for i, speaker in enumerate(speakers):
        activity = p[:, speaker] > 0.5
        active = np.logical_or.reduceat(activity, np.arange(0, frames, 14))
        active[1:] = active[1:] | active[:-1]
        timeline = np.flatnonzero(active.repeat(14)[:frames])
        if not len(timeline):
            continue
        pos = torch.tensor(timeline, device="cuda")
        cache = m.encoder.get_initial_cache_state(1, dtype=torch.bfloat16)
        chunks = []
        for start in range(0, len(pos), 280):
            idx = pos[start : start + 280]
            z = features[idx][None]
            m.set_speaker_targets(
                (fg[i : i + 1, idx] > 0.5).bfloat16(), bg[i : i + 1, idx]
            )
            lengths = torch.tensor([len(idx)], device="cuda")
            out, _, channel, conv, seen = m.encoder(
                audio_signal=z,
                length=lengths,
                cache_last_channel=cache[0],
                cache_last_time=cache[1],
                cache_last_channel_len=cache[2],
                bypass_pre_encode=True,
            )
            cache = (channel[:, :, -70:].contiguous(), conv, seen)
            chunks.append(out)
        enc = torch.cat(chunks, 2).float()
        assert enc.size(2) == len(pos) and torch.isfinite(enc).all()
        h = m.decoding.rnnt_decoder_predictions_tensor(
            enc, torch.tensor([len(pos)], device="cuda"), return_hypotheses=True
        )[0]
        h.timestamp = timeline[np.asarray(h.timestamp, dtype=int)].tolist()
        result.extend(extract(h, int(speaker) + 1))
    result.sort(key=lambda t: t[0])
    return result
