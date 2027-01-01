import argparse
import random
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn.utils.rnn import pad_sequence

from .adapter import BASES, Adapter, export, load
from .data import PLAN, ami, mixed, room, waveform
from .mixtures import LibriMixtures


def batches(root, size, processor, nemotron):
    original = ami(root, PLAN["ami_initial"], nemotron)
    multi = [g for g in original if len(g) > 1]
    random.seed(4302)
    for i in range(1, 401):
        rows = [
            random.choice(g)
            for g in random.sample(multi, 5) + random.sample(original, 1)
        ]
        yield (
            "pilot",
            i,
            rows,
            (0.001, 0.00045),
            min(1, i / 15, (430 - i) / 180),
            i == 400,
        )
    random.seed(29833)
    mixtures = LibriMixtures(root / "libri100")
    selected = PLAN["scale_average"][size]

    def synthetic():
        return [(x, 0, 800, c, t) for x, c, t in (mixtures.draw(), mixtures.draw())]

    for i in range(1, 8001):
        yield (
            "scale",
            i,
            synthetic(),
            (0.00025, 0.00009),
            min(1, i / 100, (8500 - i) / 3500),
            False,
        )

    def real():
        return [random.choice(random.choice(pool)) for pool in (multi, multi, original)]

    for i in range(8001, 10001):
        if i == 8601:
            random.seed(38433)
        start = 8600 if i > 8600 else 8000
        yield (
            "scale",
            i,
            real(),
            (0.00032, 0.00014),
            min(1, (i - start) / 50, (10100 - i) / 1200),
            i in selected,
        )
    if size == "nano":
        random.seed(81941)
        mixtures = LibriMixtures(root / "libri_extra")
        for i in range(1, 8001):
            yield (
                "extra",
                i,
                synthetic(),
                (0.00012, 0.000055),
                min(1, i / 100, (8100 - i) / 4000),
                i == 8000,
            )
    original.extend(ami(root, PLAN["ami_added"], nemotron))
    multi = [g for g in original if len(g) > 1]
    random.seed(48319)
    rates = (0.00016, 0.00007) if size == "2b" else (0.00022, 0.000095)
    for i in range(1, 1001):
        yield (
            "expanded",
            i,
            real(),
            rates,
            min(1, i / 50, (1100 - i) / 700),
            i % 200 == 0,
        )
    if size == "2b":
        return
    rng = random.Random(80231)
    groups = room(root, PLAN["broad_order"], processor, 80231)
    rng.shuffle(groups)
    for i in range(1, 4001):
        rows = [row for _ in range(4) for row in rng.sample(groups.pop(), 2)]
        yield (
            "broad",
            i,
            rows,
            (0.00010, 0.000045),
            min(1, i / 100, (4200 - i) / 2400),
            i > 2000 and i % 400 == 0,
        )
    for i, rows in enumerate(mixed(root, processor), 1):
        yield (
            "mixed",
            i,
            rows,
            (0.000075, 0.000033),
            min(1, i / 25, (275 - i) / 150),
            i % 50 == 0,
        )


def loss_for(rows, p, m, adapter):
    q = p.apply_transcription_request(
        [waveform(r) for r in rows], language="en", transcript_mode="verbatim"
    ).to(m.device, dtype=m.dtype)
    tokens = []
    for prompt, (_, _, _, _, target) in zip(q.decoder_input_ids, rows, strict=True):
        ids = (
            p.tokenizer.encode(target, add_special_tokens=False)
            if isinstance(target, str)
            else target
        )
        tokens.append(torch.tensor(prompt.tolist() + ids + [3]))
    t = pad_sequence(tokens, batch_first=True, padding_value=2).to(m.device)
    labels = t[:, 1:].clone()
    labels[:, :5] = -100
    labels.masked_fill_(labels == 2, -100)
    adapter.activity = pad_sequence(
        [torch.as_tensor(r[3], dtype=torch.float32) for r in rows], batch_first=True
    ).to(m.device)
    width = int(q.attention_mask.sum(1).max())
    return m(
        input_features=q.input_features[:, :width],
        attention_mask=q.attention_mask[:, :width],
        decoder_input_ids=t[:, :-1],
        labels=labels,
        use_cache=False,
    ).loss


def average(adapter, states, roundtrip):
    weights = {k: torch.stack([s[k] for s in states]).mean(0) for k in states[0]}
    if roundtrip:
        weights = {k: v.half().float() for k, v in weights.items()}
    adapter.load_state_dict(weights)
    states.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=BASES)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nemotron", nargs=2)
    parser.add_argument("--local")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    p, m = load(args.size, args.device, args.local)
    torch.manual_seed(4302)
    adapter = Adapter(m)
    states = []
    previous = None
    for stage, i, rows, rates, factor, save in batches(
        args.data, args.size, p, args.nemotron
    ):
        if stage != previous:
            if previous:
                average(
                    adapter,
                    states,
                    args.size == "nano" and previous in ("scale", "expanded"),
                )
            optimizer = torch.optim.AdamW(
                [{"params": layer.parameters()} for layer in adapter],
                weight_decay=0.001,
            )
            previous = stage
        if stage == "scale" and i == 8601:
            optimizer.state.clear()
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate * factor
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(rows, p, m, adapter)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if i % 100 == 0:
            print(stage, i, float(loss.detach()), flush=True)
        if save:
            state = {
                k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()
            }
            states.append(state)

            save_file(state, args.output / f"{stage}-{i}.safetensors")
    average(adapter, states, False)
    export(
        adapter.state_dict(), m.config, args.size, args.output / "adapter.safetensors"
    )


if __name__ == "__main__":
    main()
