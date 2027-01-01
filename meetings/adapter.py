from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

BASES = {
    "nano": (
        "CohereLabs/cohere-transcribe-2.0-nano",
        "d99838e261282b5198596c33d7a106ca66230ff0",
    ),
    "2b": (
        "CohereLabs/cohere-transcribe-2.0",
        "e7a14c47621a0b2f905fe22e42f601ac0e218201",
    ),
}
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def load(size, device, local=None):
    name, revision = BASES[size]
    processor = AutoProcessor.from_pretrained(local or name, revision=revision)
    processor.feature_extractor.dither = 0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        local or name,
        revision=revision,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
    )
    return processor, model.eval().requires_grad_(False).to(device)


def projections(config):
    for part, attention, start, stride in [
        ("encoder", "self_attn", 1, 2),
        ("decoder", "encoder_attn", 0, 1),
    ]:
        for i in range(
            start, getattr(config, part + "_config").num_hidden_layers, stride
        ):
            for proj in ["q_proj", "v_proj"]:
                yield f"model.{part}.layers.{i}.{attention}.{proj}"


def keys(config):
    names = {
        f"0.{i}.{kind}": f"speaker_kernel.{i}.{kind}"
        for i in [0, 2]
        for kind in ["weight", "bias"]
    }
    for index, name in enumerate(projections(config)):
        for direction in ("down", "up"):
            names[f"1.{index}.{direction}.weight"] = f"{name}.lora_{direction}.weight"
    return names


def metadata(size):
    name, revision = BASES[size]
    return {
        "format": "brassens-meetings-ssa-v1",
        "base_model": name,
        "revision": revision,
        "rank": "8",
        "scale": "1",
    }


def export(state, config, size, path, **extra):
    names = keys(config)
    if state.keys() != names.keys():
        raise ValueError("Unexpected adapter keys")
    data = {names[k]: v.detach().cpu().half().contiguous() for k, v in state.items()}
    if not all(torch.isfinite(t).all() for t in data.values()):
        raise ValueError("Nonfinite weights")
    save_file(data, path, metadata={**metadata(size), **extra})


class Rank(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.down = nn.Linear(layer.in_features, 8, bias=False)
        self.up = nn.Linear(8, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)


class Adapter(nn.ModuleList):
    def __init__(self, model):
        dim = model.config.encoder_config.hidden_size
        kernel = nn.Sequential(nn.Linear(dim, 768), nn.SiLU(), nn.Linear(768, dim))
        nn.init.zeros_(kernel[-1].weight)
        nn.init.zeros_(kernel[-1].bias)
        layers = [model.get_submodule(name) for name in projections(model.config)]
        ranks = nn.ModuleList(Rank(layer) for layer in layers)
        super().__init__([kernel, ranks])
        self.to(model.device)
        self.names = keys(model.config)
        self.activity = None
        self.handles = [
            model.model.encoder.subsampler.register_forward_hook(self.condition)
        ]
        for layer, rank in zip(layers, ranks):
            self.handles.append(layer.register_forward_hook(self.residual(rank)))

    def condition(self, module, args, x):
        if self.activity is None:
            return x
        return x + self[0](x.float() * self.activity[:, : x.shape[1], None]).to(x.dtype)

    def residual(self, rank):
        def apply(module, args, x):
            if self.activity is None:
                return x
            return x + rank.up(rank.down(args[0].float())).to(x.dtype)

        return apply

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def restore(self, size, path=None):
        if path is None:
            path = WEIGHTS / size / "adapter.safetensors"
            if not WEIGHTS.is_dir():
                path = WEIGHTS.parent / "adapter.safetensors"
        with safe_open(path, framework="pt") as f:
            if not metadata(size).items() <= (f.metadata() or {}).items() or set(
                f.keys()
            ) != set(self.names.values()):
                raise ValueError("Incompatible adapter or base model")
            state = {key: f.get_tensor(name) for key, name in self.names.items()}
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Nonfinite weights")
        self.load_state_dict(state)
