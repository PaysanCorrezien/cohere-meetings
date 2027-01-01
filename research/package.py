import argparse
import hashlib
import json
import shutil
from pathlib import Path

from safetensors import safe_open

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("destination", type=Path)
args = parser.parse_args()
for size in ("nano", "2b"):
    src = root / "weights" / size
    info = json.loads((src / "adapter.json").read_text())
    path = src / "adapter.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(size)
    with safe_open(path, framework="np") as f:
        for key, value in f.metadata().items():
            if info[key] != value:
                raise ValueError(key)
        names = f.keys()
        if sum(f.get_tensor(k).size for k in names) != info["parameters"]:
            raise ValueError(size)
    out = args.destination / size
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(src / "model-card.txt", out / "README.md")
    for file in ("adapter.json", "adapter.safetensors"):
        shutil.copyfile(src / file, out / file)
    for file in (
        "LICENSE",
        "README.rst",
        "requirements.txt",
        "research/RECIPE.rst",
        "research/counts.csv",
        "research/splits.json",
        "research/dictation.json",
        "research/rank.json",
        "research/mixed.csv",
    ):
        (out / file).parent.mkdir(exist_ok=True)
        shutil.copyfile(root / file, out / file)
    for folder in ("meetings", "research"):
        (out / folder).mkdir(exist_ok=True)
        for file in (root / folder).glob("*.py"):
            if file.name != "package.py":
                shutil.copyfile(file, out / folder / file.name)
    readme = out / "README.rst"
    text = readme.read_text()
    title = "Cohere Meetings · " + ("Nano" if size == "nano" else "2B")
    summary = f"""{title}
{"=" * len(title)}

This bundle contains one FP16 adapter for {info["base_model"]}.
Use Python 3.13 and a mono 16 kHz WAV file. The NumPy array must contain
eight independent speaker probabilities per 10 ms frame. The first run
downloads the pinned base model. Installation and inference::

   python -m pip install -r requirements.txt
   python -m meetings.infer {size} input.wav words.json --weights adapter.safetensors --activity speakers.npy

Each output row contains midpoint, anonymous speaker number, lowercase
word, start and end. Times are in seconds. See `the recipe <research/RECIPE.rst>`_
for the diarizer, training and evaluation. Use this bundle with the matching
model size. The complete comparison follows.

"""
    readme.write_text(
        summary
        + text[
            text.index("Results\n-------") : text.index(
                "* Run ``python research/package.py"
            )
        ]
        + "\n"
        + text[text.index("Code and adapter weights") :]
    )
    print(size, info["bytes"], info["sha256"])
