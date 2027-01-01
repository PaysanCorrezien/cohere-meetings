import concurrent.futures
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

r = Path(sys.argv[1])
plan = json.loads(Path(__file__).with_name("splits.json").read_text())
p = plan["fresh"]
mode = sys.argv[2] if len(sys.argv) > 2 else "fresh"


def fetch(job):
    url, name = job
    path = (r / name).resolve()
    if not path.is_relative_to(r.resolve()):
        raise ValueError("Invalid dataset path")
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = Path(str(path) + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "4", "--max-time", "150", url, "-o", str(tmp)],
        check=True,
    )
    tmp.replace(path)


jobs = []
if mode == "fresh":
    base = f"https://huggingface.co/datasets/hey-lemon/streaming-dictation-asr/resolve/{p['dictation']}/data/"
    fetch((base + "metadata.csv", "metadata.csv"))
    with (r / "metadata.csv").open() as meta:
        for row in csv.DictReader(meta):
            name = row["file_name"]
            if name.startswith("en-dictation"):
                jobs.append((base + name, name))
    if len(jobs) != 106:
        raise ValueError("Unexpected dictation revision")
    keys = p["meetings"]
elif mode == "dev":
    keys = [
        key.removeprefix("eval").removeprefix("IC").removeprefix("X").removeprefix("D")
        for key in plan["development"]
    ]
elif mode in ("nano", "2b"):
    keys = plan["ami_initial"] + plan["ami_added"]
    if mode == "nano":
        keys = sorted(set(keys + plan["broad_order"]))
    jobs.append(
        (
            "https://codeload.github.com/nttcslab-sp/diar-forced-alignment/zip/9527b7c64846fb38316a610f32e9d3466bd6d8b7",
            "labels.zip",
        )
    )
else:
    raise ValueError("Choose fresh, dev, nano or 2b")
if mode != "fresh":
    jobs.append(
        (
            "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
            "ami.zip",
        )
    )
    if mode != "2b":
        jobs.append(
            (
                "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_plus_NXT.zip",
                "icsi.zip",
            )
        )
for k in keys:
    if k.isdigit():
        url = f"https://huggingface.co/datasets/microsoft/NOTSOFAR/resolve/{p['ns']}/benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG/MTG_{k}/"
        jobs.extend(
            [
                (url + "gt_transcription.json", k + ".json"),
                (url + "sc_meetup_0/ch0.wav", k + ".wav"),
            ]
        )
    elif k.startswith("S"):
        url = "https://huggingface.co/datasets/huckiyang/DiPCo/resolve/e2b29d3d0d88692c744feb15e290f7316b68014e/"
        mic = "U04" if k in ["S03", "S06"] else "U01"
        jobs.extend(
            [
                (url + f"transcriptions/eval/{k}.json", k + ".json"),
                (url + f"audio/eval/{k}_{mic}.CH1.wav", k + ".wav"),
            ]
        )
    elif k.startswith("B"):
        jobs.append(
            (
                f"https://huggingface.co/datasets/ggfox00000/dia-ICSIMeetingCorpus-all/resolve/e0cf8ffbd8d4e6a876378e68bdba0119b382c9c8/Signals/{k}/{k}.interaction.wav",
                k + ".wav",
            )
        )
    else:
        jobs.append(
            (
                f"https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/a249db53de253a3a0a864c93a51d613159dfec7c/amicorpus/{k}/audio/{k}.Mix-Headset.wav",
                k + ".wav",
            )
        )
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(fetch, jobs))
for name, digest in [
    ("ami.zip", "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"),
    ("icsi.zip", "e4ab79a8b638bdd29121d744c452c680fe23791e406ffe5125e2f5b118923439"),
]:
    if (r / name).exists():
        with (r / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(name)
