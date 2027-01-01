import hashlib
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

revision = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
root = Path(sys.argv[1])
for part in ["clean/train.100", "other/train.500", "clean/train.360"]:
    if "--first-only" in sys.argv and not part.endswith("100"):
        continue
    dest = root / ("libri100" if part.endswith("100") else "libri_extra")
    dest.mkdir(exist_ok=True, parents=True)
    files = json.load(
        urllib.request.urlopen(
            f"https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/{revision}/"
            + part
        )
    )
    for rec in files if part.endswith("100") else files[::4][:8]:
        name = dest / (part.split("/")[0] + Path(rec["path"]).stem)
        if name.with_suffix(".json").exists():
            continue
        tmp = name.with_suffix(".parquet")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "-o",
                str(tmp),
                f"https://huggingface.co/datasets/openslr/librispeech_asr/resolve/{revision}/"
                + rec["path"],
            ],
            check=True,
        )
        with tmp.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == rec["lfs"]["oid"]
        rows = []
        with name.with_suffix(".pcm").open("wb") as out:
            for batch in pq.ParquetFile(tmp).iter_batches(
                batch_size=32, use_threads=False
            ):
                for sample in batch.to_pylist():
                    stream = io.BytesIO(sample["audio"]["bytes"])
                    meta = sf.info(stream)
                    if not 1.4 <= meta.duration <= 6.5:
                        continue
                    assert meta.samplerate == 16000 and meta.channels == 1
                    stream.seek(0)
                    x = sf.read(stream, dtype="int16")[0]
                    rows.append(
                        [
                            sample["speaker_id"],
                            sample["text"].lower(),
                            out.tell() // 2,
                            len(x),
                            sample["id"],
                        ]
                    )
                    out.write(x.tobytes())
        name.with_suffix(".json").write_text(json.dumps(rows))
        tmp.unlink()
        print(name, len(rows), flush=True)
