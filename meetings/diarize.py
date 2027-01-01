import ctypes as ct
import os

import numpy as np

I = ct.c_int
L = ct.c_size_t
C = ct.c_void_p


class Config(ct.Structure):
    _fields_ = [
        ("size", L),
        ("model", ct.c_char_p),
        ("gpu", I),
        ("preset", ct.c_char_p),
        ("args", I * 6),
    ]


def infer(audio, library, model):
    lib = ct.CDLL(str(library))

    def bind(name, types, ret=I):
        fn = getattr(lib, "nemo_speech_diar_" + name)
        fn.argtypes = types
        fn.restype = ret
        return fn

    def check(code):
        if code:
            raise RuntimeError(f"Nemotron diarization failed with status {code}")

    create = bind("create", [C, C])
    destroy = bind("destroy", [C], None)
    start = bind("stream_open", [C, C])
    finish = bind("stream_finish", [C])
    push = bind("stream_push_f32", [C, C, L, I])
    close = bind("stream_close", [C], None)
    count = bind("frame_count", [C], ct.c_int64)
    base = bind("frame_probs_start", [C], ct.c_int64)
    probs = bind("frame_probs", [C, C, L])
    config = Config(
        ct.sizeof(Config),
        os.fsencode(model),
        0,
        b"v3-offline",
        (I * 6)(0, 0, -1, 0, 0, 0),
    )
    m = C()
    s = C()
    hist = []

    def save():
        n, b = count(s), base(s)
        offset = sum(map(len, hist))
        if not 0 <= b <= offset <= n:
            raise RuntimeError("Missing diarization frames")
        a = np.empty((n - b, 8), dtype="float32")
        check(probs(s, a.ctypes.data, a.size))
        hist.append(a[offset - b :].copy())

    x = np.ascontiguousarray(audio, dtype=np.float32)
    check(create(ct.byref(config), ct.byref(m)))
    try:
        check(start(m, ct.byref(s)))
        for i in range(0, len(x), 16000):
            y = x[i : i + 16000]
            check(push(s, y.ctypes.data, len(y), 16000))
            if (i // 16000 + 1) % 450 == 0:
                save()
        check(finish(s))
        save()
    finally:
        if s:
            close(s)
        destroy(m)
    return np.concatenate(hist)
