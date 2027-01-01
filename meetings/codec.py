import ctypes as ct

import numpy as np

C = ct.c_void_p
I = ct.c_int
opus = ct.CDLL("libopus.so.0")


def fn(name, types, ret=I):
    f = getattr(opus, "opus_" + name)
    f.argtypes = types
    f.restype = ret
    return f


enc = fn("encoder_create", [I, I, I, C], C)
dec = fn("decoder_create", [I, I, C], C)
encode = fn("encode_float", [C, C, I, C, I])
decodeopus = fn("decode_float", [C, C, I, C, I, I])
freee = fn("encoder_destroy", [C], None)
freed = fn("decoder_destroy", [C], None)


def codec(x):
    e = enc(16000, 1, 2048, None)
    d = dec(16000, 1, None)
    try:
        if not e or not d or opus.opus_encoder_ctl(C(e), 4002, 32000):
            raise RuntimeError("Opus setup failed")
        delay = I()
        if opus.opus_encoder_ctl(C(e), 4027, ct.byref(delay)):
            raise RuntimeError("Opus delay unavailable")
        n = len(x)
        size = ((n + delay.value + 319) // 320) * 320
        y = np.empty(size, dtype="float32")
        pcm = np.zeros(size, dtype="float32")
        pcm[:n] = x
        packet = ct.create_string_buffer(1275)
        source = pcm.ctypes.data
        dest = y.ctypes.data
        for i in range(0, size, 320):
            nb = encode(e, source + i * 4, 320, packet, 1275)
            if nb <= 0 or decodeopus(d, packet, nb, dest + i * 4, 320, 0) != 320:
                raise RuntimeError("Opus frame failed")
        return y[delay.value : delay.value + n]
    finally:
        if e:
            freee(e)
        if d:
            freed(d)
