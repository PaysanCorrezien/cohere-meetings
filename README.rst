Cohere Meetings
===============

Two small adapters for transcribing English meetings with overlapping speech.
They add a target speaker's activity to a frozen Cohere Transcribe 2.0 model.
The output is a sequence of timed words with anonymous speaker numbers.
A separate diarizer supplies activity. The same base model can also run clean
dictation with the adapter disabled.

==================  ================  ==========  ===================================
Base                Trainable params  FP16 bytes  Expected local adapter path
==================  ================  ==========  ===================================
Cohere Nano                1,607,168   3,222,792  weights/nano/adapter.safetensors
Cohere 2B                  3,213,312   6,443,176  weights/2b/adapter.safetensors
==================  ================  ==========  ===================================

These are custom PyTorch adapters. Each requires its matching base checkpoint
and the loader in ``meetings/adapter.py``. The file sizes exclude the base
model and diarizer. Each directory includes SHA-256 digests and pinned revisions.

Start with the results
----------------------

Run ``python research/report.py`` with NumPy to reproduce the benchmark
tables from the included counts. No model downloads are required.

Transcribe a meeting
--------------------

Download the matching adapter from Hugging Face using the commands below.
The model cards cover `Nano <https://huggingface.co/paysan/cohere-meetings-nano>`_
and `2B <https://huggingface.co/paysan/cohere-meetings-2b>`_. You can also
pass ``--weights FILE`` to load a locally trained adapter.

Use Python 3.13 and a fresh environment. Run commands from the repository root.
Install a PyTorch build suitable for your device. The reference runs used
Linux, CUDA and BF16. CPU inference uses FP32 and can be slow.

::

   python -m venv .venv
   . .venv/bin/activate
   python -m pip install -r requirements.txt
   hf download paysan/cohere-meetings-nano adapter.safetensors --revision c356af89cf2de89f7cd939ead3f9412063afda0e --local-dir weights/nano
   hf download paysan/cohere-meetings-2b adapter.safetensors --revision af22e7ec27db018a13cf35bf4615033a6d24e685 --local-dir weights/2b
   python -m meetings.infer nano input.wav words.json --activity speakers.npy
   python -m meetings.infer 2b input.wav words-2b.json --activity speakers.npy
   python -m meetings.infer nano input.wav dictation.json --dictation

Use a mono 16 kHz WAV file. Supply one row of eight independent probabilities
per 10 ms as a NumPy array, with zeroes in unused columns. Column zero becomes
speaker 1. Overlap can activate multiple columns. For the reference diarizer,
obtain the library and model in `the recipe <research/RECIPE.rst>`_ and run::

   python -m meetings.infer nano input.wav meeting.json --nemotron "$LIB" "$GGUF"

The first run downloads the pinned base model. Use ``--local /path/to/snapshot``
for offline operation, ``--weights FILE`` for a custom adapter and ``--batch 2``
to reduce peak memory. Output paths must be new. Each meeting row contains
``[midpoint_seconds, speaker_number, token, start_seconds, end_seconds]``.
This research decoder returns lowercase scoring tokens. It discards punctuation.
Speaker numbers are local to the recording. Run one request per instance at a time.

Results
-------

On 16 additional NOTSOFAR recordings, with identical single-channel audio and
diarizer output, both adapters improved speaker-aware transcription. Lower is
better. Values are percentages pooled by reference word count.

=============================  ======  =========  =================
System                            WER  Raw cpWER  Normalized cpWER
=============================  ======  =========  =================
Nano base                       29.67     34.35              32.31
Nano mixed                      26.09     24.35              21.95
2B base                         28.61     33.35              31.43
2B adapted before retry         25.09     23.23              21.13
2B adapted with retry           24.95     23.05              20.94
Multi-Talker Parakeet 0.6B      30.05     25.42              23.45
=============================  ======  =========  =================

The 16 recording IDs were excluded from our adapter training and earlier
development set. All 12 speakers had appeared in previous evaluations.
Upstream pretraining exposure is unknown. These results cover a subset of
one corpus. The Parakeet numbers come from our local run.

The paired 95% bootstrap interval for the normalized cpWER difference versus
Parakeet was −2.55 to −0.49 percentage points for Nano and −3.55 to −1.46 for
2B. Nano's raw cpWER difference included zero (−2.29 to +0.08).
The original Nano run used FP32 adapter parameters. The exported FP16 weights
are rounded from that checkpoint. The 2B tensors exactly match the FP16
round-trip used for evaluation.

Development results show where the method struggles. Each cell gives
chronological WER / normalized cpWER in percent.

=================  =============  =============  =============  =============  =============
Development set    Nano base      Nano mixed     2B base        2B adapted     Parakeet
=================  =============  =============  =============  =============  =============
AMI test (16)      21.07 / 21.44  18.86 / 14.94  21.31 / 21.65  17.28 / 13.12  22.76 / 14.42
AMI dev (3)        18.65 / 19.70  16.84 / 14.25  18.55 / 19.29  14.66 / 11.66  20.67 / 13.40
ICSI (8)           19.69 / 21.92  19.83 / 18.51  19.03 / 21.15  20.74 / 20.07  18.55 / 15.48
NOTSOFAR (22)      32.78 / 36.06  29.98 / 25.97  31.37 / 34.95  28.43 / 23.65  34.68 / 27.34
DiPCo (5)          37.93 / 37.15  44.48 / 36.10  35.94 / 35.04  43.93 / 35.62  49.13 / 45.62
Pooled (54)        24.30 / 25.51  22.66 / 18.84  23.96 / 25.18  21.32 / 17.23  26.35 / 19.11
Equal corpus mean  27.82 / 29.11  28.24 / 23.87  26.86 / 28.15  27.54 / 23.08  31.24 / 25.69
=================  =============  =============  =============  =============  =============

The equal-corpus mean combines both AMI rows before averaging.
AMI dominates pooled counts. Both adapters increased equal-corpus chronological
WER. Distant dinner conversations remain difficult, especially when words
leak into multiple speaker streams. Parakeet led on ICSI. Four ICSI excerpts
share speakers with Nano training. These recordings informed development.

On all 106 English dictation clips from one reader, clean base-model WER was
7.99% raw / 6.86% normalized for Nano and 7.29% / 6.16% for 2B.
The meeting adapters were disabled for this control.

Reproduce and reuse
-------------------

* Run ``python research/report.py`` with NumPy to rebuild rates and confidence
  intervals from the 420 rows in ``research/counts.csv`` and dictation totals.
* See `the training and evaluation recipe <research/RECIPE.rst>`_ for data
  sources, versions, commands, selection rules and limitations.
* Run ``python research/package.py dist`` to verify both files and create
  separate local Hugging Face bundles. Each bundle includes a Hub model card. Pass ``--weights adapter.safetensors`` from its root.
  The packaging command only writes local files.

Code and adapter weights use Apache-2.0. External models, software and datasets
retain their own terms. This repository includes no recordings, transcripts,
speaker embeddings, base checkpoints or diarization weights.
