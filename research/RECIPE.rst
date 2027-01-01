Training and evaluation recipe
==============================

Run commands from the checkout root with Python 3.13, requirements.txt,
curl and libopus.so.0. Reference inference used Linux, CUDA and BF16.
The original scoring environment used NumPy 2.6.0 and the model environment
used 2.5.5. Use separate scratch directories for each split.

How the adapter works
---------------------

A frozen transcriber can recognize a mix and still assign a word to the
wrong person. We decode once per active speaker in multi-speaker windows.
The waveform stays mixed. Only the diarizer supplies activity at inference.

* In meetings/adapter.py the subsampler output x becomes
  ``x + W2(SiLU(W1(x * p)))``. Both linear layers include bias. The hidden
  width is 768. The second layer starts at zero.
* Rank-8 updates at unit scale affect query and value projections in odd
  zero-based encoder self-attention layers and all decoder cross-attention
  layers. Up projections start at zero. Residuals are computed in FP32.
  Disabling the target also disables all low-rank updates.
* Pad the 10 ms probability track with four leading and twelve trailing
  zeroes. Average groups of eight and truncate to the subsampled sequence.
* meetings/post.py cuts windows up to 10 seconds long. After 5.8 seconds it
  prefers a late silent frame with little nearby speech. Each speaker needs
  at least ten frames above 0.5. Groups can include sequential speakers.
* meetings/infer.py uses English verbatim decoding, zero dither, 88 generated
  tokens maximum and word alignment. Frozen words go to the best overlapping
  turn after an 80 ms backward shift. In multi-speaker windows target decodes
  replace the frozen transcript. Keep a word with supporting activity within
  80 ms or an identical frozen word within 400 ms. For 2B, a phrase of 1–12
  tokens repeated at least four times across at least eight words can trigger
  replacement by the less repetitive frozen speaker stream before filtering.
  The original batch sizes were eight for Nano and 24 for 2B.

Rebuild the benchmarks
----------------------

Obtain the shared library from `NeMo-Speech.cpp v0.4.0
<https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.4.0>`_.
We used the Linux x86-64 Vulkan distribution. Keep its adjacent libraries.
Set LIB to the absolute path to libnemo_speech_asr_c.so. Set GGUF to
`Nemotron-3-Diarization.q8_0.gguf
<https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/Nemotron-3-Diarization.q8_0.gguf>`_
(SHA-256 08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1).
The model uses OpenMDW 1.1. The runtime has its own Apache-2.0 notices.
Both are external dependencies. meetings/diarize.py uses v3-offline.

::

   python research/report.py
   python research/fetch.py data/fresh fresh
   python -m meetings.evaluate nano data/fresh nano.json --nemotron "$LIB" "$GGUF"
   python -m meetings.evaluate 2b data/fresh 2b.json
   python -m meetings.evaluate nano data/fresh dict-nano.json --dictation
   python -m meetings.evaluate 2b data/fresh dict-2b.json --dictation
   python research/fetch.py data/dev dev
   python -m meetings.evaluate nano data/dev dev-nano.json --dev --nemotron "$LIB" "$GGUF"
   python -m meetings.evaluate 2b data/dev dev-2b.json --dev

The first evaluation caches 10 ms posteriors. Reuse that directory only for
the same audio, codec and diarizer. The second model consumes the same cache.
Use new output filenames for repeated runs. Pass --weights with the adapter
file path when using a single-model bundle. Evaluation writes error counts.

The comparator requires NVIDIA NeMo ASR 3.1.0 in a separate environment and
the official `Multi-Talker Parakeet checkpoint
<https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1/tree/8749fc71fd6e2d88ef230159bbf2aea69b524ee1>`_.
Set PARA to the downloaded .nemo file. Use the same cached activity::

   python -m meetings.evaluate parakeet data/fresh para.json --local "$PARA"
   python -m meetings.evaluate parakeet data/dev dev-para.json --dev --local "$PARA"

meetings/parakeet.py uses a BF16 encoder, greedy RNN-T decoding and a 70-frame
cache. It averages groups of eight activity frames, thresholds at 0.5 and
retains 1.12-second chunks with activity in the current or preceding chunk.
This follows `NVIDIA's multitalker example
<https://github.com/NVIDIA-NeMo/NeMo/blob/main/examples/asr/asr_cache_aware_streaming/speech_to_text_multitalker_streaming_infer.py>`_.
We used the `Nemotron Transcribe report
<https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf>`_
as a design reference. The table compares our own runs under shared scoring.

Splits and metrics
------------------

research/splits.json pins training pools, exposure, checkpoint selections,
earlier recording IDs and the original Nano rank selection rule. The 16 new
NOTSOFAR recordings were reserved for Nano's comparison. We evaluated 2B on
the same recordings later, after seeing Nano's results. Keep these recordings
out of tuning. The 54 earlier recordings were used during development.

* AMI covers 16 complete test sessions and three full development sessions.
  All use the mono headset mix. The three development recordings used PCM.
  Other meeting inputs pass through 32 kb/s mono Opus with 20 ms frames and
  encoder delay removed. ICSI uses minutes 5–15 of eight interaction mixes.
* NOTSOFAR uses the 240825.1 evaluation set, sc_meetup_0/ch0.wav and word
  timings. DiPCo uses minutes 5–15, channel 1, U04 for S03 and S06, U01 for
  S01, S07 and S08. Remove bracketed annotations and interpolate words evenly
  across utterances. DiPCo chronology is consequently approximate.
* Dictation uses all 106 en-dictation speech clips (73 standard, 17 noise,
  16 whispered), excluding ten generated nonspeech controls. Decode clean
  with 384 tokens per chunk and reassemble using the processor chunk index.
* meetings/score.py lowercases, retains internal apostrophes, removes tags
  and orders tokens by segment midpoint. WER is edit distance on that stream
  divided by reference length. Simultaneous words make this order ambiguous.
  For cpWER concatenate by speaker, pad with empty streams and minimize total
  edit distance using Hungarian assignment. Normalized cpWER applies Whisper
  English normalization per stream before assignment. It measures anonymous
  speaker attribution and transcription together. It cannot verify names.
* counts.csv stores error counts under wer, cp and normalized_cp. Divide the
  first two by n and the last by normalized_n. Dictation uses err/n and ne/nn.
  Pool numerators and denominators before division. report.py also gives an
  unweighted mean of the four development corpus rates. It resamples paired
  recordings 20,000 times with seed 938237 for percentile intervals. Repeated
  speakers may induce dependence between recordings.

Train from the frozen base
--------------------------

The base revisions are in meetings/adapter.py and the two adapter.json files.
Use a large scratch volume. The 2B run needs AMI and the first LibriSpeech
pool. Nano additionally needs ICSI, more LibriSpeech and gated otoSpeech.
Install PyArrow for preprocessing::

   python -m pip install pyarrow==27.0.0
   python research/fetch.py data/train 2b
   python research/libri.py data/train --first-only
   python -m meetings.train 2b data/train runs/2b --nemotron "$LIB" "$GGUF"

For Nano, accept the dataset's access terms and download the four tar files
from data/train in the pinned otoSpeech revision below. Place shard-000017.tar,
shard-000074.tar, shard-000119.tar and shard-000150.tar in data/train.
The preparation pass runs the frozen 2B teacher locally::

   python research/fetch.py data/train nano
   python research/libri.py data/train
   python -m meetings.oto data/train
   python -m meetings.train nano data/train runs/nano --nemotron "$LIB" "$GGUF"

Use a new run directory. The final adapter.safetensors is the inference file.
Intermediate files are FP32 training states. meetings/train.py implements
the schedule. The base remains in evaluation mode. Only the speaker network
and rank matrices receive gradients. AdamW uses weight decay 0.001 and a
global gradient norm cap of 1. Mask prompt and padding labels. Each pair of
rates below lists speaker network first, rank matrices second.

1. Seed 4302. Train 400 updates on the original 27 AMI sessions with five
   multi-speaker windows and one unrestricted window, one target each.
   Peak rates 0.001 / 0.00045. Match predicted activities to training RTTM
   with maximum total overlap. Use reference windows and word midpoints.
2. Seed 29833. Draw two eight-second mixtures per update for 8,000 updates
   from the 14 clean/train.100 shards. Use clips lasting 1.4–6.5 seconds,
   distinct speakers, randomized positions and levels, and noisy smoothed
   energy masks. The 1/2/3 speaker ratio is 1:3:6. Peak rates 0.00025 /
   0.00009. Then train 2,000 AMI updates, two multi-speaker plus one
   unrestricted window, rates 0.00032 / 0.00014. Reset optimizer state
   and reseed to 38433 at step 8601. Average the five saved checkpoints
   with lowest teacher-forced target token loss on the three AMI validation
   meetings. Replay uses the recorded indices in scale_average.
3. Nano alone starts from the rounded scale checkpoint. Seed 81941.
   Train 8,000 more two-mixture updates at 0.00012 / 0.000055, using every
   fourth shard up to eight each from clean/train.360 and other/train.500.
4. Seed 48319. Add 15 AMI sessions. Train 1,000 updates at 0.00016 /
   0.00007 for 2B or 0.00022 / 0.000095 for Nano. Average steps 200,
   400, 600, 800 and 1000. This completes 2B. Round Nano through FP16.
5. Nano only, seed 80231. Shuffle eligible ten-second windows across 103
   AMI and 57 ICSI recordings. Train on four distinct windows and two
   targets each per update for 4,000 steps (44.44 distinct hours).
   Expand each word edge randomly by 20–120 ms and smooth with a 30 ms
   Gaussian. Rates 0.00010 / 0.000045. Average steps 2400 through 4000
   every 400. broad_windows records the actual exposure per recording.
6. Nano only, seed 55134. Screen the first 1,800 ten-second windows in
   shard order from 20 English otoSpeech conversations. Skip redactions,
   low activity, low contrast and correlated channels. Of 1,413 eligible
   windows, 981 passed both isolated-track 2B pseudo-label filters. Use 500,
   plus 250 AMI and 250 ICSI windows. mixed.csv stores the exact selections
   and two target indices per window. For oto the zero-based window index
   refers to the eligible stereo array. For the other corpora it is the
   ten-second offset in the recording. Train 250 updates of two otoSpeech,
   one AMI and one ICSI window each. Rates 0.000075 / 0.000033. Average
   every 50 steps. Other otoSpeech training runs are outside this lineage.

A rank-352 Nano experiment worsened the four-corpus development mean by
0.33 normalized cpWER points and 0.18 WER points. See rank.json, ordered
as WER, raw cpWER, normalized cpWER. We kept rank 8. Selective repetition
retry helped 2B by 0.19 normalized cpWER points on the additional recordings.

This is a portable reconstruction of the training recipe. The original runs
used cached features, fixed-shape CUDA graphs and multiple machines. This
implementation rebuilds features and uses eager execution. Precision,
ordering, kernel choices and regenerated teacher labels can affect results.
The recorded scores refer to the historical checkpoints. Full training
and benchmark inference have yet to be repeated from this checkout.

Sources and credit
------------------

* Carletta et al., `AMI <https://groups.inf.ed.ac.uk/ami/corpus/>`_, manual
  annotations 1.6.2. Janin et al., `ICSI <https://groups.inf.ed.ac.uk/ami/icsi/>`_,
  ICSI Plus NXT. Audio mirrors and hashes are pinned in research/fetch.py.
  Horiguchi et al., `Can We Really Repurpose Multi-Speaker ASR Corpus for
  Speaker Diarization? <https://arxiv.org/abs/2507.09226>`_, ASRU 2025,
  `forced alignments <https://github.com/nttcslab-sp/diar-forced-alignment/tree/9527b7c64846fb38316a610f32e9d3466bd6d8b7>`_.
* Panayotov et al., `LibriSpeech <https://www.openslr.org/12/>`_,
  `Parquet revision <https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1>`_.
  otoearth, `otoSpeech <https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h/tree/2414bdaaa9c9ea8e189f5baae4b736a0fa3a759e>`_
  (gated). Audio was cropped, mixed, resampled and pseudo-labeled locally.
* Microsoft, `NOTSOFAR <https://huggingface.co/datasets/microsoft/NOTSOFAR/tree/ba8fd0f034ce185fe4d24f47e53b4b8194795f07>`_.
  Harras Mansoor, Muhammad Wisal, Hassan Bhatti and Masood Shakir,
  `Streaming Dictation ASR <https://huggingface.co/datasets/hey-lemon/streaming-dictation-asr/tree/1aa347ee84acd5f8c83e8d0e23532c2e170062b6>`_.
  These corpora use `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
* Van Segbroeck et al., `DiPCo <https://huggingface.co/datasets/huckiyang/DiPCo/tree/e2b29d3d0d88692c744feb15e290f7316b68014e>`_,
  CDLA-Permissive-1.0. Consult each source for access and reuse terms.
