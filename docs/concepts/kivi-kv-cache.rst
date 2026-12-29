KIVI KV cache
=============

AReno provides an opt-in KIVI KV cache for CUDA rollout. It stores the
attention keys and values of decoded tokens as asymmetric 2-bit or 4-bit
codes, following `KIVI <https://arxiv.org/abs/2402.02750>`_, while model
weights, training, and checkpoints are unchanged. The default model-dtype KV
cache is used unless the option is set. The option belongs to the engine
runtime configuration; ``areno train`` and ``areno serve`` do not expose it as
a command-line flag yet.

Storage representation
----------------------

KIVI quantizes keys and values along different axes because their outliers
differ: key outliers concentrate in a few channels, value errors matter per
token.

- Keys are quantized **per channel**: each channel of a group of ``G``
  consecutive tokens shares one FP16 scale and zero point.
- Values are quantized **per token**: each group of ``G`` consecutive channels
  of one token shares one FP16 scale and zero point.
- Codes use round-to-nearest min/max quantization and are packed
  ``8 // bits`` per byte. Scales and zeros saturate at the FP16 range.

The scheduler's paged block table is unchanged: each paged block stores codes
and metadata instead of model-dtype rows, so ``G`` must divide
``runtime.kv_block_size``. The most recent tokens of each sequence stay in
full precision in a per-sequence residual ring owned by the rollout slot.

Residual window
---------------

With residual length ``R`` and group size ``G``, a sequence holding ``n``
tokens stores positions ``[0, q(n))`` quantized and ``[q(n), n)`` in its ring,
where ``q(n) = max(0, floor((n - 1 - R) / G) * G)``. Every new token therefore
attends to at least ``R`` preceding tokens in full precision. The ring holds
``R + G`` entries; when ``n - R`` reaches a positive multiple of ``G`` during
decode, the oldest ``G`` ring tokens are quantized into their paged block
before the new token reuses their ring entries.

Prefill attention over fresh prompt tokens runs at full precision with the
regular attention backend, after which completed groups are quantized. A
prefill chunk that extends an already cached sequence (chunked prefill or a
multi-turn continuation) reads the cached prefix through a bounded per-row
dequantization, then attends with the backend's dense kernel; on the native
backend with BF16, or with FP16 ``head_dim = 128`` on tested Turing
(``sm_75``) GPUs, that is the paged kernel the model-dtype cache uses for the
same case. Decode runs a fused kernel that dequantizes paged tiles in
registers and never materializes a model-dtype copy of the cache.

Rollout keeps the log-probabilities produced by the KIVI attention that was
actually used for sampling. Training recomputes log-probabilities with the
model-dtype forward as usual, so ``train/logp_abs_diff_mean`` includes the KV
quantization error.

Memory and numerical behavior
-----------------------------

Per token and KV head with a 128-channel head and ``G = 32``, the model-dtype
cache uses 512 bytes for K and V. KIVI-2 stores 96 bytes (64 bytes of codes and
32 bytes of scales and zeros), about 81% less; KIVI-4 stores 160 bytes, about
69% less. Each rollout slot additionally keeps ``R + G`` full-precision tokens
in its ring, which is constant in the context length. The scheduler still
reserves the same number of paged blocks, so the saving appears as lower KV
memory at a fixed concurrency or as headroom for more concurrent sequences or
longer contexts.

Quantization changes the attention scores and outputs, so generated tokens can
differ from a model-dtype run. On Qwen3-0.6B, KIVI-4 kept GSM8K accuracy and
long-context perplexity within noise of the model-dtype cache and trained GSPO
to the same reward, while KIVI-2 with ``R = 128`` lost several points of GSM8K
accuracy and fell 0.1 behind in GSPO reward; a 512-token residual window
recovered its GSM8K accuracy and kept its GSPO reward within 0.04.
These GSPO runs predate #704, which forms GSPO's ratio against the rollout
log-probabilities: KIVI sequences then fall mostly below GSPO's default clip
band, where the clip drops the gradient of negative-advantage sequences.
``examples/kivi/README.md`` reports these measurements with the commands that
produce them. Validate quality on the target task before switching a workload
to 2-bit.

Configuration
-------------

Engine runtime options (``areno.engine.config.RuntimeConfig``):

``kv_cache_dtype``
   ``"auto"`` (default, model dtype), ``"kivi2"`` or ``"kivi4"``.
``kivi_group_size``
   Tokens per key group and channels per value group, a power of two of at
   least 32. Default 32.
``kivi_residual_length``
   Full-precision recent tokens ``R``. Default 128.

The CUDA SDK forwards its ``runtime`` dictionary to the engine:

.. code-block:: python

   from areno import Trainer
   from areno.api.config import CudaConfig

   trainer = Trainer(
       1,
       "/path/to/Qwen3-0.6B",
       custom_config=CudaConfig(
           runtime={"kv_cache_dtype": "kivi4", "kivi_group_size": 32, "kivi_residual_length": 128},
       ),
   )

``examples/kivi/train_seeded.py`` passes the same options to an otherwise
unchanged ``areno train`` command line.

Supported configurations and fallback
-------------------------------------

KIVI storage covers dense decoder models whose attention layers use the shared
full-causal ``CausalSelfAttention`` module; currently the ``qwen3`` family.
The runtime warns with a ``RuntimeWarning`` and keeps the model-dtype cache
(``kv_cache_dtype="auto"``) for other model families, speculative decoding,
non-CUDA devices, head dimensions that are not a power of two divisible by the
group size, and group sizes that do not divide the KV block size.

When the KIVI cache is allocated, the engine logs one line with its settings
and size, for example
``KIVI KV cache: dtype=kivi4 group_size=32 residual_length=128 blocks=1281 slots=129 bytes=14120386560``.
A run without that line used the model-dtype cache.

FP16 and Turing (T4 / sm_75) behavior
-------------------------------------

Because KIVI stores FP16 scales and zeros, rounding a scale up for finite
extreme inputs (``[-65504, 65504]``) can reconstruct ``65536`` in FP32 at the
largest quantization code (``3 * 43680 - 65504`` for 2-bit and
``15 * 8736 - 65504`` for 4-bit). Narrowing that value directly to FP16
overflows to ``inf`` and propagates ``NaN`` through attention. When the cache
ring dtype is ``torch.float16``, both ``dequantize_blocks`` and the Triton
decode kernel clamp reconstructed quantized K/V values to ``[-65504, 65504]``
before narrowing; BF16 paths are unchanged.

On the native attention backend, FP16 cached-prefix prefill enables
``_paged_prefix_attention`` only for the tested ``sm_75`` (Tesla T4),
``head_dim = 128``, valid GQA, matching device/dtype, and ``int32`` prefix and
block-table geometry; all other shapes keep the per-row tail path.

Measured on a single **Tesla T4** (``sm_75``, 14.56 GiB VRAM, 48 KiB shared
memory/block, Linux x86_64, PyTorch ``2.11.0+cu130``, Triton ``3.6.0``) with
FP16, ``head_dim = 128``, ``G = 32``, and ``R = 128`` (``Qwen3-0.6B`` loaded
from ModelScope with a temporary FP16 ``config.json``):

.. list-table:: Single-T4 FP16 before/after summary (``M+P`` vs ``M+P+patch``)
   :header-rows: 1

   * - Workload
     - Baseline (``M+P``)
     - Patched (``M+P+patch``)
     - Notes
   * - Extreme K/V reads (2/4-bit, raw FP32 ``65536``)
     - Non-finite (``inf`` / ``NaN``) in all 4 cases
     - Finite (``65504.0``) in all 4 cases
     - K max abs err ``0.0``; V ``<= 0.115`` (``~2.8e-4`` rel)
   * - Operator ``700 + 333`` prefix, ``kivi2`` (``Hq=16, Hkv=8``)
     - ``70.584 ms`` CUDA, ``67.69 MiB`` peak (tail path)
     - ``33.172 ms`` CUDA, ``54.71 MiB`` peak (paged path)
     - ``2.13x`` faster, ``-19.2%`` peak, rel err ``2.45e-4``
   * - Operator ``700 + 333`` prefix, ``kivi4`` (``Hq=16, Hkv=8``)
     - ``70.363 ms`` CUDA, ``76.24 MiB`` peak (tail path)
     - ``32.688 ms`` CUDA, ``63.48 MiB`` peak (paged path)
     - ``2.15x`` faster, ``-16.7%`` peak, rel err ``3.52e-4``
   * - ``Qwen3-0.6B`` ``700 + 333`` chunk, ``kivi2`` (28 layers)
     - ``7688.29 ms`` CUDA, ``1534.14 MiB`` peak, ``66.5 MiB`` KV
     - ``6650.37 ms`` CUDA, ``1522.86 MiB`` peak, ``66.5 MiB`` KV
     - ``-13.5%`` vs baseline, ``-11.8%`` vs ``auto`` (``7536.41 ms``)
   * - ``Qwen3-0.6B`` ``700 + 333`` chunk, ``kivi4`` (28 layers)
     - ``7944.82 ms`` CUDA, ``1555.14 MiB`` peak, ``87.5 MiB`` KV
     - ``6663.33 ms`` CUDA, ``1543.86 MiB`` peak, ``87.5 MiB`` KV
     - ``-16.1%`` vs baseline, ``-11.6%`` vs ``auto`` (``1632.80 MiB`` peak, ``168.0 MiB`` KV)

On the same T4 environment, ``pytest tests/test_kivi_kv_cache_cuda.py -k fp16 -rs``
passed ``10/10`` (``0`` skipped), including scheduled prefill and eager vs.
CUDA-graph decode parity on a small FP16 ``qwen3`` (``D = 128``) model, and
the focused CPU suite passed ``237/237``.

**Uncovered conditions:** BF16 hardware regressions were not executed on T4
and still require a BF16-capable GPU; the FP16 paged-prefix gate does not
cover non-``sm_75`` GPUs, head dimensions other than 128, or model families
outside ``qwen3``.

Validation
----------

``tests/test_kivi_kv_cache_cpu.py`` covers configuration, fallbacks, residual
bookkeeping, prefill planning, FP16 saturation vs. BF16 preservation, and FP16
prefix dispatch guards. ``tests/test_kivi_kv_cache_cuda.py`` compares
the kernels with an independent PyTorch reference: stored codes and metadata,
decode attention on the same quantized tensors at BF16 tolerance for 1024,
4096 and 8192 cached tokens across residual boundaries, chunked prefill, FP16
extreme reads and scheduled Qwen3 CUDA-graph replay, slot reuse, storage
release on clear and cache size.
``examples/kivi/README.md`` reports memory, decode speed, generation quality,
long-context rollouts and a three-seed GSPO comparison against the
model-dtype cache, with the harnesses in ``examples/kivi/`` that produce them.
