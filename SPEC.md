# `uncertain` — specification

The C/CUDA Bayesian GPT-2 trainer in this repository, importable from Python as
a PyTorch extension.

**Nothing in this document was verified by execution.** No build was run, no
binary was run, no training step was run — by explicit instruction, because the
GPU is out for service and the repository is being read for a paper's artifact
section. Every claim below is labelled:

| Label | Meaning |
|---|---|
| **[source]** | Reasoned by reading the code. Not run. |
| **[preproc]** | Confirmed by running the C preprocessor only (`cpp -E`), which resolves includes and expands macros. It does **not** type-check, compile, link or execute anything. |
| **[unverified]** | Neither of the above. Belongs to §8. |

The single most important section is **§7, the verification checklist**. It is
written for someone who has never seen this repository.

---

## 1. What this is, in one paragraph

`uncertain` moves the existing trainer across a language boundary. It ports
nothing. `uncertain/_C.cu` `#include`s the four arm `.cu` files verbatim, and
the only thing those files do differently is compile out their `main()`.
Everything that used to be in `main()` — the buffers, the loop body, the loader,
and the lifetime of all of it — is lifted into a C++ class that Python owns. The
kernels, the four optimizers, the forward/backward, the dataloader, the
checkpoint format and the uncertainty harness are the same code, launched in the
same order, with the same arguments. **[source]**

The standalone binaries and every `make` target keep working. **[preproc]**

---

## 2. The public API

Import: `import uncertain`. Requires `torch` and an NVIDIA GPU at run time,
`nvcc` at install time. fp32 only.

### 2.1 `uncertain.Trainer`

```python
uncertain.Trainer(
    method,                    # "bbb" | "vadam" | "lowrank" | "ensemble"
    data,                      # str: path to an llm.c-format .bin
    *,
    val_data=None,             # str | None
    n_layer=6,                 # int
    n_head=6,                  # int
    n_embd=384,                # int   n_embd // n_head must == 64
    vocab_size=None,           # int | None -> the data file's header
    batch_size=4,              # int   B
    seq_len=64,                # int   T
    max_seq_len=1024,          # int   width of the learned position table
    lr=1e-4,                   # float
    beta1=0.9, beta2=0.999,    # float
    eps=1e-8,                  # float
    weight_decay=0.0,          # float
    init_std=0.02,             # float
    seed=20240520,             # int   Philox key for weight sampling
    device=None,               # int | None -> torch.cuda.current_device()
    fixed_batch=False,         # bool  the binaries' `overfit` mode
    validate_data=True,        # bool  scan the .bin for out-of-vocab ids
    **arm_specific,            # see below; wrong-arm keywords raise TypeError
)
```

Arm-specific keyword arguments. Passing one that does not belong to `method`
raises `TypeError` rather than being silently ignored:

| `method` | keyword | default | meaning |
|---|---|---|---|
| `bbb` | `sigma_prior` | `0.1` | prior std |
| `bbb` | `kl_weight` | `None` | `None` → derive `1/N`; `0` disables the prior term |
| `bbb` | `rho_init` | `-5.0` | `softplus(-5) ≈ 0.0067` |
| `vadam` | `lam` | `None` | `None` → derive `1/init_std**2` (= 2500 at 0.02) |
| `vadam` | `s0` | `0.0` | second-moment init; 0 → step-1 sigma is exactly the prior |
| `lowrank` | `rank` | `8` | must be in `uncertain.supported_ranks()` |
| `lowrank` | `lam` | `100.0` | prior precision |
| `lowrank` | `kl_weight` | `None` | as `bbb` |
| `lowrank` | `lr_var` | `1e-5` | separate lr for the variance group (`A`, `rhod`) |
| `lowrank` | `a_init` | `1e-4` | scale of `A` at init |
| `lowrank` | `dvec_init` | `1e-3` | `softplus(rhod)` at init |
| `ensemble` | `seeds` | `[1337, 2337, 3337, 4337, 5337]` | read from `train_ensemble.cu` |
| `ensemble` | `steps_per_member` | `100` | where one member ends and the next begins |

`kl_weight=None` with `fixed_batch=True` resolves to `0`, matching the binaries'
overfit mode, which runs with the prior term off. **[source]**

#### Methods

| Method | Returns | Notes |
|---|---|---|
| `step()` | `float` — mean NLL over the batch, nats | One training step. Blocks, as the binaries do. |
| `stats()` | `dict`: `kl`, `sigma_mean`, `sigma_min`, `sigma_max` | The arm's stats kernel + host reduction. **Not** run inside `step()`. Zeros for `ensemble`, which samples nothing. |
| `log_line(nll)` | `str` | The binaries' per-step line, the format `scorecard.c` parses. |
| `evaluate(batches=2, samples=None, split=None, full=False)` | `EvalResult` or `dict` | See §2.2. |
| `parameters()` | `dict[str, torch.Tensor]` | Zero-copy CUDA views of the variational parameters. |
| `buffers()` | `dict[str, torch.Tensor]` | Zero-copy views of optimizer state, gradients, the current weight sample. |
| `named_tensors(which)` | `dict[str, torch.Tensor]` | Named, correctly-shaped views into one full-size buffer, e.g. `t.named_tensors("mu")["h0.attn.qkv.weight"]` → `(C, 3C)`. |
| `save(tag=None)` | `None` | `ckpt_save` into `./runs`, the binaries' format and naming. |
| `load(steps, tag=None)` | `int` | `ckpt_load` from `./runs`. Parameters only — see §2.3. |

#### Read-only properties

`step_idx`, `last_step_ms`, `n_params`, `n_act`, `train_tokens`, `config`
(dict), `device`, `total_steps` (`-1` = open-ended), `hyperparams` (dict), and
the arm-specific `kl_weight`, `lam`, `rank`, `bayesian_params`, `members`,
`current_member`, `seeds`. Arm-specific ones raise `AttributeError` on the wrong
arm.

What each arm exposes in `parameters()` / `buffers()`:

| arm | `parameters()` | `buffers()` |
|---|---|---|
| `bbb` | `mu`, `rho` | `w`, `dw`, `dmu`, `drho`, `m_mu`, `v_mu`, `m_rho`, `v_rho` |
| `vadam` | `mu`, `s` | `m`, `w`, `dw` |
| `lowrank` | `theta`, `A`, `rhod` | `w`, `dw`, `m`, `v`, `mA`, `vA`, `md`, `vd`, `z` |
| `ensemble` | `member0` … `memberE-1` | `m`, `v`, `dw` |

### 2.2 `evaluate`

```python
nlpd, ece, ale, epi = t.evaluate()                       # EvalResult, 4 fields
d = t.evaluate(batches=64, samples=8, split="val", full=True)   # dict
```

This calls `uq_evaluate` in `gpt2_kernels.cuh` — the harness all four arms
already share — with this arm's own `uq_sample_fn`. The extension contributes
buffers and nothing else, so a number computed here and the same number computed
by `./train_bnn_gpu eval` come off the same arithmetic on the same draws.
**[source]**

Per token, in nats (ECE is a probability):

```
nlpd       -log p_bar(y)          p_bar = (1/S) sum_s p_s   (PROBABILITIES mixed)
ece        expected calibration error, 15 bins on argmax confidence
aleatoric  (1/S) sum_s H[p_s]
epistemic  (1/S) sum_s KL(p_s || p_bar)
```

`total = aleatoric + epistemic` is exact algebra for any `S` and any sampler.
The harness asserts it at `1e-5` and `evaluate()` **raises** `RuntimeError` if it
fails — a violation can only mean the predictive probabilities are wrong. The
same run also sweeps an OOD set of uniform-random token ids; `full=True` returns
`epistemic_ood`, which must exceed `epistemic`.

`full=True` keys: `nlpd`, `ece`, `aleatoric`, `epistemic`, `epistemic_ood`,
`total`, `nlpd_single`, `identity_err`, `positions`, `positions_ood`, `samples`,
`samples_fixed_by_arm`, `split`.

**`samples` is ignored for `ensemble`**, whose S *is* its trained member count;
a `RuntimeWarning` says so. Comparing arms at equal S equalizes inference cost,
not the cost of obtaining the samples. Do not report it as if it did.

`split` is a label carried onto every number, because the harness refuses to
leave it unstated. Default: `"val"` when the Trainer was given `val_data`,
`"train-tail"` when it was not — in that case evaluation reads the training
stream from where training has got to, which is text training has not seen but
is *not* a held-out split.

Evaluating does not disturb training: the data cursor and the current batch are
both saved and restored, and the draws come from `UQ_EVAL_SEED`, a Philox stream
disjoint from every training stream. **[source]**

### 2.3 Module-level

| Name | Meaning |
|---|---|
| `uncertain.selftest() -> int` | `uq_selftest`: three cases with known answers, checked to 1e-12. **Pure host arithmetic — no GPU, no data, no model.** Returns the failure count. |
| `uncertain.supported_ranks() -> list[int]` | `[1, 2, 4, 8, 16, 32]` as shipped. |
| `uncertain.default_ensemble_seeds() -> list[int]` | Read from `SEEDS` in `train_ensemble.cu`. |
| `uncertain.load_checkpoint(path) -> (ndarray, meta)` | Reads the 8-int-header format `ckpt_save` writes. |
| `uncertain.read_bin_header(path) -> dict` | `magic`, `version`, `tokens`, `vocab`. |
| `uncertain.METHODS`, `METHOD_SOURCE` | The four arms and the file each lives in. |
| `uncertain.HEAD_SIZE` | 64. `n_embd // n_head` must equal it. |
| `uncertain.MAX_ENSEMBLE_MEMBERS`, `ECE_BINS` | 5, 15. |
| `uncertain.DATA_TRAIN`, `DATA_VAL`, `DATA_TEST` | The paths compiled into the header. |

`load()` restores **parameters only**. AdamW moments were never in the
checkpoint format, so this puts a model in place to evaluate; it does not resume
a run. **[source]**

---

## 3. Method → source → algorithm

| `method` | Source file | Algorithm | Posterior over |
|---|---|---|---|
| `"bbb"` | `train_bnn_gpu.cu` | Bayes-by-Backprop (Blundell et al. 2015). `mu` and `rho` both free; `sigma = softplus(rho)` learned by backprop through the reparameterization; prior enters as a closed-form KL gradient. | all parameters |
| `"vadam"` | `train_bnn_vadam.cu` | Vadam (Khan et al. 2018). `sigma = 1/sqrt(N*s + lambda)` **derived** from Adam's second moment, never stored or learned; the prior is the `lambda*mu/N` term in the momentum update. | all parameters |
| `"lowrank"` | `train_bnn_lowrank.cu` | Low-rank + diagonal covariance. `Sigma = A A^T + diag(dvec^2)`, never formed; one shared `z ~ N(0, I_r)` per layer per pass couples the weights; KL via Woodbury with an `r x r` Cholesky. | **the four GEMM matrices only** — state this when comparing |
| `"ensemble"` | `train_ensemble.cu` | Deep ensemble (Lakshminarayanan et al. 2017). E independent deterministic models differing only in init seed. The control arm. | none — uncertainty is disagreement |

The kernels behind each are the arm file's own, unchanged. `uncertain` adds no
algorithm. **[preproc]** — the preprocessed library-mode output contains exactly
one definition of each shared kernel and all four arms' draw callbacks.

---

## 4. Design decisions

### 4.1 Why the trainer is the boundary, not the tensor op

The obvious PyTorch-shaped design is one `torch.autograd.Function` per kernel,
composable like any other op. That would destroy the thing this package exists
to ship.

`gpt2_forward` / `gpt2_backward` in `gpt2_kernels.cuh` are a single fused pass
over two flat slabs: one parameter vector and one activation vector, sliced by
`param_offsets()` / `act_offsets()`. Concretely, what decomposition would cost:

- **The slab becomes tensors.** Every op currently addresses `params + PBLK(p,
  l, qw)` — a pointer into one allocation. Autograd ops take and return
  `Tensor`s, so either every slice becomes a view whose lifetime autograd
  manages, or the parameters get copied. The Bayesian arms then lose the thing
  that makes them affordable: `k_bayes_sample` writes the whole 11M-element
  weight vector in **one** kernel launch, and `k_adamw` updates it in one more.
  Per-tensor, that is ~150 launches each.
- **The activation slab becomes allocations.** The backward pass relies on
  `+=` into pre-zeroed gradient buffers at known offsets — that is why one
  `cudaMemset` over `grads_acts` replaces per-op zeroing. Autograd would
  allocate and free per op, per step.
- **FlashAttention would be split from its neighbours.** `k_attention_forward`
  reads `qkv` in the layout `matmul_forward` just wrote. An autograd boundary
  between them is a materialization point.
- **Philox regeneration would break.** `eps` is never stored: the backward
  kernel regenerates the exact `eps` the forward used from `(seed, step, index)`.
  That works because forward and backward are one step with one step counter.
  Under autograd, "the step" is not a thing either side can name.

So the Python boundary is `step()`. **[source]**

This is also why there is no `nn.Module` wrapper and no optimizer protocol: the
arms *are* optimizers, and the update is fused into the same step.

### 4.2 Why `from_blob` rather than a copy

`parameters()` returns `torch::from_blob(ptr, {numel}, options)` views of the
live device buffers, with **no deleter**.

- **No device copy.** `mu` at the paper's configuration is 11,061,531 floats
  (44 MB). A checkpointing loop or an evaluation script that copies it every
  call pays that repeatedly, for data that has not moved.
- **The layout does not change.** The kernels index one flat vector by offsets
  from `param_offsets()`. A copy into per-tensor storage would either change
  that layout or need translating back, and the layout is the single source of
  truth every arm slices from.
- **Writes go through.** `t.parameters()["mu"].copy_(...)` writes the buffer the
  next `step()` reads. That is what makes `load()`, checkpoint surgery and
  sigma sweeps possible from Python at all.

**The cost, stated plainly: the tensor is a view and does not own or extend the
Trainer's memory.** Using one after the Trainer is garbage-collected reads freed
device memory. Clone anything you intend to keep. The no-deleter choice is
deliberate — a deleter would mean torch calling `cudaFree` on a pointer the
Trainer also frees. **[source]**

### 4.3 The `cublas_handle` global, and what would have gone wrong

`gpt2_kernels.cuh:87` was:

```c
static cublasHandle_t cublas_handle;
```

For a one-file binary that is exactly right: one translation unit, one handle,
`cublasCreate` in `main()`.

It stops being right the moment two arms are compiled into the same module.
`static` at file scope is **internal linkage**: every translation unit including
the header gets its own private copy. Four objects → four handles, of which at
most one is ever created. `matmul_forward` and `matmul_backward` — i.e. every
GEMM in the forward and backward pass — read whichever copy their own TU owns.
Nothing in the type system catches it and no symptom points at the header.

Two things were done:

1. **The header now routes every use through an inline accessor.**

   ```c
   inline cublasHandle_t &cublas_handle_ref(void) {
       static cublasHandle_t h = nullptr;
       return h;
   }
   #define cublas_handle (cublas_handle_ref())
   ```

   C++ guarantees a single instance of an inline function's local static across
   the linked image, so this is one handle per binary or shared object whatever
   the TU layout is. The macro keeps every existing call site spelled the same —
   `cublasCreate(&cublas_handle)`, `cublasDestroy(cublas_handle)`, and the two
   GEMM wrappers — so no arm file changed. **[preproc]** — the preprocessed
   output has zero unexpanded occurrences of the bare name in either mode.

2. **The extension compiles all four arms into ONE translation unit**, so the
   problem also cannot arise by construction. This was forced anyway: the
   header's fifteen `__global__` kernels have external linkage, and four objects
   each including it would be four definitions of `k_attention_forward` — a link
   error, or, had they been made `static` to dodge it, four silent copies of
   every kernel in the cubin.

Ownership is a **refcounted process singleton**: created by the first Trainer,
destroyed with the last. A Trainer cannot own it outright, because two Trainers
can be alive at once and the second must not be left holding a handle the first
destroyed.

**It is deliberately not torch's handle** (`at::cuda::getCurrentCUDABlasHandle`).
That handle follows torch's *current stream*, while every `<<<...>>>` launch in
this codebase goes to the legacy default stream. Borrowing it would put the
GEMMs on one stream and the elementwise kernels on another with nothing ordering
them. Today that is invisible, because torch's default current stream *is* the
legacy default stream — it would become a live data race the first time a user
wrote `with torch.cuda.stream(s):`. Owning the handle keeps all of it on the
default stream, exactly as the binaries have it. **[source]**

### 4.4 Model geometry at run time

Verified by reading all four arms: `Config` (`B, T, C, V, NH, maxT, L`) is a
plain runtime struct; `cfg.L` drives every block loop; `param_offsets` /
`act_offsets` compute every offset from it; `NBLOCKS` only supplies the default
in each `Config` literal inside `main()`. So geometry needed no redesign to
become constructor arguments. **[source]**

Two things are genuinely compile-time and are enforced as errors, not silently
worked around:

- **`n_embd // n_head` must be 64.** `HS` is a `#define` and
  `k_attention_forward` holds a whole head in `float qr[HS]` registers.
- **The low-rank rank.** See §4.5.

### 4.5 Low-rank rank as a run-time argument

`RANK` was a `#define` used for `__shared__ float zs[RANK]`, `float ar[RANK]`
registers and `#pragma unroll` bounds. Reading it from a variable would move
those arrays to local memory and kill the unroll — measurably the wrong trade in
an arm that already costs 52 ms/step.

Instead the rank-dependent definitions are now `template <int R>`: the kernels,
`chol_logdet_inv`, `lowr_build_layers` and `lowr_draw`. Inside an instantiation
`R` is a compile-time constant exactly as the macro was, so every unrolled
iteration survives. The binary instantiates `RANK`; the module instantiates the
list in `UNCERTAIN_LOWRANK_RANKS` (`1, 2, 4, 8, 16, 32`) and dispatches on the
constructor argument. An unsupported rank raises with the list and the
instruction to rebuild. **[source]**

### 4.6 The ensemble's `steps_per_member`

The one place an arm's structure shows through the API. `train_ensemble.cu`
trains member 0 to completion, then member 1, reusing **one** pair of AdamW
moment buffers. Interleaving the members under a single `step()` would need E
pairs — and this arm's memory footprint is a reported result. So `step()` walks
the members in the binary's order, resetting the moments and `ld.pos` at each
boundary, and `steps_per_member` (default 100, the binary's default) says where
the boundaries are. `total_steps == members * steps_per_member`; `step()` beyond
that raises. **[source]**

### 4.7 Errors, and not killing the interpreter

`CUDA_CHECK`, `CUBLAS_CHECK` and the loader called `exit()`. In a binary that is
correct. In a Python extension it terminates the user's interpreter with no
traceback and no chance to save anything. Both paths now go through
`UNCERTAIN_ABORT`, which is `exit(EXIT_FAILURE)` in a binary and
`throw std::runtime_error` in the module. **Every `printf` is unchanged, so the
binaries' output and exit status do not change.** **[preproc]** — the
preprocessed standalone output has zero `throw`; the library-mode output has
zero `exit`.

### 4.8 Init reproducibility

Each arm's `main()` seeds `srand(1337)` (`srand(seeds[e])` per ensemble member)
and fills with an inline Box–Muller loop. `host_normal_fill` in `_C.cu`
reproduces that loop character for character and is called in the same order, so
a Trainer's starting weights should be the binary's starting weights. The
ensemble initializes **all** members in the constructor rather than lazily,
which is equivalent because each member's init re-seeds and nothing else draws
`rand()` in between. **[source] — see §8; this is a claim about bit-identical
floating-point output that has not been run.**

---

## 5. Build and packaging

```
pyproject.toml     metadata; setuptools backend
setup.py           CUDAExtension over the single source uncertain/_C.cu
uncertain/_C.cu    the one translation unit
uncertain/__init__.py   the Python API
```

- `torch.utils.cpp_extension.CUDAExtension`, compiled on install. Requiring
  `nvcc` is an accepted trade; there is **no** pure-PyTorch fallback path and
  there should never be one.
- Flags match the `Makefile`: `-O3`, `--use_fast_math`, host `-O3`, and
  `-lcublas`. `--use_fast_math` is not cosmetic — the kernels were validated
  against the CPU reference with it, and the low-rank arm's bitwise checks
  depend on host and device agreeing on which transcendentals are in play.
- **`sm_75` is the default arch**, matching `ARCH` in the `Makefile`. Override
  with `UNCERTAIN_CUDA_ARCH=8.6` or `TORCH_CUDA_ARCH_LIST="7.5;8.6"`. `setup.py`
  sets `TORCH_CUDA_ARCH_LIST` when neither is given, which also stops torch
  probing the local GPU for arch flags — so the package builds on a machine
  whose card is unavailable.
- `--no-build-isolation` is required, because `setup.py` imports the installed
  torch. Declaring `torch` as a build requirement would download a second copy
  into an isolated environment and link the extension against the wrong one.
- The package sits **alongside** the existing sources. `Makefile`,
  `scorecard.c`, `dev/` and the binaries are untouched in behaviour.

### What changed in the existing files

| File | Change |
|---|---|
| `gpt2_kernels.cuh` | `UNCERTAIN_ABORT` macro; `cuda_check_`/`CUBLAS_CHECK`/`loader_init`/`loader_count`/`uq_split_path` route fatal paths through it; `cublas_handle` becomes an inline accessor plus a same-named macro. |
| all four `train_*.cu` | `main()` wrapped in `#ifndef UNCERTAIN_AS_LIBRARY`. Nothing else. |
| `train_bnn_lowrank.cu` | Rank-dependent definitions templated on `R` (§4.5); `main()`'s inline Bayesian-layer list collapsed onto `lowr_build_layers<RANK>`, which its own comment asked for. |

No arm's mathematics was changed.

---

## 6. Cost, and what is *not* claimed

**Performance parity is not established and is not claimed anywhere in this
package.** It cannot be, without running it. It is item 1 of §7.4.

What *can* be argued from the source, clearly labelled as an argument and not a
measurement: `step()` performs the same kernel launches, in the same order, with
the same arguments as the binary's loop body, and adds per step exactly one
`cudaSetDevice` on the already-current device, one virtual call, and the pybind
entry/exit. All three are host-side and sub-microsecond against a 13–52 ms step.
The CUDA-event pair and the `cudaEventSynchronize` around the step are the
binaries' own; they were not added. **This is a reason to expect the overhead to
be negligible. It is not evidence that it is.**

Two places where the wrapper does more work than the binary, both outside
`step()` and both deliberate:

- `stats()` is a separate call, so the KL/sigma kernel and its four D2H copies
  are *not* in the step. The binaries run them every tenth step. A caller who
  calls `stats()` every step will be slower than the binary; one who calls it
  every tenth step does the same work.
- `validate_data=True` scans the token file once at construction.

---

## 7. Verification checklist

Mechanical, in order. Written for someone who has never seen this repository.
Nothing below has been run.

### 7.0 Prerequisites

```bash
nvcc --version            # CUDA toolkit must be present
gcc --version             # must be a version your CUDA accepts
python3 -c "import torch; print(torch.__version__, torch.version.cuda)"
nvidia-smi                # a working GPU, for everything from 7.3 on
```

> **Known stumbling block.** On the machine this branch was written on,
> `gcc --version` reports 13.3.0 and `/usr/include/crt/host_config.h` (CUDA 13.0)
> rejects `__GNUC__ > 12`. If the build stops with *"unsupported GNU version"*,
> use a supported host compiler (`CC=gcc-12 CXX=g++-12`) or add
> `-allow-unsupported-compiler` to the nvcc flags in `setup.py`. This affects
> `make` identically and is not caused by this change. *(Verified only by
> reading `host_config.h` and running `gcc --version`. No build was attempted.)*

### 7.1 The standalone binaries still build and behave

This is the regression that matters most: the binaries are how the experiments
are run today.

```bash
make clean && make                       # expect: train_bnn and train_bnn_gpu, no errors
make train_bnn_vadam train_ensemble train_bnn_lowrank    # expect: no errors
make train_bnn_lowrank R=4               # expect: no errors (template instantiates at 4)
```

```bash
./train_bnn_lowrank check
```
**Expect:** the five correctness checks, `ALL CHECKS PASS`, exit code 0. This is
the strongest single check that the templating did not change any low-rank
arithmetic — checks 1 and 2 are *bitwise*.

```bash
./train_bnn_gpu overfit 200 | tail -3
./train_bnn_vadam overfit 200 | tail -3
./train_ensemble overfit 200 | tail -3
./train_bnn_lowrank overfit 200 | tail -3
```
**Expect:** each reaches a low final `nll` (the pre-change reference for
BBB at L=6 is ~0.0070). **Any change in these numbers is a regression in this
branch, not a new result.**

```bash
make test                                # the full scorecard, ~4.1 h
```
**Expect:** exit code 0. Optional — it is a long run.

### 7.2 Build the Python package

```bash
pip install -e . --no-build-isolation
```
**Expect:** nvcc compiles `uncertain/_C.cu` (one file, six low-rank rank
instantiations — expect a slow compile, minutes not seconds) and the install
succeeds. Warnings about unused static functions are expected and harmless.

### 7.3 Import and shared-math self-test — **no GPU required**

```bash
python3 -c "import uncertain; print(uncertain.__version__, uncertain.supported_ranks())"
```
**Expect:** `0.1.0 [1, 2, 4, 8, 16, 32]`

```bash
python3 -c "import uncertain; assert uncertain.selftest() == 0; print('selftest OK')"
```
**Expect:** `selftest OK`. This runs `uq_selftest` — three cases whose answers
are known on paper, checked to 1e-12, in pure host arithmetic. It proves the
module built, links and imports, and that the shared decomposition is right,
without touching a GPU.

```bash
python3 -c "
import uncertain
print(uncertain.METHOD_SOURCE)
print(uncertain.default_ensemble_seeds())
print(uncertain.HEAD_SIZE, uncertain.MAX_ENSEMBLE_MEMBERS, uncertain.ECE_BINS)"
```
**Expect:** the four arms mapped to their `.cu` files; `[1337, 2337, 3337, 4337,
5337]`; `64 5 15`.

### 7.4 The claim that has not been made: timing parity

**This is the measurement the package's whole value rests on, and it has not
been taken.** Run it first among the GPU checks.

```bash
./train_bnn_vadam train 200 2>&1 | tail -5      # note the ms/step column
```

```python
import time, uncertain
t = uncertain.Trainer("vadam", data="data/text8/text8_train.bin")
for _ in range(20):                    # warm up
    t.step()
ms = []
for _ in range(200):
    t.step()
    ms.append(t.last_step_ms)
ms.sort()
print("median ms/step:", ms[len(ms)//2])
```
**Expect:** the median from Python within a few percent of the binary's
steady-state ms/step (the RESUME.md reference for Vadam at this configuration is
13.33 ms). `last_step_ms` comes from the *same* CUDA event pair the binary
prints, so this compares like with like.

**If it does not match, that is the finding, and this package's premise is
wrong. Report the number either way.**

### 7.5 One step matches the binary

```bash
./train_bnn_gpu train 10 2>&1 | grep '^step'
```

```python
import uncertain
t = uncertain.Trainer("bbb", data="data/text8/text8_train.bin")
for i in range(10):
    nll = t.step()
    if i == 0 or (i + 1) % 10 == 0:
        print(t.log_line(nll))
```
**Expect:** the `nll` and `kl` columns to agree with the binary's step 1 and
step 10 lines to the printed precision. `log_line` emits the binary's exact
format. Disagreement at step 1 means the init or the first sample differs;
disagreement only later means the update does.

### 7.6 The four arms all run

```python
import uncertain
D = "data/text8/text8_train.bin"
for m in uncertain.METHODS:
    kw = {"rank": 8} if m == "lowrank" else {}
    t = uncertain.Trainer(m, data=D, **kw)
    print(f"{m:9s} params={t.n_params} nll={t.step():.4f} ms={t.last_step_ms:.2f}")
    del t
```
**Expect:** four lines. `params=11061531` at the default geometry for all four.
No crash on `del` (the destructor frees the buffers and releases the cuBLAS
handle refcount).

### 7.7 Zero-copy is actually zero-copy

```python
import torch, uncertain
t = uncertain.Trainer("bbb", data="data/text8/text8_train.bin")
mu = t.parameters()["mu"]
print(mu.shape, mu.dtype, mu.device, mu.is_cuda)     # (11061531,) float32 cuda:0 True
before = mu[0].item()
t.step()
after = mu[0].item()
print("view tracks the kernel:", before != after)     # expect True
qkv = t.named_tensors("mu")["h0.attn.qkv.weight"]
print(qkv.shape, qkv.data_ptr() == mu.data_ptr() + 0) # expect torch.Size([384, 1152])
```
**Expect:** `True` for the view tracking the kernel — that is the whole point of
`from_blob`. If it is `False`, the tensor is a copy and §4.2 is wrong.

### 7.8 Geometry really is a run-time argument

```python
import uncertain
D = "data/text8/text8_train.bin"
for L in (1, 2, 6, 12):
    t = uncertain.Trainer("bbb", data=D, n_layer=L)
    print(L, t.n_params, f"{t.step():.4f}")
    del t
t = uncertain.Trainer("bbb", data=D, n_layer=2, n_head=12, n_embd=768)
print("C=768:", t.n_params, f"{t.step():.4f}")
```
**Expect:** parameter counts growing with `L`, finite losses throughout.

```python
import uncertain
try:
    uncertain.Trainer("bbb", data="data/text8/text8_train.bin", n_head=8)  # 384/8 = 48
except ValueError as e:
    print("correctly rejected:", e)
```
**Expect:** a `ValueError` naming `HEAD_SIZE`, **not** a crash or wrong numbers.

### 7.9 Rank is a run-time argument

```python
import uncertain
D = "data/text8/text8_train.bin"
for r in (4, 8, 16):
    t = uncertain.Trainer("lowrank", data=D, rank=r)
    print(r, t.bayesian_params, f"{t.step():.4f}", f"{t.last_step_ms:.2f}ms")
    del t
try:
    uncertain.Trainer("lowrank", data=D, rank=7)
except ValueError as e:
    print("correctly rejected:", e)
```
**Expect:** three working ranks with `bayesian_params` identical across them
(rank changes `A`'s width, not which tensors are Bayesian), and a `ValueError`
listing the compiled ranks for `rank=7`.

### 7.10 Evaluation, against the binary

```bash
./train_bnn_gpu eval 100000 8 64 val 2>&1 | grep summary
```

```python
import uncertain
t = uncertain.Trainer("bbb",
                      data="data/text8/text8_train.bin",
                      val_data="data/text8/text8_val.bin")
t.load(100000)
d = t.evaluate(batches=64, samples=8, split="val", full=True)
for k in ("nlpd", "ece", "aleatoric", "epistemic", "epistemic_ood", "identity_err"):
    print(f"{k:14s} {d[k]}")
```
**Expect:** the numbers to match the binary's `summary:` lines. Both call
`uq_evaluate` with `bbb_draw` and `UQ_EVAL_SEED`, so they should agree closely;
they draw from the same Philox stream on the same checkpoint.

**Expect** `identity_err <= 1e-5`. If the identity is violated, `evaluate()`
raises rather than returning — that is intended, and it means the predictive
probabilities are wrong.

**Expect** `epistemic_ood > epistemic`.

Requires `runs/bbb_C384_L6_100k_*.bin`, which RESUME.md records as already on
disk. Substitute another arm and its checkpoint if not.

### 7.11 The overfit smoke test, from Python

```python
import uncertain
t = uncertain.Trainer("bbb", data="data/text8/text8_train.bin",
                      fixed_batch=True, lr=1e-3)
for i in range(200):
    nll = t.step()
print("final nll:", nll)
```
**Expect:** `nll` falls to roughly what `./train_bnn_gpu overfit 200` reaches
(~0.0070 at L=6). This is the end-to-end check that sampling, forward, backward
and both AdamW passes are all wired correctly through the Python boundary.

### 7.12 Lifetime, as documented

```python
import uncertain
t = uncertain.Trainer("bbb", data="data/text8/text8_train.bin")
mu = t.parameters()["mu"]
del t
# mu now points at freed device memory. Do not touch it.
```
**Expect:** nothing to verify mechanically — this documents the contract in
§4.2. Do not "check" it by reading `mu`; that is undefined behaviour.

---

## 8. Not yet verified

Everything here follows from the no-execution constraint. This is the complete
list.

1. **Timing parity with the standalone binaries.** The package's premise.
   Not measured, not estimated, not claimed. §7.4.
2. **That anything compiles.** No `make`, no `nvcc`, no `pip install` was run.
   The preprocessor confirms includes resolve and macros expand in both modes;
   it does not type-check, instantiate a template, or link. In particular, the
   six `LowRankTrainer<R>` instantiations have never been through a compiler.
3. **That the module imports**, that pybind's signatures match the Python
   layer's calls, and that `uncertain.selftest()` returns 0.
4. **That a single `step()` runs**, for any arm.
5. **Numerical equivalence with the binaries** — §4.8's claim that
   `host_normal_fill` reproduces the arms' init bit for bit, and §7.5's claim
   that step 1 and step 10 agree. Both are reasoned from reading the loops.
6. **That the standalone binaries are unaffected.** Argued from the preprocessed
   output being structurally what it was (one `main()`, `exit` not `throw`, the
   same single definitions) — but no binary was built or run, and the `nll`
   numbers in §7.1 have not been compared.
7. **The low-rank templating changes nothing numerically.** `#pragma unroll`
   over a template parameter should generate what it generated over a macro, and
   `./train_bnn_lowrank check`'s bitwise checks 1 and 2 exist to prove it. Not
   run.
8. **The `lowr_build_layers` collapse in `main()`.** Argued identical by reading
   both lists; not run.
9. **Evaluation agreement between `t.evaluate()` and `<binary> eval`.** §7.10.
10. **Memory footprint.** No arm's VRAM usage was measured; the extension
    allocates the same buffers the binaries allocate, by inspection only.
11. **Multi-GPU, non-default streams, two Trainers alive at once.** The
    refcounted handle and the `cudaSetDevice` per call are written for it and
    none of it was exercised.
12. **`load()` against real checkpoints**, and `load_checkpoint()`'s parsing of
    the on-disk 8-int header.

One incidental fix rides along and is called out so it can be reverted if
unwanted: `logdetM` in `train_bnn_lowrank.cu`'s `main()` was `malloc`'d and only
written when `KLW > 0`, so the printed `kl` column in overfit mode read
uninitialized memory. It is now `calloc`. This changes no value when
`KLW > 0`. **[source]**
