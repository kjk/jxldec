# PROGRESS

Milestone log for the C JPEG XL decoder. Newest first.

## Status summary

`bun cmd/tests.ts -all` — 1581 corpus files (libjxl's testdata images × 23 cjxl
presets, two of them only for sources with alpha; its JPEGs transcoded; the
`.jxl` files that ship with libjxl; the 24 JPEG XL conformance testcases; and
the four fixtures in `test/data/`):

```
1581/1581 ok, 0 failed
548 byte-exact, 1028 within tolerance (worst peak 23.00; 2.00 outside the presets with their own limit), 5 skipped
```

"ok" means byte-identical to `djxl file.jxl out.pam`, or inside the float
tolerance for the lossy paths. Outside the two HDR presets, which carry their
own limits (see `cmd/corpus.ts` for why), no sample differs from libjxl by
more than three 8-bit steps, and by more than one only in a dozen files, on
a few near-black samples each. The five skips are files `djxl` cannot write
comparably (CMYK and spot colour get extra PAM planes, float samples are
refused).

`bun cmd/tests.ts -all -all-frames` checks every frame of every file against
libjxl directly (`test/jxl_ref.c`), skips nothing, and is also 1580/1580.

| area | state |
|---|---|
| container, headers, ICC | done, verified against `jxlinfo` |
| entropy coding (prefix, ANS, LZ77, context maps) | done |
| Modular lossless (all effort levels, palette, squeeze, RCT) | **byte-exact** |
| Modular lossy (XYB) | within 1 |
| VarDCT, 8-bit sRGB | within 1 |
| VarDCT, progressive (LF frames) | within 1 |
| gaborish, EPF | done |
| non-sRGB primaries (P3, Rec.2100) | within 1 (Bradford-adapted matrix) |
| transfer functions: sRGB, 709, HLG (with inverse OOTF) | within 1 |
| transfer function: PQ | verified loosely — float noise at black is tens of steps under PQ |
| images with an embedded ICC profile | done |
| patches / reference frames | **byte-exact** |
| splines, noise | within 1 |
| 2x/4x/8x upsampling (`--resampling`) | within 1 |
| EXIF orientation, all 8 values | within 1 |
| animation (frames after the first) | done, every frame checked against libjxl |
| layers, all blend modes, cropped frames | done (conformance: blendmodes, sunset_logo, cmyk_layers) |
| spot colour | done (conformance: spot; gray: test/data/gray_spot_*) |
| extra channels at their own resolution (`--ec_resampling`) | within 1 |
| extra channels with their own bit depth | done |
| lossless float samples | done (conformance: lossless_pfm) |
| Gaborish / EPF on Modular frames | within 1 |
| preview frame | skipped at open; **untested**, no file has one |
| YCbCr / JPEG transcode frames | done, all subsampling modes |
| cooperative abort (`jxl_request_abort`) | done: checked per frame and per LF / pass group |

### Cooperative abort
`jxl_request_abort(ctx)` bumps an atomic epoch on the ctx (callable from any
thread). Each public render entry (`jxl_frame_render`, `_render_into`,
`jxl_doc_frame_info`, `jxl_doc_frame_count`) snapshots it with
`jxl_render_begin`; `jxl_aborted` is checked at the start of every frame in
`walk_frames`, every LF group and pass group in `jxl_frame_decode`, before the
Modular inverse transforms, and before pixels are written. On flower_alpha
(2268x1512, Modular and VarDCT) an abort requested at 20% of the render stops
it within about 15 ms; the next render on the same doc is byte-identical to an
uninterrupted one. Not interruptible: a single group's decode, the global
Modular stream of a small image, and the VarDCT rendering and filters (EPF,
Gaborish) that run after a frame's last group.

### What "pixel perfect" means here
Modular is integer arithmetic, so it is byte-identical to libjxl and any
mismatch is a bug. VarDCT is float: libjxl, jxl-oxide and this decoder all use
different IDCT factorizations and different `powf` approximations, so exact
equality is not achievable and libjxl's own conformance testing uses a
tolerance. Following it, a VarDCT file passes on RMS **and** peak together
(`-rms` 0.6, `-tol` 3 in 8-bit steps), not peak alone: a single sample should
not decide a megapixel file. Max abs difference ≤ 1 holds on every file of
the generated corpus outside the HDR presets; see the status summary above
for the exceptions.

## Remaining differences

1. **VarDCT float divergence** — about a quarter of the samples in a lossy
   file land one count either side of libjxl's, RMS ~0.5. Inherent to the
   differing IDCT factorizations; not worth chasing further.

   This used to read "63 files, max 2-10 counts, not worth chasing". That was
   wrong: the long tail was a loop-filter edge bug, not float divergence. See
   the entry below.
2. ~~**Noise** reproduces approximately.~~ Fixed: it was the RNG seed being
   advanced one frame too late, not an approximation. Noise now lands inside
   the same one-count tolerance as every other VarDCT path. See the log.

## Performance

### Modular predictor weights on Windows x64

Large weighted-predictor channels share an optional 8 KiB table per
Modular stream. It caches the four header-specific weights for error
sums 0 through 511. Larger errors and missing tables use the original
formula. Pairwise maximum-error comparisons preserve tie order. The
WP-only loop already excludes LZ77, so it uses the literal reader.

MSVC x64 BGRA decode against `ef9c369`, one logical CPU, alternating
binaries, median of four warmed batches per binary. On `flower.m_e3`
the time fell from 396.83 to 363.34 ms (-8.4%) and from 398.00 to
361.04 ms (-9.3%) on a repeat with three decodes per batch. Effort 7
and 9 on flower saved 2.9% and 3.8%, HDR room effort 7 saved 4.1%.
Progressive VarDCT was inconclusive (+2.8%, then -0.3%). A larger
1024-entry table slowed HDR room, and omitting the table saved less
than 1% on flower efforts 7 and 9.

All 1581 first-frame PAMs matched the baseline byte-for-byte. The
djxl suite had 548 exact, 1028 within tolerance and five skips.

### ANS cluster tables on Windows x64

Winperf on `5fe3b66` attributed 25.7% of BGRA decode samples on `flower.v_d1.jxl` to
high-frequency coefficient decoding including its callees. ANS clusters
share an alphabet size, so their buckets now occupy one allocation per
entropy stream. The cluster and 12-bit state index select a bucket directly.
Packing the alias frequency and offset together keeps the bucket at eight
bytes and removes the frequency XOR from the symbol loop.

MSVC x64 BGRA decode, alternating binaries on one logical CPU, median of
six batches of three decodes per binary after a warmup. Times in ms on
the flower presets, compared with `664a760` after the checkout advanced.

| Preset | Before | After | Time saved |
|---|---:|---:|---:|
| Modular e7 | 574.05 | 550.57 | 4.1% |
| JPEG q85 4:4:4 | 63.11 | 60.51 | 4.1% |
| VarDCT progressive | 110.31 | 106.16 | 3.8% |
| JPEG q85 4:2:0 | 50.70 | 48.91 | 3.5% |
| VarDCT d05 | 89.88 | 87.30 | 2.9% |
| Modular e1 | 89.13 | 87.04 | 2.3% |
| VarDCT d1 | 101.53 | 100.58 | 0.9% |

All 1581 first-frame PAM outputs matched the baseline byte-for-byte.
`tests.ts -all` reported 548 exact, 1028 within tolerance and 5 skipped.

### Comparison with libjxl

`bun cmd/bench.ts` links the `dist/` amalgamation and libjxl's static
libraries into one process and times both, single-threaded. Over the whole
1580-file corpus we are **about 0.96x libjxl** (0.965x after banded
upsampling; 0.973x after the PQ, HF-coefficient and 8x-upsampling work;
0.988x after the HLG and gray-EPF work, 0.993x before that -- see
"Re-measured after the conformance work" in the log for the method, and the
entries above it for per-preset numbers). Before
that, over the 1245-file corpus, **about 1.10x libjxl** (the best-of-five sweep
measured 18089.84ms against 16470.12ms, **1.0983x**; an immediately preceding
best-of-three sweep measured 18195.22ms against 16560.84ms, **1.0987x**;
1.124x before the recent work below, with both columns thermally slower than
the preceding 1.113x sweep;
1.13x before the recent RCT, Modular-property and noise work; 1.21x
before the small-error
self-correcting-weight and max-error specializations below; 1.25x before the
identity-WP and gradient-property specializations below; 1.37x before the folded-predictor
specialization; 2.74x before the SIMD work below;
2.33x over the smaller 821-file corpus that predates the `v_noise`, `v_rs*`,
`v_orient`, `v_p3` and `v_2020` presets, which are lossy paths and pull the
average up). libjxl is AVX2 throughout; our hot loops use runtime-selected
SSE2/AVX2 kernels (noise, upsampling, EPF, gaborish, both DCT passes, YCbCr
and XYB conversion, the sRGB transfer function and the output quantiser), so
a constant factor is expected. Each keeps a scalar twin; the SSE2 ones are
checked bit-identical against it, the AVX2+FMA ones (DCT, dequantiser, EPF)
are not bit-identical -- see the log.

`bun cmd/prof.ts <file.jxl>` profiles our decoder alone through the sibling
`../winperf` and prints its `-print-agent` report (top self-time functions,
hot source lines, heaviest call path). That is how the numbers below were
found. The tool was called `samply` until it was renamed, so log entries
below that date the rename refer to it by the old name; the invocation and
the report format are the same.

### Apple Silicon NEON

Xcode Instruments Time Profiler (`xcrun xctrace`) sampled repeated decodes on
an Apple M3 Pro. In the scalar `flower.v_d1` trace, EPF accounted for 26%
of CPU samples and DCT for 27%, including its row and column dispatch.
Upsampling accounted for 66% on `flower.v_rs4`. Output writing and
quantization accounted for 18% on the lossless `flower.m_e1`.

The ARM64 build now uses NEON for EPF interiors, both DCT passes, 2x/4x/8x
upsampling, sRGB encoding, and ordered 8-bit output rows. NEON interleaved
stores pack RGB and alpha directly. The vector floating-point expressions
follow the scalar operation order and compiler contraction setting.
Build with `-DJXL_NO_NEON` to compare against the ARM64 scalar paths.

The table reports wall time per decode on the M3 Pro with Apple Clang 21
at `-O3`, measured before the TOC reader and HLG changes in `c658ed2`.
Each result is the median of seven runs per executable after
warmup, alternating scalar and NEON order. Each run opens the input once
and decodes it repeatedly through `test/jxl_prof.c`.

| Input | Scalar | NEON | Speedup |
|---|---:|---:|---:|
| `flower.v_d1` | 184.77 ms | 93.81 ms | 1.97x |
| `flower.v_rs2` | 145.62 ms | 55.33 ms | 2.63x |
| `flower.v_rs4` | 99.96 ms | 32.38 ms | 3.09x |
| `flower.m_e1` | 71.20 ms | 60.27 ms | 1.18x |
| `flower.v_d1 -bgra` | 180.18 ms | 89.84 ms | 2.01x |
| `flower_small.rgba.v_d1 -bgra` | 34.22 ms | 27.30 ms | 1.25x |

In the follow-up trace for `flower.v_d1`, EPF accounted for 15% of CPU
samples and DCT for 16%. On `flower.m_e1`, the output and quantization
functions accounted for 4% and entropy decoding dominated. Upsampling
remained the largest stage on `flower.v_rs4` at 57% of samples.

After applying the NEON changes over `c658ed2`, the 1,289 first-frame
outputs were byte-identical to the ARM64 scalar build, including an extra
8x-resampled image. Against `djxl`, 395 were byte-exact and 889 were
within tolerance with a worst peak of one 8-bit step.
The first-frame checker skipped five inputs. A macOS build of
`test/jxl_ref.c` verified every frame of the 27 conformance inputs and
both gray spot-colour fixtures. The macOS fuzz regression replay passed
all 237 inputs.

#### Faster 8x8 transforms and resampling

A fresh M3 Pro Time Profiler run put 16% of VarDCT samples in DCT and 5.5%
in dequantization. The fixed-size 8x8 NEON transform keeps the intermediate
block in vectors across both passes, and the dequantizer converts and
adjusts four coefficients at a time with exact division.

The resampler interleaves independent accumulations. At 4x and 8x it packs
weights for four adjacent output columns together, so a vector load feeds
four independent input pixels and each result can be stored in output
order. The scalar edge code reads the original weight layout. The packed
copy adds up to 6.25 KiB per kernel at 8x.

Apple M3 Pro, Apple Clang 21 at `-O3`. Each result is the median of five
alternating trials of ten decodes after warmup. The baseline includes the
first round of NEON kernels.

| Input | Previous NEON | Updated NEON | Time saved |
|---|---:|---:|---:|
| `flower.v_d1` | 60.42 ms | 59.17 ms | 2.1% |
| `flower.v_d05` | 52.64 ms | 47.69 ms | 9.4% |
| `flower.v_rs2` | 37.42 ms | 37.27 ms | 0.4% |
| `flower.v_rs4` | 21.39 ms | 19.47 ms | 9.0% |
| `flower` at 8x resampling | 18.56 ms | 15.60 ms | 15.9% |

All 1,290 first-frame outputs were byte-identical to the previous NEON
build. Against `djxl`, the worst difference was one 8-bit step across
1,285 comparable inputs. The all-frame libjxl comparison passed on 29
fixtures. AddressSanitizer abort checks passed on ordinary VarDCT and an
8x-resampled image.

### Scanned pages: row-interleaved EPF and a flat-neighbourhood WP shortcut
Driven by two 143-page comic archives from SumatraPDF issue 6245, 3072x4096
each: one lossless 8-bit gray (Modular, palette + weighted predictor), one
lossy RGB (VarDCT, three EPF passes, mixed transforms up to DCT64). Measured
on 14 pages of each, `-bgra`, pinned to one P-core:

| set | before | after | change | vs libjxl before -> after |
|---|---|---|---|---|
| lossless gray | 4559ms | 1773ms | -61% | 0.96x -> 0.37x |
| lossy RGB | 3661ms | 2455ms | -33% | 1.48x -> 0.99x |

All output is bit-identical to before; 1245/1245 oracle comparisons, the 121
fuzz reproducers and a 300-file ASan sample pass. Large corpus photos
(`flower.v_*`) also gain 11-15%; nothing in a 58-file corpus sample is
measurably slower.

**Weighted predictor.** `sc_predict` returns early when the four true errors
are zero and N, NW, NE equal W (plus NN == N for a non-default predictor);
the sub-predictor error sums only feed the weights, so they need not be zero. Every sub-prediction is then W, and the
final clamp to [min, max] of W, N, NE pins the weighted mean to W regardless
of how the weights round, so the weights -- most of the function -- are never
computed. That is nearly every sample of the paper background.

**Flat runs in the gradient/WP track.** The same flat state fixes every
property `modular_decode_grad_wp_nec` computes (9 is v, 10-12 and 15 are 0),
so the MA leaf depends on v alone and every predictor returns v. The leaf for
the last flat value is cached, and while the decoded sample is v again the
state stays flat: an inner loop reads the token, stores zeros for the
sample's errors and reloads only NE's errors and value. A sample that
differs is recorded with the flat constants folded in and drops back to the
general code. Steps, each bit-identical, on three pages: 948ms baseline, 721
with the `sc_predict` shortcut, 571 with the cached leaf, 514 with the folded
record, 454 with the inner loop, 430 with the palette path below.

The inner loop reads its tokens through `jxl_ans_read_symbol`, a header
inline, with the coder state in a local (-2%). On page 50 the loop takes 8.7M
samples and the general path 1.3M; on page 1, 5.2M and 4.8M. What remains on
these pages is that general path: half of its samples have equal neighbours
but nonzero true errors, which nothing short-cuts. Using the cached leaf for
samples with zero true errors but unsettled sub-predictor sums was under 1%
and was dropped.

**Integer planes straight to the writer.** A Modular frame used to be copied
into float planes (`(float)v * scale`, 12 bytes per gray sample written and
read back) only for `write_pixels` to quantise it again. When the wanted
frame replaces the whole canvas, is not kept as a reference, and nothing in
`jxl_frame_decode` touches the samples afterwards (no XYB, YCbCr, patches,
splines, noise or upsampling), `jxl_frame_state.lazy_int_ok` lets the frame
hand over the Modular channel buffers as `jxl_fplane.idata`. `write_pixels`
converts one row at a time into a scratch row with the same expression, so
the output is unchanged, and the rest of its row code is untouched.
Everything else -- transposed orientations, subsampled planes, blending, a
reference copy -- calls `jxl_fimage_materialize` first and sees ordinary
float planes. -8% on the gray pages, 2-8% on the lossless corpus files. The
fallback was checked by forcing it on and re-running the lossless presets
(244/244).

`palette_inverse` replaces ordinary indices of a one-channel palette in
place instead of going through the per-channel general code.

**EPF, in the order the profile led there.** `winperf` put EPF at 37% of the
lossy decode, but 80% of these pages' 8x8 blocks have sigma 0, and the
arithmetic for the remaining 20% should have cost a fifth of what was
measured. Three things were wrong, and the instructive part is that the first
two fixes showed almost nothing until the third:

- Pass 0 computed each patch distance twice. The twelve taps are six mirrored
  pairs (distance p -> p+k equals p+k -> p term for term, in the same order,
  so the sums are bit-identical). `epf_pass0_fwd_row` now computes the six
  right/down taps per row into small row buffers and the other six are read
  back from the two rows above and from the same row shifted. It must skip
  octets no active block reads: computing them for the whole row made the
  decode 7% *slower*, because the old code only ever touched the active 20%.
- Each pass copied every sigma-0 block into its output plane: 450MB of memory
  traffic per pass to move samples that do not change. Now only filtered
  blocks are written, plus (into an intermediate) the one-block rim around
  them that the next pass can reach.
- The three full-size scratch planes were the real cost. They are fresh
  allocations, so every page is a first-touch fault, and sparse first touches
  are expensive: pre-touching the planes took pass 0's weighting half from
  80ns to 26ns per octet. `jxl_apply_epf` now runs the passes in lockstep a
  few rows apart (pass 1 three rows behind pass 0, pass 2 two behind that, the
  final copy-back one more) with two 48-row sliding buffers for the
  intermediates, so there is no full-size scratch at all and the plane is read
  and written once while its rows are in L2. The lag between two passes is the
  larger of the leading pass's pad (it still reads that far back in the buffer
  being overwritten) and the trailing pass's reach. This replaced the
  scratch-ownership swap, so `-DJXL_EPF_FORCE_COPY_BACK` is gone.

Then, smaller, all on the lossy pages:

- `jxl_calloc` (default allocator, blocks of 1MB and up) takes `calloc`'s
  zero pages and writes one byte per page in order instead of `memset`. -4%.
  This is the working form of the two calloc dead ends below: the zeroing is
  free, but the faults have to be taken sequentially.
- The generic dequant loop skips a channel whose `hf_nonzero_mask` bit is
  clear, as the all-DCT8 batch path already did. -3.8%: on these pages most
  chroma blocks have no HF at all.
- `jxl_idct_2d_lf_only`: a varblock with no HF in the channel (and none in Y,
  since chroma-from-luma adds Y's) has only its LF corner filled, so the row
  pass runs over the first h/8 rows only. -2.6%.
- `epf_row_pass2_avx2`, a row kernel for pass 2 like the ones passes 0 and 1
  have, instead of one `epf_row8` call per octet. -4.5%.
- `epf_pass0_fwd_row` written out with macros so the six distances and five
  centre vectors stay in registers. -1.7%.

Also: VarDCT plane rows get 64 floats of padding when the width is within 32
samples of a multiple of 1024. At 3072 the stride was exactly three 4K pages
and every large allocation shares a page offset, so a column of every row of
every plane fell in one L1 set. Worth 2.5% here, mostly in the transforms.

Dead ends worth not repeating:
- Plain `calloc` instead of `malloc` + `memset` for the coefficient planes
  (the memset is 10% of the lossy decode) is **8% slower**, and clearing each
  group's rectangle just before its first HF pass is **14% slower**. Both move
  the page faults from one sequential sweep into sparse, interleaved access.
  On Windows a sequential `memset` over a fresh block is by far the cheapest
  way to fault it in.
- Software prefetch of the EPF leading row: no effect.
- An ANS fast path for single-symbol histograms (state is unchanged, nothing
  is read): no measurable effect on the gray pages. Nor did skipping the
  entropy decoder outright for flat runs whose leaf has such a histogram --
  the background's leaf does not.
- Skipping chroma-from-luma on blocks whose Y has no HF coefficients (a
  per-block map spread from each varblock's mask): about 1%, at the edge of
  the noise, because luma has HF almost everywhere chroma does not. Dropped.
- Sharing the pass-0 absolute differences between neighbouring samples was
  costed but not built: within one row chunk it removes only two of the
  five subtractions per term, and sharing across rows needs 54 row buffers
  with per-block validity.
- Benchmark noise: this machine is a hybrid 12900F and unpinned A/B runs gave
  the wrong sign more than once. Pin to a P-core
  (`start /b /wait /high /affinity 10 jxl_bench.exe ...`) and take the minimum
  over alternating rounds.

What is left on the lossy pages: EPF 30% (the pass-0 distances are the
largest single function; the per-term absolute differences are shared between
neighbouring samples and rows and could be computed once), the inverse
transforms 20%, LF Modular 10%, gabor 7%. On the gray pages: ANS 20%+, the
non-flat samples' general path.

### Cross 1.10x: specialize responsive Modular and skip zero VarDCT work
The effort-one prefix-RLE gradient loop now carries the west and northwest
samples in registers through each interior row. Alternating release runs
saved 16-18ms over the complete `m_e1` preset.

HF decoding records which channels of each DCT8 block contain a nonzero AC
coefficient. Dequantization skips the untouched channels, and the inverse
transform broadcasts the DC coefficient over an all-zero-AC block instead of
running two 1-D transforms. Chroma-from-luma first propagates Y's nonzero flag
to X/B when the corresponding correlation is nonzero. The dequant skip saved
about 35.6ms over 782 VarDCT files; the DC-only inverse transform reduced
normalized VarDCT time by roughly 0.3-0.6%.

Responsive Modular streams use neither LZ77 nor the weighted predictor. A
dedicated loop now keeps the edge-aware first and last two columns, but uses
the no-edge predictor/state updates and literal-only entropy reader across the
interior. A same-machine whole-corpus saved-binary comparison moved the ratio
from 1.1304x to 1.1071x, while repeated `flower_alpha.m_resp` comparisons moved
from about 1.068x to 1.04-1.05x.

The packed MA decision node also now matches libjxl's 24-byte layout: the two
second-level split values are adjacent and their property indices are 16-bit.
The parser rejects the same out-of-range property values as libjxl before the
narrowing conversion. Alternating comparisons over all 73 responsive files
moved from 1.03-1.04x to 1.01-1.02x after normalization; the large
`flower_alpha.m_resp` file improved by about 1.4%. Packing the node further to
20 bytes was about 0.6% slower and was reverted.

The resulting full-corpus sweeps are 18195.22/16560.84ms (**1.0987x**,
best of three) and 18089.84/16470.12ms (**1.0983x**, best of five), crossing
the 1.10x target for the first time.

Profile-guided experiments rejected during this round include a vector-carried
EPF horizontal SAD, partial or lazy coefficient-plane zeroing, uninitialized
Modular base buffers, tiled DCT8 finishing, extracted/direct-ANS HF loops and
DCT8 offset hoisting. Each was oracle-checked where applicable and reverted
after controlled timings were neutral or slower.

All 1245 oracle comparisons pass, all 115 fuzz reproducers are clean under
ASan/libFuzzer, and the regenerated amalgamation compiles without warnings
under Clang and MSVC.

### Widen Gaborish and specialize the common prefix-RLE configuration
Gaborish now processes eight interior samples at a time on AVX2 machines,
with the runtime target check outside both image loops. The scalar borders
and SSE2 fallback remain, and the vector arithmetic preserves the scalar
operation order.

The common effort-one alpha stream uses distance-one prefix RLE with
split-one literal hybrid integers and zero-field length integers. The fast
path now verifies that complete configuration once and then decodes its
literal and length tokens directly, instead of retesting the generic
hybrid-integer fields for every sample. Extracting the channel loop, forcing
the reader out of line, returning packed RLE state by value and rescheduling
the gradient calculation were all neutral or slower and were reverted.

EPF pass 1 now builds its row-invariant multiplier and constant vectors once
per row rather than once per octet. Three alternating saved-executable
comparisons over seven EPF-heavy files saved 1.6-3.7ms per batch (roughly
0.4-1.0%); a 120-region profile reduced `epf_row_pass1_avx2` from 3004 to
2934 self samples. Its horizontal-SAD lane shift now uses a lane-crossing
shuffle plus lane-local align instead of `vpermd`; three more alternating
comparisons saved 0.8-3.0ms over that batch. Grouping active octets into runs
was neutral and was reverted.

The full sweep after the prefix-RLE and Gaborish changes, but before the EPF
constant hoist, measured 18415.32ms against libjxl's 16386.57ms, **1.124x**.
Both columns were slower than the preceding 1.113x sweep, so the alternating
saved-executable measurements remain the useful evidence for these small
changes. All 1245 oracle comparisons pass.
All 115 fuzz reproducers are clean under ASan/libFuzzer.

One tempting EPF assumption was rejected by the oracle before commit. Custom
filter parameters mean a nonzero sigma is not necessarily positive, so
replacing the zero test with a positive comparison changed pixels. That
change does not remain.

### Specialize interior alpha prediction and hoist EPF/dequant divides
The alpha plane in ordinary VarDCT files is a separate Modular stream. Its
common gradient/weighted-predictor tree is literal-only and spends nearly all
of a 256x256 group away from image edges, but it still took the general
neighbour-loading path and tested LZ77 for every sample. A dedicated no-edge,
no-LZ77 loop now uses direct row loads and resolves both conditions once per
channel. Alternating saved-executable runs over five alpha-heavy files saved
about 30ms, 2.85% of our aggregate decode time on that set.

Two floating-point divisions were also removed from VarDCT hot loops. EPF
metadata now stores the filter's scaled inverse sigma, so every filter sample
multiplies by the per-pass factor instead of dividing by its block sigma. This
saved a small but repeatable 0.7-1.3ms across five large files. Dequantization
now follows libjxl's `AdjustQuantBias` implementation: AVX reciprocal estimate
plus a fused negative multiply-add, rather than full AVX division. Three
alternating eight-file A/B pairs averaged 1.7ms, about 0.35%, faster.

The first full sweep after the Modular and EPF changes measured 18069.17ms
against libjxl's 16257.33ms, **1.111x**. The next sweep, with the dequant
change, measured 18000.72ms against 16170.88ms, **1.113x**: our column fell
68.45ms, but the independently warmer libjxl column fell 86.45ms, so the
controlled saved-executable A/B above is the useful evidence for the small
dequant gain. Roughly 213ms of our time still has to come out to cross 1.10x
at that run's libjxl time.

All 1245 oracle comparisons pass, all 115 fuzz reproducers are clean under
ASan/libFuzzer, and the regenerated amalgamation compiles with Clang and MSVC.
Rejected experiments in this round included sparse DCT8 masked loads,
contiguous coefficient-plane allocation, native CRT allocation for large
coefficient planes, forced prefix-reader inlining, and extracted or packed
effort-one RLE loops; each was slower in alternating release measurements.

### Shorten the HF coefficient and EPF dependency chains
The common DCT8, literal-only HF coefficient loop now unpacks every symbol
and adds zero branchlessly, matching libjxl's hot-loop shape. The coefficient
island is sparse, but the zero/nonzero branch was sufficiently unpredictable
that skipping the zero store cost more than the unconditional add. A
160-region side-by-side profile of `flower.v_e3` reduced
`jxl_write_hf_coeff` from 4258 to 3988 self samples (-6.3%); alternating
saved-executable runs measured about 0.1-0.8% less normalized decode time.

EPF pass 1 now loads the second channel's neighbours in accumulation order
instead of keeping every input vector live across both patch distances. This
preserves the exact scalar floating-point operation order while shrinking
MSVC's AVX2 kernel from 897 to 675 assembly lines and its YMM stack accesses
from 12 to 5. A 160-region profile reduced EPF self time from 5554 to 5435
samples (-2.1%); focused release A/B runs were neutral to about 0.4% faster.
The scalar horizontal-SAD boundary helper is kept out of line so it does not
inflate the vector row kernel.

The preceding clean full-corpus rerank measured 18237.85ms against libjxl's
16119.94ms, **1.131x** overall; these two smaller changes have not yet had a
new full performance rerank. All 1245 oracle comparisons pass, all 115 fuzz
reproducers are clean, and the amalgamation compiles with Clang and MSVC.

The latest clean-checkpoint full sweep, including the chroma-upsample and HF
coefficient work below, measured 22753.13ms against libjxl's 19595.57ms,
**1.161x** overall. The preceding sweep measured 21459.18ms against libjxl's
18409.24ms, **1.17x** overall. Both columns were 10-12% slower than a compact
rerun of the immediately preceding checkpoint (19188.79ms against
16676.89ms, **1.151x**), so the alternating saved-executable comparisons
below are the better measure of these small changes.
The preceding full sweep, including the self-correcting predictor work below,
measured 19319.66ms against libjxl's 16651.20ms, **1.16x** overall.
The preceding full sweep, including the identity-WP loop, reduced property
builder and branchless packed-tree walk below, measured 20855.35ms against
libjxl's 17197.58ms, **1.21x** overall. The sweep before that, including
the folded-tree predictor and local-property walk below, measured 20192.10ms
against libjxl's 16178.97ms, **1.25x**
overall. Exact saved-executable A/B runs are cleaner than comparing those
temperature-sensitive sweeps: all 73 `v_prog` files fell from 761.40ms to
693.23ms (-9.0%), and all 73 `lm_d1` files fell from 1159.39ms to 1132.30ms
(-2.3%). A controlled rerank leaves `colorful_chessboards.v_e3` and
`splines.v_e3` at 1.64x as the leading files taking libjxl at least 5ms;
the former leader `flower_small.ga.v_prog` is now 1.22x.
The preceding full sweep, including the one-block HF coefficient
specialization below, measured 20364.70ms against libjxl's 16235.96ms,
**1.25x** overall. Its slowest files taking libjxl at least 5ms were
`hdr_room.m_e1` at 1.76x, `P3-sRGB-color-bars.v_e3` at 1.75x and
`flower_small.ga.v_prog` at 1.73x.
The preceding full sweep, including the eight-wide RGB output below, measured
20736.79ms against libjxl's 16454.36ms, **1.26x** overall. Our summed time
fell 149.88ms from the preceding sweep while libjxl's column fell 93.98ms;
the ratio is unchanged after rounding, and the controlled target and
73-file results below are the cleaner comparison. Its slowest files taking
libjxl at least 5ms were `P3-sRGB-color-bars.v_e3` and
`flower_small.ga.v_prog`, both at 1.71x. The preceding sweep, including the
EPF row kernel, measured 20886.67ms against libjxl's 16548.34ms, **1.26x**
overall. Both sides ran warmer than the sweep before it, so its controlled
73-file `v_e3` result (1.5% less time in our decoder with libjxl flat) is the
more useful comparison. That sweep's slowest files taking libjxl at least
5ms were `flower_small.ga.v_prog` at 1.75x,
`P3-sRGB-color-bars.v_e3` at 1.74x and `splines.v_e3` at 1.73x. The sweep
before that, including the fixed DCT16 leaves and AVX2 dequantization,
measured 20838.95ms against libjxl's
16403.28ms, **1.27x** overall. Its slowest files taking libjxl at least 5ms
were `flower_small.ga.v_prog` at 1.76x and the color-bars effort/ICC
variants at 1.74x; the controlled high-run target measurement reduced
`P3-sRGB-color-bars.v_icc` from 12.23-12.31ms to 11.79-11.82ms. The sweep
before that, including the 4x upsampling work, measured 20841.47ms
against libjxl's 16312.48ms, **1.28x** overall. Its five-run aggregate was
statistically flat with the preceding sweep (+7.82ms, 0.04%) despite the
controlled 73-file `v_rs4` set falling by 27-28ms. Stable high-run timings
left `hdr_room.m_e1` (1.77x) and `P3-sRGB-color-bars.v_icc` (1.74x) at the
front; `flower.v_rs4` fell from 1.77x to about 1.55x. The sweep before that,
after the 16-bit output packing,
measured 20833.65ms against libjxl's 16333.30ms, also **1.28x**; our summed
time had fallen 31.25ms. The sweep before that, after the 2x upsampling work,
measured 20864.90ms against libjxl's 16304.27ms, also **1.28x**; our summed
time had fallen 384.91ms and
`colorful_chessboards.v_rs2` left the leading group. The sweep before that,
after the prefix work, measured 21249.81ms against libjxl's 16540.57ms, also
**1.28x**; its leaders were `hdr_room.m_e1` at 1.89x and
`colorful_chessboards.v_rs2` at 1.86x. The sweep before that, after the
bit-reader work, measured 21020.73ms against libjxl's 16345.67ms, **1.29x**;
the target was 10.22ms against 4.99ms, 2.05x. The sweep before that measured
21868.50ms against libjxl's 16861.19ms, **1.30x**;
that target was 12.06ms against 5.31ms, 2.27x, and a 100-run finalist measured
11.24ms against 5.32ms, 2.11x. The sweep before that measured 21732.90ms
against libjxl's 16524.88ms, **1.32x** overall. The earlier 1.35x sweep's
worst meaningful ratio was
`500px_cvo9xd_keong_macan_srgb8.m_e1` at 2.06x; a longer finalist run put it
at 1.93x. The distance-one RLE work below reduced it to 1.79x, leaving
`cvo9xd_keong_macan_grayscale.lm_d1` as the next stable candidate. A longer
baseline put that file at 1.83x, and the vertical-squeeze work below reduced
it to 1.65x.
The preceding sweep's worst ratio among files that take libjxl more than 5ms
was `flower.png.im_q85_gray.jpeg` at 2.14x. The grayscale JPEG work below
reduced it to 1.70x. The next entry, `P3-sRGB-color-bars.v_noise`, was 2.00x
in that sweep and is now 1.58x after the noise work below, leaving
`P3-sRGB-color-bars.v_2020` at 1.98x. The eight-wide BT.709 work below
reduced that file to 1.62x; the next unchanged entry from the sweep is
`P3-sRGB-color-bars.v_e3` at 1.89x. The direct eight-point DCT below reduced
a fresh measurement of that file from 1.76x to 1.69x. A post-change spot
check put the nearby `P3-sRGB-color-bars.v_p3` and `.v_d1` files at 1.74x
and 1.72x respectively. The two Rec.2020 files that preceded them have also
been reduced:
`R2020-sRGB-blue.v_prog` fell from 2.51x to 1.45x with the folded-predictor
specialization, and `R2020-sRGB-blue.v_orient` fell from 1.95x to 1.34x with
the tiled transpose below. Files below ~1ms sit at much larger ratios purely
on fixed setup cost.

### Vectorize inverse RCT and apply channel permutations by ownership
The latest full-corpus checkpoint measured 18719.77ms against libjxl's
16344.30ms, 1.145x. Modular effort 1 still contributed 152ms of gap, and a
30-run side-by-side profile of `flower.m_e1` exposed a separate transform
cost below its already heavily specialised prefix-gradient loop:
`rct_inverse` took 389 self samples against 112 for libjxl's AVX2
`InvRCTRow<6>`.

Inverse RCT now processes eight signed samples at a time. AVX2 add/sub and
arithmetic right shift have the same wraparound behavior as the existing
unsigned scalar formulation, so this remains exact even at the int32 limits.
The common type 6 has its own branch-free kernel, matching libjxl's
compile-time specialisation. Other nonzero RCT types use the same vector row
shape. Input vectors are all loaded before the first possibly aliased output
store, so the transform writes directly to the permuted channel destinations
instead of transforming and then swapping every pixel in a second pass.
A transform with custom type zero is only a permutation and now moves the
three channel views without touching their image data.

The final profile put `rct_inverse6_avx2` at 223 self samples, down 42.7%,
against 99 for libjxl. Alternating all 73 effort-one files measured about
0.7% less normalized time; the improvement is broader than that preset
because all Modular encodings use RCT. The five-run full rerank measured
**18575.05ms against 16323.48ms, 1.138x**. Relative to the preceding clean
checkpoint, our column fell 144.72ms while libjxl's moved only 20.82ms.

All 1245 corpus outputs pass the libjxl oracle. Two related experiments were
rejected. Carrying an EPF horizontal SAD as a vector instead of a scalar was
profile-neutral and made no stable release difference. Globally aligning
allocations to 32 bytes and padding owned Modular rows to eight samples made
a ten-file mixed set about 0.4% slower after normalization.

### Reuse symmetric EPF pass-1 patch distances
Pass 1 evaluates five-sample patch distances to the four axial neighbours.
Two kinds of work were symmetric but repeated: a pixel's right-neighbour SAD
is the next pixel's left-neighbour SAD, and a row's downward SAD is the next
row's upward SAD. The AVX2 row kernel now shifts the right-distance vector to
form seven of the eight left distances and carries the eighth between
octets. One temporary float row carries downward distances between image
rows. Inactive sigma blocks break horizontal reuse, and upward reuse requires
both the current and previous sigma blocks to be active.

The accumulation order within every SAD and weighted output remains the
scalar top/centre/bottom/left/right order. Six representative outputs were
byte-identical to the pre-change executable, and seven selected VarDCT oracle
comparisons passed. On `flower.v_e3`, a 100-run side-by-side profile reduced
`epf_row_pass1_avx2` from 8029 to 6299 samples (-21.5%); timing moved from
61.45ms against 46.02ms to 59.68ms against 45.35ms. Alternating
saved-executable comparisons over seven EPF-heavy files measured
345.10-347.65ms after against 352.72-352.92ms before, about 1.5-1.8%.
Across all 782 generated VarDCT files the normalized aggregate gain is only
about 0.2-0.5%, because many files spend little time in pass 1.

Three related experiments were measured and reverted. Caching all four
pass-1 edge fields in three rows made the edge preparation plus pass slower
than recomputing the remaining distances. Packing the effort-one prefix
decoder's `(run,residual)` result into a 64-bit return regressed a four-file
set from about 320ms to 339-348ms. A direct, no-weighted-predictor Modular
loop modeled on libjxl's `PredictTreeNoWPNEC` was byte-identical on six
representative files, but all 73 responsive Modular files ranged from neutral
to about 1% slower after normalization, so it was also removed.

### Vectorize JPEG chroma upsampling and specialize common HF reads
A 220-run side-by-side profile of the 4:2:2 JPEG-transcode
`flower.png.im_q85_422.jpeg.jxl` measured 40.24ms against libjxl's 31.51ms,
1.28x. The horizontal chroma upsampler was the largest non-entropy target at
2505 samples. Its in-place right-to-left expansion now processes eight
samples with AVX2 or four with SSE2; vertical expansion uses matching
eight-/four-wide kernels. The operation order of each output sample is
unchanged. A post-change profile put horizontal upsampling at 1358 samples
(-45.8%) and the target at 38.95ms against 31.63ms, 1.23x.

The same profile put `jxl_write_hf_coeff` at 5530 self samples. The normal
one-block DCT8 order now caches its 64 transposed linear offsets instead of
unpacking coordinates and multiplying by the stride for every block.
Literal-only, zero-shift coefficient streams also bypass the general LZ77
state machine and the redundant coefficient shift. A later profile put the
coefficient loop at 5158 samples (-6.7%). Alternating seven-file
saved-executable comparisons measured 536.28ms with the offset cache against
538.60ms before it, then 530.67ms with the literal-only path against 533.76ms
without it.

All selected JPEG subsampling and VarDCT oracle comparisons pass. Experiments
that measured neutral or slower and were reverted: precomputing the XYB cube
root/intensity terms, fusing XYB conversion with the sRGB transfer function,
writing zero HF coefficients branchlessly, forcing the literal entropy
helper inline, and streaming EPF passes in 16-row tiles. The last was
pixel-identical but about 0.5% slower in an alternating seven-file A/B.

### Shorten self-correcting predictor dependencies
`flower_alpha.m_e9` initially measured 1.12x in a 40-run side-by-side
profile. Our `sc_predict` took 62997 samples, followed by ANS at 31017 and
`sc_record` at 17295. For accumulated errors up to 62, the weight formula's
log-derived shift is provably zero, so `sc_weight_one` now returns the
identical table expression directly. The three-element absolute maximum in
`sc_predict` is also written explicitly, removing the loop's select chain.

Across all 219 effort-3/7/9 Modular files, the weight specialization reduced
our summed time by 270-470ms in controlled saved-executable comparisons. On
six representative `splines` and `flower_alpha` files, the explicit maximum
reduced a further 1.3-2.3%. The post-change profile put `sc_predict` at 46478
samples, down 26%. The full corpus moved from 1.21x to **1.16x**.

The following alternatives were measured and reverted: extending the fixed
weight ranges through error 254, caching no-edge predictor neighbours, merging
the two default-WP branches, unrolling two packed-tree iterations, and growing
the prefix root table from 8 to 10 bits.

### Consume XYB rows while they are hot
XYB-to-linear conversion used to finish all three image planes before the
transfer-function pass reread them. The frame loop now applies the transfer
function to each row immediately after conversion, preserving the exact
per-sample arithmetic while keeping the newly written row cache-hot.

Six representative VarDCT files pass the oracle with max difference one.
Two alternating 12-run saved-executable comparisons measured 851-853ms for
the interleaved loop against 861-866ms for the previous loop, a repeatable
1-2% reduction on the set.

### Specialize identity weighted-predictor Modular trees
A 24-run side-by-side profile of `splines.m_e3` measured 327.84ms against
libjxl's 249.83ms, 1.31x. libjxl spent 44687 self samples in its
`DecodeModularChannelMAANS` specialization, while our equivalent work was
split across `sc_predict` (31004), `sc_record` (9557),
`jxl_modular_decode` (6159), `ans_read_symbol` (4560),
`jxl_dec_read_clustered` (2558), `predict_sample` (1076) and
`ma_get_leaf` (946).

When every surviving leaf uses the self-correcting predictor with offset zero
and multiplier one, and the stream does not use LZ77, decoding now takes a
dedicated identity-WP loop. It reads neighbours directly from the completed
output rows, so it avoids the generic predictor dispatch and two shadow row
buffers. A lazily cached 16 KiB cluster table replaces the 128 KiB leaf-pointer
table lookup in that loop. The generic effort-7 shape also gets a reduced
property builder when its folded tree only reads the four local gradients and
WP error, and both packed tree walkers evaluate their three independent
comparisons before selecting the next node, matching libjxl's dependency
shape.

The final 20-run focused benchmark measured:

| file | libjxl | jxldec | ratio |
|---|---:|---:|---:|
| `splines.m_e3` | 228.83ms | 279.57ms | 1.22x |
| `flower.m_e3` | 267.37ms | 289.56ms | 1.08x |
| `flower_alpha.m_e3` | 357.19ms | 386.80ms | 1.08x |
| total | 853.40ms | **955.94ms** | **1.12x** |

The same three-file total was 1050.74ms before this work. On the more general
trees, repeated three-file aggregates measured effort 7 at 1420.93ms against
1259.66ms (1.13x), and effort 9 at 1579.94ms against 1390.45ms (1.14x).
The final `flower_alpha.m_e7` profile measured 711.07ms against 646.45ms,
1.10x; its remaining large self-time buckets are the Modular loop,
`sc_predict`, ANS and `sc_record`.

Scoped inlining of the entropy read was neutral. Forcing private inline
copies of `sc_predict` and `sc_record` into the WP loop regressed the focused
total by 8.1%, so both were reverted. An eight-wide XYB inverse and a fused
three-channel dequant/CfL loop also produced no saved-executable improvement
and were reverted. The full corpus now measures 20.855s against libjxl's
17.198s, **1.21x**. 1245/1245 oracle comparisons pass, all 115 malformed-input
reproducers are clean under ASan, and the distribution amalgamation compiles
cleanly with clang and MSVC.

### Use the folded tree's weighted-predictor requirement
A controlled rerank selected `flower_small.ga.v_prog.jxl` at 20.17ms against
libjxl's 11.51ms, 1.75x. Its 120-run side-by-side winperf profile put
libjxl's `DecodeModularChannelMAANS` no-weighted-predictor loop first at 6572
self samples. Our matching work instead split across `ma_get_leaf` (4574),
`sc_predict` (4194), `ans_read_symbol` (2429), `jxl_modular_decode` (1441)
and `sc_record` (1175).

The mismatch was real. This tree globally uses the weighted predictor, but
the existing per-channel fold removes channel/stream decisions and can also
remove every branch that reads weighted-predictor property 15 or selects the
self-correcting predictor. `channel_need_sc` still came from the original
tree, so those folded channels allocated and cleared the predictor's five
error rows and ran `sc_predict` plus `sc_record` for every sample anyway.
The folded tree is now rescanned when, and only when, the original tree used
weighted prediction. If its surviving nodes do not need it, predictor state
and both per-sample operations are skipped. Trees that never used it take
the old short-circuit path and pay no scan.

The same profile also justified a specialization that was neutral on the
single target but useful across lossless Modular: when no property reaches a
previous channel, a dedicated walker indexes all three packed tests directly
from the 16 local-property slots. The choice is outside the pixel loop, so it
removes three range tests from every packed tree entry. Exact HEAD/current
saved-executable runs measured:

| set | before | after |
|---|---:|---:|
| `flower_small.ga.v_prog` | 19.59-20.00ms | **15.25-15.41ms** |
| all 73 `v_prog` | 761.40ms | **693.23ms (-9.0%)** |
| all 73 `lm_d1` | 1159.39ms | **1132.30ms (-2.3%)** |

The final profile measured 15.93ms against libjxl's 12.37ms. `sc_predict`
and `sc_record` disappeared from the hot list; the complete trace fell from
35950 to 30214 samples. The full corpus sweep measured 20.192s against
libjxl's 16.179s, **1.25x**. 1245/1245 oracle comparisons pass, all 115
malformed-input reproducers are clean under ASan, and the distribution
amalgamation compiles cleanly with clang and MSVC.

### Specialize the one-block HF coefficient loop
A fresh default-output sweep measured 21.568s against libjxl's 17.093s,
1.26x. A controlled rerank initially selected `rgb-to-gbr-test.v_e3.jxl` at
51.57ms against 31.71ms, but its side-by-side profile was the already-audited
general Modular shape: `sc_predict`, the MA walk, ANS and `sc_record`.
Unrolling `sc_record` and replacing its four-word copies with SSE2 were
neutral under alternating runs and were reverted.

The independent VarDCT gap was clearer on `flower.v_icc.jxl`. Its 220-run
baseline measured 67.76ms against libjxl's 46.30ms. Our
`jxl_write_hf_coeff` took 6775 self samples (6.4%) while libjxl selected a
block-size-specific `DecodeACVarBlock` implementation. Our single generic
loop instead recomputed the variable-block shifts and their bounds for every
coefficient, even though the normal 8x8 case has exactly one block.

One-block transforms now use a dedicated 63-coefficient loop. It preserves
the same ANS reads, zero-density contexts, coefficient order and progressive
integer accumulation, but folds `num_blocks_log` to zero. The coordinate
transpose and output-plane base are resolved once per varblock/channel, and
each adjacent `(dx,dy)` pair is loaded together. Larger transforms retain the
generic loop unchanged.

Alternating saved-executable timings reduced `flower.v_icc` from
64.65-64.79ms to **63.51-63.78ms**, about 1.5-2.0%. Across all 73 `v_e3`
files, our aggregate fell from 834.00-835.55ms to **832.49-833.36ms**;
across 66 `v_icc` files it fell from 676.93-677.33ms to
**675.80-675.95ms**. The post-change profile measured 65.72ms against
libjxl's 46.00ms. `jxl_write_hf_coeff` fell from 6775 to **6351 self
samples (-6.3%)**, and the complete trace fell from 105764 to
**102330 samples (-3.2%)**.

A final full sweep measured 20.365s against libjxl's 16.236s, **1.25x**.
Two other profile-guided experiments were rejected: a min/max form of output
quantization was neutral over alternating 400-run tests, and an eight-wide
Gaborish plane kernel regressed the normalized ratio because that filter is
bandwidth-bound. `bun cmd/tests.ts -all` is 1245/1245 and all 115 ASan fuzz
reproducers are clean. The amalgamation compiles warning-free under clang and
MSVC.

### Keep transposed BGRA32 in the tiled SIMD output path
A fresh full BGRA sweep exposed four Rec.2020 orientation files as the
largest substantial regressions: green, blue, color-ring and color-bars were
2.02x, 1.92x, 1.90x and 1.88x respectively. The earlier BGRA row packer did
not reach them because the specialized 8x8/4x4 transposed RGBA kernels still
had a `!bgr` guard. A 220-run side-by-side profile of
`R2020-sRGB-green.v_orient.jxl` measured ours at 31.32ms against libjxl's
17.15ms, with 9957 self samples (21.3% of the combined trace) in the generic
`write_pixels` path.

The tiled AVX2 and SSE2 transpose kernels now accept BGRA directly, selecting
their first and third source planes once before quantizing the tile. This
keeps orientation output in contiguous SIMD stores without adding a
post-decode swizzle. Alternating best-of-400 saved-executable timings reduced
the green target from 29.87-29.88ms to **20.82ms (-30.3%)**. Across the four
Rec.2020 orientation files, best of 200, our total fell from 114.51ms to
**80.31ms (-29.9%)** and the aggregate ratio moved from 1.89x to **1.36x**.

The post-change profile measured 21.33ms against libjxl's 16.67ms, 1.28x.
Output self samples fell from 9957 to **1273 (-87.2%)**, while total combined
trace samples fell from 46644 to **36104 (-22.6%)**. The full BGRA sweep
remains 1.25x overall after rounding, but all four orientation outliers are
gone; the largest substantial remaining entries are unrelated prefix-gradient,
EPF/spline and general Modular paths.

Forced-scalar output is byte-identical to the new SIMD paths for orientations
5 through 8, covering the 8x8 AVX2 kernel, the 4x4 SSE2 fallback, the generic
non-multiple tail and a real-alpha image. `bun cmd/tests.ts -all` is
1245/1245 and all 115 ASan fuzz reproducers are clean. The amalgamation
compiles warning-free under clang and MSVC.

### Pack Sumatra's BGRA32 output eight pixels at a time
After the forward RGB packer, the default-output full sweep remained 1.26x
overall. Fresh side-by-side profiles found no new general Modular opening:
`P3-sRGB-blue.v_e3` spent the same dominant time in the already-audited MA
tree, predictor and entropy loop. On `splines.v_e3`, EPF pass 1 was still the
largest gap (9158 self samples against libjxl's 5317), but generated assembly
confirmed the same register-pressure tradeoff whose reload form was already
measured and rejected.

The application path was much less optimized. Sumatra requests RGBA32 and
sets `jxl_ctx_set_bgr`, but both SIMD packers were guarded by `!bgr`, leaving
BGRA32 on the scalar per-pixel output loop. The AVX2 packer now selects B or R
as its first plane once per row and writes eight BGRA pixels in one 32-byte
store. The four-wide SSE2 path swaps its already-quantized R/B vectors before
packing, covering non-AVX2 machines, tails and nontrivial orientations.
`cmd/bench.ts` and `cmd/prof.ts` gained `-bgra` so this consumer path can be
measured directly against libjxl's corresponding RGBA32 decode.

Alternating best-of-400 saved-executable timings on
`P3-sRGB-color-bars.v_e3` reduced ours from **14.20-14.23ms to 12.00ms**,
15.5%, and the in-process ratio from 1.91-1.95x to 1.66x. Across five
representative effort-3 files, best of 100, our total fell from 218.58ms to
**191.77ms (-12.3%)**; libjxl was 124.19/124.22ms and the aggregate ratio
moved from 1.76x to **1.54x**. A final 220-run `winperf -print-agent`
profile measured 12.65ms against libjxl's 8.41ms, 1.51x; `write_pixels` was
down to 387 self samples, 1.9% of the combined trace.

BGRA output is an exact R/B swap of RGBA output on both opaque and alpha
files. Forced-scalar and SIMD builds are byte-identical on direct RGB, real
RGBA-with-alpha and orientation-5 controls. `bun cmd/tests.ts -all` is
1245/1245, all 115 ASan fuzz reproducers are clean, and the amalgamation
compiles warning-free under clang and MSVC.

Three independent experiments were rejected before this retained change:
directly entering a fixed DCT16 leaf reduced DCT profile samples by 9.7% but
was neutral in release timings; precomputing EPF inverse sigma removed
repeated divides but left `splines.v_e3` inside its 58.12-58.49ms baseline
band; and folding XYB intensity scaling into the inverse matrix measured
58.28ms on the same target, also neutral.

### Pack forward RGB24 and RGBA32 eight pixels at a time
The post-EPF rerank put `flower_small.ga.v_prog` at 1.73x. Its 220-run
side-by-side profile measured 20.70ms against libjxl's 12.12ms and was the
already-audited general Modular shape: `ma_get_leaf`, `sc_predict`, the ANS
read and `sc_record` dominate. The earlier threshold, fused-loop, row-storage,
bit-scan and force-inline experiments cover that path, so it was left alone.

The independent output gap remained on the RGB color-bars files. The
committed profile had 658 self samples in `write_pixels` versus 316 in
libjxl's write stage. Normal forward RGB24/RGBA32 output was still four-wide:
eight RGB24 pixels took two SIMD quantization groups followed by eight
overlapping scalar stores.

The new AVX2 row kernel quantizes eight pixels from all planes together.
RGBA32 is already eight packed 32-bit lanes and needs one 32-byte store.
For RGB24, `vpshufb` removes the unused fourth byte in each 128-bit half,
leaving two 12-byte groups; two overlapping 16-byte stores write them, and
the next vector or existing tail overwrites the four-byte overhang. The
runtime AVX2 check is now hoisted out of the row loop.

Across `P3-sRGB-color-bars.v_e3` and `.v_icc`, alternating best-of-400
timings reduced our total from 24.06ms to **23.40-23.66ms**, about
1.7-2.7%; the in-process ratio moved from 1.70x to 1.68x. Across all 73
`v_e3` files, 12 runs each, the aggregate ratio moved from 1.55x to
**1.52-1.53x**, a 0.9-1.4% normalized reduction.

The final 220-run target profile measured 12.23ms against libjxl's 7.89ms,
**1.55x**. The `write_pixels` hot line fell from 658 to 322 samples,
**51.1%**, and combined samples fell from 20290 to 19587, 3.5%. The
five-run full sweep measured 20736.79ms against libjxl's 16454.36ms,
**1.26x** overall.

All 1245 corpus outputs are byte-identical to the pre-change executable, all
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Keep EPF pass 1 inside an AVX2 row kernel
The stable rerank put `P3-sRGB-color-bars.v_e3` and `hdr_room.m_e1` at
1.80x. The latter's prefix-coded gradient loop has already resisted several
focused experiments, while a 220-run side-by-side winperf trace of the
color-bars file put our `epf_row8_pass1` at 2611 self samples versus 1428
for libjxl's complete AVX2 EPF1 stage. The profile measured 13.09ms against
libjxl's 7.92ms, **1.65x**.

The old dispatcher called the AVX2 kernel once per eight pixels. Pass 1 now
crosses the runtime-selected AVX2 boundary once per interior row and inlines
the octet body into that row loop. This removes the repeated call and
AVX/SSE handoff. The four distance vectors and three output sums also have
names rather than small indexed arrays, and the four weight steps are
explicit. That prevents MSVC from spilling the seven vectors into a
600-byte stack frame. Tap order, channel order, and every floating-point
operation are unchanged.

Alternating saved-executable timings, best of 400, reduced the target from
12.43ms to **11.99-12.15ms**, about 2.3-3.5%. Across all 73 `v_e3` files,
12 runs each, our aggregate fell from 859.63ms to **846.44-846.86ms**,
1.5%, while libjxl held at 550-552ms.

The final 220-run profile measured 12.51ms against libjxl's 7.91ms,
**1.58x**. The pass-1 kernel fell from 2611 to 2210 self samples,
**15.4%**, and combined samples fell from 20605 to 20290. The five-run full
sweep measured 20886.67ms against libjxl's 16548.34ms, **1.26x** overall.

A separate attempt to shorten vector live ranges by reloading four shared
positions was neutral in release timings and was reverted. All 782 generated
VarDCT corpus outputs are byte-identical to the pre-change executable, all
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Inline fixed DCT16 leaves and widen VarDCT dequantization
After the 4x upsampling work, `P3-sRGB-color-bars.v_icc` was one of the
remaining stable high-ratio files. A 220-run side-by-side winperf baseline
measured 12.76ms against libjxl's 7.95ms, **1.61x**. `dct_1d_v8` took 1453
self samples (7.0%) and `jxl_dequant_varblock` took 707 (3.4%). EPF was
larger in aggregate, but the earlier exact-operation-order batching and
reciprocal experiments had both regressed it.

The eight-point AVX2 DCT body is now a fixed inline leaf. A new fixed
sixteen-point branch calls that leaf directly for its two halves, avoiding
two runtime-sized recursive dispatches; larger transforms also reach this
branch recursively. Dequantization now processes eight coefficients per
iteration on AVX2 machines, with one runtime dispatch per varblock. Its
comparison/select and two final multiplies preserve the scalar/SSE2
operation order.

Alternating saved-executable timings, best of 300, reduced the target from
12.23-12.31ms to **11.79-11.82ms**, about 3.4-4.2%. The DCT-only
intermediate measured 12.06-12.09ms. Across all 66 `v_icc` files, 15 runs
each, our aggregate fell from 697.24ms to **686.37-686.53ms**, 1.5-1.6%;
the DCT-only build measured 692.57ms.

The final 220-run profile measured 12.60ms against libjxl's 8.04ms,
**1.57x**. `dct_1d_v8` fell from 1453 to 1192 self samples, **18.0%**, and
`jxl_dequant_varblock` fell from 707 to 464, **34.4%**. Combined samples
fell from 20696 to 19975, 3.5%. The five-run full sweep measured 20838.95ms
against libjxl's 16403.28ms, **1.27x** overall.

All 1245 corpus outputs are byte-identical to the pre-change executable, all
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Share 4x upsampling taps by output row
After the 16-bit output work, `flower.v_rs4` measured 34.64ms against
libjxl's 19.62ms, **1.77x**. Its 120-run side-by-side winperf trace measured
35.23ms against 21.86ms, **1.61x**, and put 32.0% of our decode in
upsampling. `up_block8` alone took 5455 self samples, 18.2%, versus 4089,
13.7%, for libjxl's corresponding AVX2 kernel.

A 4x block has sixteen output positions, all using the same 25 input vectors.
The general output-outer loops loaded those vectors separately for all
sixteen filters and once more for min/max: 425 vector loads. The new
specialization computes the four horizontal phases of one output row
together, then moves to the next row. Folding min/max into the first row's
tap walk reduces the block to 100 input loads without trying to keep all
sixteen accumulators live. Every accumulator still sees taps 0 through 24 in
the original order, with separate multiply and add operations.

Alternating saved-executable timings, best of 300, reduced the target from
33.74ms to **30.51-30.62ms**, about 9.3-9.6%. Across all 73 `v_rs4` files,
30 runs each, our aggregate fell from 276.09ms to **248.53-249.06ms**,
9.8-10.0%.

The final 120-run profile measured 31.95ms against libjxl's 21.84ms,
**1.46x**. `up_block8` fell from 5455 to 3749 self samples, **31.3%**, now
slightly below libjxl's 3879 samples for its kernel. Combined samples fell
from 29900 to 27714, 7.3%. The five-run full sweep remained **1.28x** and
moved only 0.04%, within sweep noise.

All 1245 corpus outputs are byte-identical to the pre-change executable, all
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Pack direct 16-bit RGB/RGBA output into 64-bit stores
After the 2x upsampling work, `hdr_room.m_e1` was again the worst stable
ratio: 9.16ms against libjxl's 5.14ms in a 150-run rerank. A 240-run
side-by-side winperf trace measured 9.33ms against 5.08ms, **1.84x**. The
prefix-coded gradient loop remained the main difference, but the independent
`write_pixels` tail took 809 self samples, 5.3%, versus libjxl's AVX2
8-bit output stage taking about 2%.

Native output for this image is RGB48. Quantization was already four-wide,
but the generic interleave wrote twelve separate 16-bit components for every
four pixels. The new direct, forward-row path combines each pixel into one
64-bit value. RGB48 stores six useful bytes and deliberately overlaps the
first two bytes of the next pixel, which that pixel immediately overwrites;
four scalar tail pixels keep the final overhang inside the row. RGBA64 fills
all eight bytes without overlap.

Alternating saved-executable timings, best of 300, reduced the target from
8.97-9.04ms to **8.67-8.74ms**, about 3-4%. Across all 17 `hdr_room`
variants, 50 runs each, our aggregate fell from 330.24ms to
**323.14-323.22ms**, 2.1%.

The post-change 240-run profile measured 8.92ms against libjxl's 5.18ms,
**1.72x**. `write_pixels` fell from 809 to 442 self samples, **45.4%**, and
combined samples fell from 15136 to 14702. The full sweep reduced our summed
time another 31.25ms; the corpus ratio remains **1.28x** after rounding.

Two entropy-loop experiments were rejected before taking this independent
win. Forcing the shared `pfx_read` routine inline grew the hot decoder and
regressed the target from about 9.0ms to 9.6ms. Consuming RLE residuals in
branch-free spans added enough control flow to regress it to 9.4ms. Both were
reverted.

All 1245 corpus outputs are byte-identical to the pre-change executable, all
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Reuse 2x upsampling taps across all four outputs
Once effort-one prefix decoding approached the VarDCT ratios,
`colorful_chessboards.v_rs2` measured 12.62ms against libjxl's 6.82ms,
**1.85x**. Its 180-run side-by-side winperf trace put 26.8% of our decode in
upsampling and 20.5% in `up_block8` alone (3275 self samples), versus 8.1%
for libjxl's corresponding AVX2 row kernel.

The eight-wide kernel was load-bound for a structural reason. A 2x block has
four output positions, all using the same 25 input vectors, but the
output-outer loops loaded those vectors independently for every output and
then a fifth time for min/max: 125 vector loads. The new 2x specialization
walks the taps once, updates four side-by-side accumulators, and derives the
clamp bounds from the same vectors. Each accumulator still sees taps 0
through 24 in the original scalar order, so multiply/add rounding is
unchanged.

Alternating saved-executable timings, best of 300, reduced the target from
12.39-12.47ms to **10.61-10.63ms**, about 15%. Across five representative
2x-resampled files, 50 runs each, our aggregate fell from 142.24-143.86ms to
**123.81-124.18ms**, a stable 13-14% reduction.

The post-change 180-run profile measured 10.97ms against libjxl's 7.98ms,
**1.37x**. `up_block8` fell from 3275 to 1946 self samples, **40.6%**, and
combined samples fell from 15949 to 14630. The full sweep reduced our summed
time by 384.91ms; the corpus ratio remains **1.28x** after rounding.

All 1245 corpus outputs are byte-identical to the pre-change executable, all
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Zero-field hybrid uint and packed prefix entries
After the bit-reader work, `hdr_room.m_e1` still spent almost all of its time
in `pfx_read`, `read_uint`, and the gradient RLE loop. A temporary gated dump
of the parsed entropy configuration showed that every literal cluster uses
`split=1, msb_in_token=0, lsb_in_token=0`; the run-length configuration also
has both token fields zero, with `split=16` and exponent 4.

With both token fields empty, the general hybrid-uint expression reduces to
reading `n = split_exponent + token - split` bits and setting bit `n`. A
guarded helper now uses that form in the effort-one RLE path, while any
different configuration retains the generic decoder. This removes several
variable shifts and the five nonvolatile-register saves visible in MSVC's
generic `read_uint` assembly.

Best-of-500 alternating saved-executable timings reduced `hdr_room.m_e1`
from 9.95-9.96ms to **9.05-9.13ms**, another 8-9%. Across five representative
effort-one files, 50 runs each, our aggregate fell from 295.93-304.73ms to
**280.47-281.21ms**, a stable 5-8% reduction. A 140-run profile measured
9.53ms against libjxl's 5.28ms, 1.80x, and `read_uint` disappeared as a
standalone hot function.

The prefix lookup table already occupied four bytes per entry, but its
symbol, length, and nested flag were fetched as separate struct fields.
Storing the same values as one numeric packed word lets the decoder fetch
them with one aligned 32-bit load and extract them in registers. This smaller
follow-up reduced `pfx_read` from 1444 to 1407 self samples; alternating tests
measured about 1% on the target and 0.6% across three large prefix files.
The final 140-run profile measured 9.52ms against 5.40ms, 1.76x.

The full-corpus ratio improved from 1.29x to **1.28x**. All 1245 corpus
outputs are byte-identical to the pre-change executable, all 115 ASan fuzz
reproducers are clean, and the regenerated amalgamation compiles without
warnings under clang and MSVC.

### Single-load bit refill and derived stream position
After the gradient-RLE work, `hdr_room.m_e1` still measured 10.86-10.89ms
against libjxl's roughly 5ms. Its profile put `jxl_br_refill` at 455 self
samples, next to the prefix decoder. Inspecting MSVC's assembly explained
why: the explicit little-endian expression compiled to eight byte loads and
a chain of shifts and ORs rather than one unaligned load.

The full-width refill now uses `memcpy`, which both MSVC and clang recognize
as a single 64-bit load; a compile-time byte swap retains the same result on
big-endian targets. That alone reduced the target to 10.47-10.52ms and
removed `jxl_br_refill` from winperf's top-function list.

The same assembly also exposed a load/add/store of `bits_read` for every
consumed entropy symbol. That field was redundant: `byte_pos * 8 - nbits`
is always the exact consumed position. Refill adds equal counts to pulled
bytes and buffered bits, consume subtracts buffered bits, seek establishes
the invariant with an empty buffer, and truncation empties the remaining
buffer at the end. Deriving the position at the handful of callers removed
the per-symbol memory traffic and reduced the target again to 9.90-9.96ms.
Together the two changes are about **9%** faster than the committed baseline.

A final 120-run side-by-side profile measured 10.42ms against libjxl's
5.54ms, **1.88x**, with 8205 combined samples. The intermediate single-load
profile measured 10.82ms against 5.33ms, 2.03x, with 8458 samples;
`pfx_read` fell from 1403 to 1227 self samples after removing the counter.
The full-corpus sweep improved from 1.30x to **1.29x**.

All 1245 corpus outputs are byte-identical to the pre-change executable. All
115 ASan fuzz reproducers are clean, and the regenerated amalgamation
compiles without warnings under clang and MSVC.

### Cache effort-one RLE residuals and split predictor edges
The `hdr_room.m_e1` finalist's 100-run side-by-side winperf trace measured
11.62ms against libjxl's 5.23ms, **2.22x**. Our time was concentrated in
`jxl_modular_decode` (1250 self samples), `read_uint` (1111), `pfx_read`
(943), and `jxl_br_refill` (432); libjxl's complete corresponding
`DecodeModularChannelMAANS<1>` took 1827.

The distance-one fast path already carries the packed residual across an LZ
run, but it unpacked that unchanged residual again for every repeated pixel.
It also selected the north/west/northwest edge cases three times per sample.
The loop now carries the unpacked residual as libjxl does, handles the first
row and first column separately, and leaves the interior gradient loop free
of those edge tests. Entropy state and gradient arithmetic are unchanged.

Alternating saved-executable tests over five representative effort-one files,
40 runs each, measured 318.42-322.48ms before and **311.02-311.79ms** after,
a stable **2.3-3.3%** reduction. On `hdr_room.m_e1`, best-of-300 timings moved
from 11.15ms to 10.63-10.90ms. A post-change profile measured 11.33ms against
5.48ms, 2.07x; combined samples fell from 7360 to 7176 and
`jxl_modular_decode` fell from 1250 to 1196 self samples.

Fusing the prefix lookup and hybrid-uint extra-bit read into one buffer
advance was also tested. It measured 10.92-11.18ms against 10.91-10.92ms for
the separate reads, so it was discarded: avoiding a second shift did not
repay the less selective refill behavior.

All 1245 corpus outputs are byte-identical to the pre-change executable, so
the existing `1245/1245` libjxl verdict is unchanged. All 115 ASan fuzz
reproducers are clean, and the regenerated amalgamation compiles without
warnings under clang and MSVC.

### AVX2 horizontal inverse squeeze
After vertical squeeze was vectorized, the same profile left
`squeeze_inverse_h` at 786 self samples, versus 235 for libjxl's AVX2
implementation. Horizontal lifting is serial across x because each odd
output becomes the next sample's left neighbor, so adjacent columns cannot
be SIMD lanes. Adjacent rows are independent, however.

The new kernel loads eight rows at a time and transposes each 8x8 block so
one vector holds the same column from all rows. It then advances the
left-neighbor state horizontally through eight vector lifting steps,
transposes the even and odd results back, and interleaves them into the
output rows. Horizontal and vertical squeeze now share the same exact
branchless AVX2 tendency calculation; partial row/column blocks and extreme
int32 samples retain the scalar/int64 path.

Alternating saved-executable A/B, best of 200:

| file | vertical AVX2 only | horizontal + vertical AVX2 |
|---|---:|---:|
| `cvo9xd_keong_macan_grayscale.lm_d1` | 9.51ms (1.64x) | **7.98ms (1.38x)** |
| `flower_small.g.lm_d1` | 10.40ms | **9.43ms** |
| `colorful_chessboards.lm_d1` | 45.70ms | **40.90ms** |
| total | 65.61ms | **58.30ms** |

That is a **16.1%** reduction on the target and 11.1% across the three-file
squeeze set. The 100-run side-by-side profile measured 9.05ms against
libjxl's 6.67ms, down from 10.44ms against 7.09ms. Combined samples fell
from 7626 to 7125, and horizontal squeeze fell from 786 self samples to 240,
a **69.5%** reduction. Our horizontal kernel is now the same size in the
profile as libjxl's (240 versus 242 self samples); the remaining target gap
is back in ANS decoding and MA-tree lookup.

All 1245 corpus outputs are byte-identical to the pre-SIMD executable,
including the target's SHA-256. A separate `JXL_NO_AVX2` clang build matches
the target as well. The full libjxl oracle remains `1245/1245 ok`, all 115
ASan fuzz reproducers are clean, and the regenerated amalgamation compiles
without warnings under clang and MSVC.

### AVX2 vertical inverse squeeze
After the effort-one RLE fast path, the next stable target was
`cvo9xd_keong_macan_grayscale.lm_d1.jxl`. A best-of-100 baseline measured
10.85ms against libjxl's 5.89ms, **1.84x**. Its 100-run side-by-side
winperf trace measured 11.15ms against 6.47ms and showed that our inverse
squeeze was still scalar arithmetic: `squeeze_inverse_h` took 768 self
samples and `squeeze_inverse_v` took 575, versus 245 and 169 respectively
for libjxl's AVX2 implementations.

The vertical pass already processes a cache-line-wide strip of independent
columns, so its tendency and lifting arithmetic now runs eight columns at a
time. The branchless formulation matches libjxl's `FastUnsqueeze`: division
of a non-negative difference by three is an integer multiply-high, the
monotonicity and two clamps become masks, and signed division by two is an
arithmetic shift after correcting negative odd values. Inputs outside the
range where every intermediate is provably representable in int32 fall back
to the existing scalar/int64 calculation, preserving behavior for extreme
samples as well as ordinary images.

Alternating saved-executable A/B, best of 200:

| file | scalar | AVX2 |
|---|---:|---:|
| `cvo9xd_keong_macan_grayscale.lm_d1` | 10.79ms (1.83x) | **9.61ms (1.65x)** |
| `flower_small.g.lm_d1` | 11.64ms | **10.51ms** |
| `colorful_chessboards.lm_d1` | 48.83ms | **45.69ms** |
| total | 71.26ms | **65.81ms** |

That is a **10.9%** reduction on the target and 7.6% across the three-file
squeeze set. The post-change 100-run trace measured 10.44ms against 7.09ms;
combined samples fell from 8072 to 7626, and `squeeze_inverse_v` fell from
575 self samples to 120, a **79.1%** reduction. Horizontal squeeze is now
the remaining transform hotspot.

All 1245 corpus outputs are byte-identical to the pre-change executable,
including the target's SHA-256. A separate `JXL_NO_AVX2` clang build matches
the target as well. The full libjxl oracle remains `1245/1245 ok`, all 115
ASan fuzz reproducers are clean, and the regenerated amalgamation compiles
without warnings under clang and MSVC.

### Distance-one Modular RLE fast path
A fresh best-of-five sweep over all 1245 files measured 22761.46ms against
libjxl's 16867.43ms, **1.35x**, and moved the worst meaningful ratio to the
effort-one Modular path. A best-of-50 finalist run measured
`500px_cvo9xd_keong_macan_srgb8.m_e1.jxl` at 9.04ms against 4.70ms,
**1.93x**. Its 100-run side-by-side winperf trace measured 9.28ms against
4.87ms and split our work across `jxl_modular_decode` (1255 self samples),
`read_uint` (865) and `pfx_read` (658). libjxl's complete
`DecodeModularChannelMAANS<1>` took 1710 self samples.

The file has exactly the stream shape covered by libjxl's
`HuffRleOnly`/gradient fast track: the MA tree tests only the channel,
every leaf is the identity gradient predictor, entropy coding is prefix
based, and the LZ77 distance histogram is the constant value one. Repeats
therefore need only the preceding residual and a remaining-run counter.
The new guarded path carries those two values directly across rows and
channels instead of sending every repeated residual through the generic
4 MB LZ77 history window. Streams whose tree, predictor, transform, entropy
mode or distance histogram differs still use the general decoder.

Best release timings:

| measurement | before | RLE1 fast path |
|---|---:|---:|
| ours | 9.04ms (50 runs) | **7.84ms** (100 runs) |
| libjxl | 4.70ms | 4.39ms |
| ratio | 1.93x | **1.79x** |

That is a **13.3%** reduction in our decoder. The post-change 100-run trace
measured 8.38ms against 4.85ms, **1.73x**; combined samples fell from 6107
to 5741, and `jxl_modular_decode` fell from 1255 self samples to 1061.
`pfx_read` and `read_uint` were essentially unchanged, confirming that the
gain came from bypassing general LZ bookkeeping. Forcing those entropy
helpers inline and skipping the fixed predictor's small scratch rows were
both neutral in alternating saved-executable tests, so neither experiment
was retained.

All 73 `m_e1` corpus outputs are byte-identical to the pre-change
executable, including the target's SHA-256. The full libjxl oracle remains
`1245/1245 ok`; the clang/ASan fuzz harness builds without warnings and all
115 reproducers are clean. The regenerated amalgamation also compiles
without warnings under clang and MSVC.

### Direct eight-point SIMD DCT
After the BT.709 work, a fresh best-of-50 baseline for
`P3-sRGB-color-bars.v_e3.jxl` measured 13.51ms against libjxl's 7.67ms,
**1.76x**. Its 100-run side-by-side winperf trace measured 14.36ms against
8.16ms. EPF was the largest aggregate cost, but batching a whole row through
its AVX2 kernel did not produce a reliable release-build gain and increased
the kernel's profile samples from 1043 to 1171. Substituting the approximate
reciprocal used by libjxl changed pixels and regressed 13.51ms to 13.59ms.
Both experiments were discarded.

The next isolated gap was the generic SIMD inverse DCT recursion.
`dct_1d_v8` occupied 382 self samples / 4.0% of the combined trace. Both the
four-wide and eight-wide implementations now handle the overwhelmingly
common eight-point transform directly with the existing four-point kernel,
avoiding the generic split plus two recursive calls. The arithmetic and its
order are unchanged.

Matched best of 50:

| measurement | before | direct DCT8 |
|---|---:|---:|
| ours | 13.51ms | **12.99ms** |
| libjxl | 7.67ms | 7.70ms |
| ratio | 1.76x | **1.69x** |

That is a **3.8%** reduction in our decoder. The post-change 100-run trace
measured 13.31ms against 8.18ms; combined samples fell from 9649 to 9399,
and `dct_1d_v8` fell from 382 self samples to 216, a 43.5% reduction.
EPF remains the largest cost, but the two rejected experiments above show
that its remaining gap needs a different approach.

All 782 generated VarDCT corpus outputs are byte-identical to the pre-change
executable, including the target's SHA-256. A separate `JXL_NO_AVX2` clang
build matches as well. The full libjxl oracle remains `1245/1245 ok`, all
115 fuzz reproducers are clean, and the amalgamation compiles without
warnings under clang and MSVC.

### Eight-wide BT.709 transfer function
After noise synthesis stopped dominating its preset, the next slowest
meaningful file was `P3-sRGB-color-bars.v_2020.jxl`. A fresh best-of-50
baseline measured 16.10ms against libjxl's 8.79ms, **1.83x**. Its 100-run
side-by-side winperf trace measured 16.51ms against 10.15ms and put
`jxl_linear_to_tf` at 1284 self samples / 10.8% of the entire combined
trace. libjxl's complete eight-wide FromLinear stage occupied 7.4%
inclusively.

The existing BT.709 path evaluated libjxl's rational `FastLog2f` and
`FastPow2f` approximations four lanes at a time. It now has an AVX2 twin:
eight lanes perform the same integer range reduction, polynomial operations,
floor correction and divisions in the same order, without FMA. SSE2 remains
the fallback and handles the four-sample tail.

Matched best of 50:

| measurement | before | AVX2 |
|---|---:|---:|
| ours | 16.10ms | **14.90ms** |
| libjxl | 8.79ms | 9.18ms |
| ratio | 1.83x | **1.62x** |

That is a **7.5%** reduction in our decoder. The post-change 100-run trace
measured 14.92ms against 9.83ms. Combined samples fell from 11855 to 10840,
and `jxl_linear_to_tf` fell from 1284 self samples / 10.8% to 654 / 6.0%.
Inverse DCT is now the largest self-time function on the file; the remaining
gap is distributed across DCT, EPF, entropy decoding and output.

All 66 `v_2020` corpus outputs are byte-identical to the pre-change
executable, including the target's SHA-256. A separate `JXL_NO_AVX2` build
matches as well. The full libjxl oracle remains `1245/1245 ok`, all 115 fuzz
reproducers are clean, and the amalgamation compiles without warnings under
clang and MSVC.

### AVX2 noise synthesis and application
After the grayscale JPEG optimization, the next slowest meaningful file was
`P3-sRGB-color-bars.v_noise.jxl`. A stable best-of-50 baseline measured
19.68ms against libjxl's 10.64ms, **1.85x**. A 100-run side-by-side winperf
trace measured 20.22ms against 11.59ms and put `jxl_render_noise` at 2305
self samples / 16.8% of the combined trace, versus 520 / 3.8% for libjxl's
noise convolution stage.

Most of our samples were in two scalar loops. Noise-strength interpolation
and the correlated three-plane update now run eight pixels at a time; AVX2
gathers the two LUT entries for each lane, then retains the scalar
multiply/add order without FMA. The eight independent XorShift128+ lanes now
advance together with 64-bit AVX2 operations, convert all 16 resulting
32-bit words to `[1, 2)` floats by editing their exponent bits, and store full
batches directly into the raw-noise plane. Partial batches keep a small
temporary so they cannot overwrite the end of a group.

Best timings:

| measurement | before | after |
|---|---:|---:|
| ours | 19.68ms (50 runs) | **15.59ms** (100 runs) |
| libjxl | 10.64ms | 9.87ms |
| ratio | 1.85x | **1.58x** |

That is a **20.8%** reduction in our decoder. The final 100-run profile
measured 16.39ms against 11.45ms; combined samples fell from 13724 to 12398.
`jxl_render_noise` fell from 2305 self samples / 16.8% to 828 / 6.7%, and its
inclusive share fell from 21.6% to 12.1%. The inverse DCT is now the largest
self-time function in our decoder on this file, so there is no longer a
single noise loop dominating the libjxl gap.

All 73 `v_noise` corpus outputs are byte-identical to the pre-change
executable, including the target's SHA-256. A separate `JXL_NO_AVX2` build
matches as well. The full libjxl oracle remains `1245/1245 ok`, all 115 fuzz
reproducers are clean, and the amalgamation compiles without warnings under
clang and MSVC.

### Skip discarded grayscale JPEG channels
A fresh best-of-five corpus sweep measured 22181.15ms against libjxl's
16382.77ms, **1.35x** overall. Its slowest meaningful ratio was
`flower.png.im_q85_gray.jpeg.jxl`: 49.20ms against 23.04ms, **2.14x**.
A 100-run side-by-side winperf trace measured 50.53ms against 26.19ms and
showed three independent costs:

- `write_pixels` took 2485 self samples (7.8%) to quantize a contiguous GRAY8
  result through the generic per-component output loop.
- `jxl_write_hf_coeff` plus inverse DCT and dequantization reconstructed all
  three JPEG YCbCr planes even though grayscale output retains only
  `Y + 1.402 Cr`.
- the full YCbCr-to-RGB conversion generated two color planes that were
  immediately discarded.

Contiguous non-transposed GRAY8 output now has an SSE2 kernel that quantizes
and packs 16 pixels per iteration. Grayscale JPEG frames convert only the
retained gray plane and then release the unused planes. When color transform
application is requested, the decoder still consumes every Cb entropy symbol
and updates its coefficient contexts, but skips coefficient placement,
dequantization, inverse DCT and chroma-from-luma work for that discarded
plane.

Best of 50:

| measurement | before | after |
|---|---:|---:|
| ours | 49.25ms | **39.81ms** |
| libjxl | 23.73ms | 23.41ms |
| ratio | 2.08x | **1.70x** |

That is a **19.2%** reduction in our decoder. The post-change 100-run trace
measured 39.53ms against 25.86ms. Combined samples fell from 31973 to 27548;
`write_pixels` disappeared from the top 15, inverse DCT fell from 1661 to
1072 self samples, and dequantization fell from 1359 to 861. Our entropy
reader and libjxl's remain similar-sized leading costs, so the remaining gap
is distributed across the decode pipeline rather than concentrated in one
arithmetic loop.

All 29 corpus files with `gray` in their names are byte-identical to a
pre-change executable. The target's SHA-256 is unchanged, the full libjxl
oracle remains `1245/1245 ok`, all 115 fuzz reproducers are clean, and the
amalgamation compiles without warnings under clang and MSVC.

### Tiled SSE2/AVX2 transpose for oriented RGBA8 output
A 100-run side-by-side winperf trace of `R2020-sRGB-blue.v_orient` measured
32.99ms against libjxl's 16.96ms. `write_pixels` alone took 4540 self samples,
**21.2%** of the combined trace: orientation 5 turns every output row into a
source column, so the four-lane output kernel gathered R, G, B and A down four
separate planar images with a full-row stride.

The RGBA8 orientation 5..8 path now works in 64x64 cache tiles. Its SSE2
kernel packs a 4x4 block from contiguous plane loads and transposes the packed
pixels into four contiguous output stores; AVX2 does the same with an 8x8
integer transpose. Qualifying dimensions use the wider runtime-selected
kernel, while the existing gather path remains the fallback for other formats
and dimensions.

Best of 50:

| file | before | tiled AVX2 |
|---|---:|---:|
| `R2020-sRGB-blue.v_orient`, ours | 31.86ms | **21.73ms** |
| libjxl | 16.30ms | 16.17ms |
| ratio | 1.95x | **1.34x** |

The final winperf trace measured 22.87ms against 16.91ms. Combined samples
fell from 21377 to 17159, while oriented output fell from 4540 self samples /
21.2% to 560 / 3.3%. Across all 73 orientation corpus files, a separate
best-of-ten sweep improved the aggregate ratio from about 1.50x to 1.41x.

All 73 orientation outputs are byte-identical to a pre-change executable.
The full libjxl oracle remains `1245/1245 ok`, all 115 fuzz reproducers are
clean, and the amalgamation compiles without warnings under clang and MSVC.

### Specializing a weighted-predictor tree after channel folding
The progressive Rec.2020 file's global MA tree has 121 nodes and reads the
weighted-predictor error, but specializing channel and stream-index properties
collapses the large LF-group channels to a single non-self-correcting leaf.
The fixed-leaf fast track was still guarded by the *global* tree's
`need_sc`: those channels needlessly calculated and recorded five weighted
errors per pixel even though their folded tree could no longer read one.

The decoder now resolves a folded root leaf before allocating predictor state.
If its predictor is not self-correcting, it uses the existing fixed-leaf loop
and does not allocate, zero, predict or record weighted-error rows for that
channel. A self-correcting leaf still takes the general path.

Best of five over the full corpus:

| measurement | before | after |
|---|---:|---:|
| `R2020-sRGB-blue.v_prog`, ours | 44.64ms | 24.82ms |
| same file, ratio to libjxl | 2.51x | 1.45x |
| all 1245 files, ours | 22714.87ms | 21876.16ms |
| all 1245 files, ratio to libjxl | 1.37x | **1.35x** |

A 100-run side-by-side winperf trace confirms that this is the intended work
disappearing rather than a layout accident. Combined samples fell from 27848
to 20552; `sc_predict` (5542 self samples) and `sc_record` (1310) disappeared
from the report, and `jxl_modular_decode` self samples fell from 1689 to 455.
The post-change trace measured 26.02ms against libjxl's 17.46ms.

Correctness was checked byte-for-byte against a pre-branch executable on all
1245 corpus files, then against libjxl (`1245/1245 ok`) and with all 115 fuzz
reproducers. The amalgamation compiles cleanly under both clang and MSVC.

### Worst-ratio audit that led to the folded-tree specialization
The first stable 1.37x corpus sweep ranks `R2020-sRGB-blue.v_prog` as the
slowest meaningful ratio (ignoring files where libjxl takes under 5ms):
44.64ms against 17.76ms, **2.51x**. `flower_alpha.m_resp` remains the largest
absolute gap (+142.80ms), but at a much lower 1.39x ratio.

A 100-run side-by-side winperf trace of the Rec.2020 file measured 45.04ms
against 16.32ms. Its dominant difference is not color conversion:

| function | self samples | combined share |
|---|---:|---:|
| our `sc_predict` | 5542 | 19.9% |
| our `sc_record` | 1310 | 4.7% |
| libjxl complete `DecodeModularChannelMAANS` | 477 | 1.7% |

The progressive LF frames use a Modular tree driven by the weighted-predictor
error. Several plausible local changes were measured and rejected:

- Switching to libjxl-style padded two-row error storage removed
  `sc_record` from the hot list, but raised `sc_predict` to 6186 samples and
  `jxl_modular_decode` to 2593; total time regressed to 45.75ms.
- Forcing predictor/update inlining lowered the caller's own samples, but
  enlarged the hot loop. In alternating standalone runs, the compiler's
  outlined version completed 100 decodes in 4.64--4.79s versus 4.84--5.01s
  forced inline.
- Keeping the maximum-error magnitude explicitly regressed 44.64ms to
  46.96ms. Combining the two default-parameter branches was neutral
  (45.23ms), meaning MSVC already folds that invariant effectively.
- Replacing the five 64-bit bit scans with 32-bit scans also lost in paired
  runs: the best-four mean for 50 decodes was 2.363s versus 2.317s for the
  original.

All experiments were reverted. The row-storage prototype produced output
byte-identical to the current decoder on the target before timing rejected
it. That audit led to the channel-folding specialization above; no arithmetic
inside the weighted predictor had to change.

### Keeping the AVX2 sRGB power-table lookup in registers
The post-EPF profile of `P3-sRGB-color-bars.v_d1` put `tf_srgb_x8` at 1350
self samples, **6.7%** of the combined trace, while libjxl's equivalent
`FromLinear` stage used 620 samples / 3.1%. The polynomial was already eight
lanes wide, but its exponent-dependent 16-entry lookup spilled all eight
indices to the stack, performed the lookups scalar, then rebuilt a vector.

AVX2 byte shuffles cannot cross their 128-bit lane boundary, but a 16-byte
table fits in either lane. Broadcasting each of the two byte tables and
shuffling with an index in the low byte of every 32-bit lane performs the
whole lookup in registers. The floating-point instructions and their order
are unchanged.

Best of 30:

| file | scalar table lookup | byte shuffle |
|---|---:|---:|
| `P3-sRGB-color-bars.v_d1` | 14.46ms | **13.40ms** |
| `flower.v_d1` | 79.33ms | **74.31ms** |
| `flower.v_e3` | 76.99ms | **71.78ms** |
| `flower.v_2020` | 86.45ms | **84.01ms** |
| `R2020-sRGB-blue.v_prog` | 46.28ms | **43.77ms** |
| total | 303.52ms | **287.27ms (-5.4%)** |

In the follow-up side-by-side profile our complete transfer stage fell to
675 self samples / **3.2%**, essentially level with libjxl's 658 / 3.1%.
The first stable whole-corpus sweep after this and the preceding EPF handoff
measured 22.715s against libjxl's 16.576s: **1.37x**, down from the last
stable 23.025s / 1.40x sweep. That aggregate includes both changes because
the EPF-only corpus sweeps were throttled; the focused table-lookup numbers
above isolate this change.

`-DJXL_COLOR_FORCE_SRGB_X4` restores the previous SSE2 lookup path while
leaving the rest of color SIMD enabled. It and the AVX2 path produced
byte-identical output on all 1245 corpus files. `bun cmd/tests.ts -all`:
1245/1245 ok. All 115 fuzz reproducers clean; the amalgamation compiles
cleanly with clang and MSVC.

### Handing the final EPF scratch plane over
A fresh profile of `P3-sRGB-color-bars.v_d1` was broad: the already-vectorized
DCT led at 8.4%, while no other decoder function exceeded 6.6%. The remaining
copy traffic was more tractable. Reconstructing callers from winperf's Firefox
profile showed that **417 of 762** `memcpy` samples came from `jxl_apply_epf`.

EPF ping-pongs between the coefficient plane and one scratch plane. With an
odd pass count, the scratch allocation contains the final image, but the old
code copied every real row back into the original allocation and then freed
the scratch. It now transfers the finished allocation to the frame and frees
the old coefficient plane instead. Even pass counts already finish in the
original plane and are unchanged.

Best of 20:

| file | copy back | handoff |
|---|---:|---:|
| `P3-sRGB-color-bars.v_d1` | 15.14ms | **14.68ms** |
| `flower.v_d1` | 82.90ms | **81.01ms** |
| `flower.v_e3` | 79.85ms | **78.38ms** |
| `flower.v_noise` | 116.31ms | **114.12ms** |
| `splines.v_e3` | 75.80ms | **74.95ms** |
| total | 370.00ms | **363.14ms (-1.9%)** |

The follow-up profile has no `jxl_apply_epf` copy samples, and its total fell
from 20854 to 20184 samples. Two full-corpus timing attempts were unusably
throttled: both decoders slowed sharply and inconsistently, so the stable
1.40x headline above is deliberately left unchanged rather than replaced by
a contaminated measurement.

`-DJXL_EPF_FORCE_COPY_BACK` restores the old ownership path. Copy-back and
handoff builds produced byte-identical output on all 1245 corpus files.
`bun cmd/tests.ts -all`: 1245/1245 ok; an ASan run over the three affected
VarDCT presets was 244/244 ok. All 115 fuzz reproducers clean, and the
amalgamation compiles cleanly with clang and MSVC.

### Oriented output without per-pixel coordinate mapping
The post-DCT corpus ranking put `flower.v_orient` at 112.27ms against
libjxl's 48.98ms: **2.29x**, with a 63.29ms absolute gap. A 50-run side-by-side
winperf trace made the cause unambiguous:

| function | self samples | self share |
|---|---:|---:|
| our `write_pixels` | 4899 | 15.0% |
| libjxl `WriteToOutputStage::OutputBuffers` | 611 | 1.9% |

The existing fast path applied only to orientation 1. Every other orientation
called `unapply_orientation` once and `plane_sample` three or four times per
pixel, even when every plane was full-resolution. That repeated coordinate
mapping, dimension checks and scaling divisions millions of times.

Full-resolution planes now handle all eight orientations directly.
Orientations 1..4 select one decoded row; horizontal flips load four
contiguous samples, quantize them with SSE2 and reverse the finished lanes.
Orientations 5..8 select a decoded column and advance by `+/-stride`; four
scalar loads feed the same SIMD quantizer. Subsampled planes retain the
general coordinate path.

Best of 20/30:

| orientation / file | before | after |
|---|---:|---:|
| 2, `flower.v_orient` | 102.96ms, 2.10x | **81.22ms, 1.67x** |
| 3, `hdr_room.v_orient` | 10.42ms, 2.13x | **8.93ms, 1.60x** |
| 5, `P3-sRGB-color-bars.v_orient` | 19.87ms, 2.41x | **14.98ms, 1.77x** |
| 7, `colorful_chessboards.v_orient` | 47.78ms, 1.59x | **35.74ms, 1.25x** |

Re-profiling orientation 2 dropped `write_pixels` from 4899 to **739** self
samples (-84.9%) and the full trace from 32642 to 28962 samples. The whole
corpus moved from 23235.74ms / 1.41x to **23025.25ms / 1.40x**.

`-DJXL_RENDER_FORCE_GENERAL_ORIENTATION` restores the old mapping path. Its
output and the fast path were byte-identical in 657 comparisons: every
orientation corpus image crossed with all nine public formats. `bun
cmd/tests.ts -all`: 1245/1245 ok. All 115 fuzz reproducers clean; the
amalgamation compiles cleanly with clang and MSVC.

### Eight-wide DCT rows and YCbCr conversion
A fresh side-by-side profile used the JPEG-transcoded
`flower.png.im_q85_gray.jpeg.jxl`, then at 2.29x. It was deliberately chosen
after the progressive Modular and resampling cases had already been worked
heavily. The profile was broad, but it exposed two independent SIMD gaps.

First, `memset_repstos` looked like the obvious 6.4% target. Reconstructing
its stacks from winperf's Firefox profile showed that 2105 of its 2235
samples came from `vardct_state_alloc`: the three full-size coefficient
planes. Those zeros are required. HF decoding scatters only non-zero
coefficients and accumulates progressive passes with `+=`, so this was left
alone.

The row half of the inverse DCT still processed four rows at once even on
AVX2. `dct_rows8` now transposes an 8x8 tile into eight SIMD lanes, runs the
existing expression-for-expression `dct_1d_v8`, and transposes it back. Widths
below eight use a lane gather, and the SSE2 four-row path remains the fallback.
The profile's DCT self samples fell from **3407 to 2502 (-26.6%)**.

The final BT.601 YCbCr conversion was scalar too. Its AVX2/SSE2 loops keep
each multiply and add separate and in the scalar order, with no FMA, so every
lane rounds identically to the old loop.

Best of 20 on the target:

| stage | ours | ratio |
|---|---:|---:|
| before | 53.46ms | 2.29x |
| vector YCbCr | 52.62ms | 2.24x |
| eight-wide DCT rows | **50.54ms** | **2.15x** |

That is **-5.5%** in our decoder. Across five JPEG-transcoded controls, the
DCT step alone moved 233.77ms to 224.46ms (-4.0%). The full-corpus ratio moved
from 1.42x to **1.41x**.

Forced-scalar and SIMD builds produced byte-identical output on all 1245
corpus files. `bun cmd/tests.ts -all`: 1245/1245 ok. All 115 fuzz reproducers
clean; the amalgamation compiles cleanly with clang and MSVC.

### EPF pass 1: share the symmetric SAD terms
A current `-vs` profile of the pure-VarDCT `flower.v_e3` put `epf_row8` back
at the top: 3484 self samples, **15.0%** of the combined profile, against
libjxl's EPF1 stage at 1045 samples / 4.5%. The generic loop computed four
five-point SADs independently, 20 absolute differences per channel.

Four of those terms are the same centre-edge difference viewed in opposite
directions. The AVX2 pass-1 kernel now loads the 13 unique pixel positions
once and computes 16 differences, sharing centre-top, centre-bottom,
centre-left and centre-right. Each of the four SADs still adds its five terms
in exactly the generic loop's top/centre/bottom/left/right order; only the
absolute differences are shared, so the floating-point result is
bit-identical rather than merely close.

Best of 9 before and after:

| file | generic pass 1 | shared SADs |
|---|---:|---:|
| `flower.v_e3` | 91.71ms, 2.12x | **81.65ms, 1.89x** |
| `splines.v_e3` | 90.08ms, 2.44x | **78.40ms, 2.10x** |
| `flower.v_d1` | 90.38ms, 1.99x | **84.20ms, 1.85x** |
| total | 272.16ms | **244.25ms (-10.3%)** |

Two later 15-run passes gave 244.25ms and 243.50ms. Re-profiling dropped EPF
from 3484 to **1964** self samples and the complete trace from 23182 to 21332
samples. The whole-corpus ratio moved from 1.43x to **1.42x**.

The scalar and AVX2 paths produce identical output on all 1245 corpus files.
`bun cmd/tests.ts -all`: 1245/1245 ok. All 115 fuzz reproducers clean, and the
amalgamation compiles cleanly with clang and MSVC.

### Constant-folding the default weighted predictor
The full-corpus benchmark put `R2020-sRGB-blue.v_prog` at the top of the
meaningful ratios: 49.73ms against libjxl's 17.01ms, **2.92x**. A side-by-side
winperf `-print-agent` profile, 120 interleaved runs at 4kHz, made the gap
specific:

| function | self samples | self share |
|---|---:|---:|
| our `sc_predict` | 7008 | 19.8% |
| libjxl `DecodeModularChannelMAANS<0>` (the whole corresponding decode) | 592 | 1.7% |

The progressive LF tree needs the general Modular path, so the existing WP
error lookup-table track cannot apply. But its weighted-predictor header uses
cjxl's default eleven parameters. They are constant for the whole channel;
the hot function nevertheless loaded them and performed their runtime
multiplications for every pixel.

`pred_state_reset` now recognizes the default set once. `sc_predict` then uses
literal coefficients: the two zero terms in predictor 3 disappear, and the
four weight scales become compile-time constants. Non-default headers keep
the original arithmetic unchanged. Splitting the two cases into separate
functions was also tried; the added dispatch cost lost the gain, so the
single-function form remains. Explicitly unrolling the max-error scan was a
wash and was reverted too.

The target moved from 49.73ms / 2.92x to **47.54ms / 2.78x** in the two
whole-corpus sweeps (-4.4% in our decoder). The same winperf profile dropped
`sc_predict` from 7008 to **6664** self samples and the complete trace from
35327 to 34455 samples. Corpus total moved from 24.341s / 1.45x to
**23.601s / 1.43x**; libjxl was 16.770s and 16.520s in the two sweeps.

`bun cmd/tests.ts -all`: 1245/1245 ok. All 115 fuzz reproducers clean, and the
amalgamation compiles cleanly with clang and MSVC.

### The EPF and spline rewrites
Three hot loops were doing the same work three or more times over.

- **`epf_pass`** was 78% of the decode of every VarDCT file with EPF on. Step
  0 visits 12 kernel taps x 3 channels x 5 SAD offsets per sample, and each of
  those 180 iterations called `jxl_mirror` **four** times (720 mirror loops
  per sample), recomputed the centre-pixel footprint 36 times instead of once,
  and divided by sigma once per tap. Now: the tap and footprint offsets are
  tabulated once per pass; samples whose whole footprint is inside the image
  take a mirror-free path using fixed offsets off the centre sample; the
  reciprocal of sigma is hoisted per sample; the SAD loop runs channel-outer
  like libjxl's, so a channel's footprint comes from one plane with its centre
  samples live in registers. The three closing divisions became one reciprocal
  and three multiplies, which is what libjxl does. Every reordering preserves
  the float operation order, so the output is bit-identical.
- **`jxl_render_splines`** was 93% of `splines.jxl`. The channel loop was
  *outermost*, so the `sqrt` and the two `spline_erf` calls ran three times per
  pixel. Moving it innermost, hoisting `0.25 * values[c] * sigma` out, and
  clamping each sample's bounding box once instead of bounds-checking every
  pixel cut that file from 2935ms to 1020ms.
- **`max_distance`** now uses libjxl's formula, `sqrt(-2*sigma^2*(log(0.1)*3 -
  log(max_color)))`. jxl-oxide uses `max_color` where libjxl takes its log,
  which inflates the draw radius (3.7 sigma vs 2.1 sigma at the 0.01 floor) and
  so the pixel count, for output that is identical after 8-bit quantization.
- **`write_pixels`**, the final float-to-integer pass for every format, called
  `unapply_orientation` and `plane_sample` per sample even though both are
  loop-invariant when there is no orientation fixup and no subsampled plane.
  That case now walks precomputed row pointers.
- `jxl_apply_epf`'s three scratch planes were `calloc`ed and immediately
  overwritten; they are `jxl_malloc`ed now and copied back row by row so the
  row padding never travels.

Measured effect, best of 3, ours vs libjxl:

| file | before | after |
|---|---|---|
| `splines.jxl` | 2935ms, 9.5x | 1020ms, 3.4x |
| `splines.v_e3.jxl` | 663ms, 17.3x | 256ms, 6.9x |
| `colorful_chessboards.v_e3.jxl` | 166ms, 15.9x | 66ms, 5.9x |
| `P3-sRGB-color-bars.v_e3.jxl` | 124ms, 16.0x | 50ms, 6.4x |
| `flower.v_e3.jxl` | 572ms, 13.2x | 229ms, 5.4x |
| corpus total | 47.6s, 3.22x | 38.6s, 2.64x |

All 821 files decode to the same bytes as before: the same 63 files differ
from `djxl`, with the same max and mean deviation on each.

### What is left
The profile on `P3-sRGB-color-bars.v_d1` is flat -- `dct_1d` alone used to be
27%, and nothing is above ~14% now. Everything with a straightforward,
provably-bit-identical vector form has been done.

What is left is qualitatively different from the rounds above:

- **AVX2 beyond `epf_pass`.** The dispatch machinery exists now, but widening
  a kernel only paid for the one that is genuinely compute-bound; see the log
  for the measurements that killed the others.
- **Further `epf_pass` SAD symmetry.** Pass 1 now shares the four repeated
  centre-edge terms within a sample. Sharing whole SADs between neighbouring
  samples (`dist(x, y, k) == dist(x+kx, y+ky, -k)`) would need a rolling
  three-row cache. The `sigma < 0.3` early-out complicates it: a skipped
  sample's neighbours still want its cached values.
- **Multithreading**, which is not implemented at all and would dwarf both.

### Unrolling the predictor's four-lane steps
`sc_predict` is the biggest single item at 25% self, so the line-level
profile is worth reading rather than guessing at: summing four `uint32`s
(`for (i = 0; i < 4; i++) sum_weights += weight[i];`) was **6.7% of the whole
decode** on its own. Three adds cannot cost that unless each one is a reload,
so `err_sum[]`, `weight[]` and `wn[]` became named locals and every
constant-trip loop over them was unrolled.

It is worth about 1% (`m_e3` 1.63x -> 1.61x), not the 6.7% the line suggested
-- so that line was mostly where the latency chain surfaces, not a memory
stall. Kept anyway: it is no less readable, and the profile no longer points
at a phantom.

The vector approaches were considered and rejected on inspection rather than
tried. The weight lane needs a per-lane variable shift and a 65-entry table
lookup: SSE2 has neither, and while AVX2 has `_mm_srlv_epi32` and
`_mm_i32gather_epi32`, a four-element gather costs more than four pipelined
scalar loads on every microarchitecture this would run on. The horizontal
sums are four elements -- an SSE2 reduction is more instructions and more
latency than three adds.

Corpus **2.02x -> 1.99x**, the first time under 2x.

## Log

### Default Y-to-B correlation for non-XYB VarDCT (issue #2)

A file exported by Affinity Photo 2.6.0 decoded with blue near black. It is a
lossy VarDCT frame in plain RGB (`uses_original_profile`, no YCbCr), which
`cjxl` never writes, and it signals the channel correlation as "all
default". We defaulted `base_correlation_b` to 0 for non-XYB frames, citing
libjxl's `ColorCorrelationMap::Create(..., XYB=false)` -- but only libjxl's
*encoder* passes `false` (and then writes the 0 explicitly). The decoder
(`passes_state.cc`) takes the default `XYB = true`, so B gets 1.0 x Y for
every frame; jxl-oxide and the spec agree. The file was stored as B - Y.
Now 1.0 always; JPEG transcodes are unaffected because their encoder signals
the 0. The file is `test/data/affinity_rgb_vardct.jxl`: peak 1, rms 0.43
against `djxl` (was rms 48).

### Fuzzing: component targets, a TOC-aware mutator, libjxl as a live oracle
One whole-file target ran a few inputs a second and spent most mutations
on the truncation check. Now (AGENTS.md has the commands):

- **Component targets** -- `headers`, `icc`, `entropy`, `modular` -- each
  drive one part of the decoder on its own. Their inputs start mid-byte, so
  seeds cannot be cut out of files with a chunk extractor; instead
  `-DJXL_FUZZ_SEEDS` compiles in hooks at each component's entry and
  `test/fuzz_seeds.c` writes out, while decoding the corpus, the bit it
  starts at, its parameters and the bytes that follow (6082 entropy, 512
  Modular, 76 ICC seeds).
- **Whole files** get a custom mutator that mutates one TOC section and
  re-encodes the TOC (a permuted one comes back unpermuted), a container
  dictionary, a 2 Mpx render cap, at most two renders per input and a
  256 KB input cap. The mutator round-trips byte-exactly: 2095 of 2232
  identity "mutations" on 186 files came back identical, the other 137
  (permuted TOCs) decode to the same pixels.
- **`diff`** decodes each input with libjxl too and, when both succeed,
  requires the same geometry, channels and frame count, the same samples on
  integer-path frames, and no gross error elsewhere.
- **Sanitizers**: UBSan on every Linux run, MemorySanitizer (`-msan`).
- **AFL++** gets a CmpLog binary and the dictionary (not yet run: AFL++ is
  not installed on the WSL machine).

Throughput on Linux, inputs a second summed over jobs, second 10-minute
session: entropy 8088, headers 3022, icc 2214, modular 969, diff 310, whole
files 64 (29 before the two-render cap).

What it found, in the first 10 minutes and the reproducer replay:

| finding | found by | fix |
|---|---|---|
| HLG OOTF forced zero/negative luminance to black; libjxl's FastPowf saturates it | `diff` on libjxl's OSS-Fuzz testcase 5582808628723712 | follow libjxl (no corpus file changes) |
| A one-channel palette sent out-of-range indices to the implicit colours; libjxl's fast path clamps them | `diff` | clamp under libjxl's exact conditions |
| The default squeeze parameters leaked when a channel needed no squeeze steps -- in real decodes too | `modular`, LeakSanitizer | free the empty array |
| `(int64_t)v << 3` on negative values (weighted predictor), undefined behaviour | UBSan on 11 external reproducers | `* 8` |
| Three whole-file timeouts | `doc` | not decoder bugs: libjxl takes as long; the harness decoded each input ten times |

Also, while chasing the palette difference: a TOC section's reader ran on
into the next section's bytes; it now ends with the section, as libjxl's
does. Every corpus file still renders identically; the second session found
nothing.

### Resampled frames: upsample and colour-convert a band of rows at a time
An upsampled frame used to be materialised in full: every plane upsampled
into a new full-resolution float buffer (41 MB for three channels at
2268x1512), then a colour-transform pass over all of it, then the output
writer reading it all again. First-touch page faults on the new buffers
alone cost about as much as the filter.

Now, for the displayed frame when nothing else reads the upsampled planes
(no blending, reference save, noise, spot colour or gray plane-dropping),
`jxl_frame_decode` leaves the planes at coded resolution and records the
work (`jxl_fimage.up_shift`, `ct_pending`). `write_pixels` produces each
input row's N output rows into a small band buffer -- R, G, B and, when it
was deferred too, alpha -- runs the colour transform on the band while it
is in cache, and writes it out. Orientations 1..4 stream; 5..8, a frame
smaller than the canvas, and anything that calls `jxl_fimage_materialize`
get `jxl_fimage_finish`, which does the deferred work whole, exactly as
before. Extra channels the writer never reads are no longer upsampled at
all on the streaming path.

`jxl_upsample_plane` is now a loop over `jxl_upsample_rows`, which the band
path calls directly, and the colour transform is `jxl_ct_row_linear` /
`jxl_ct_row_finish` in both places: the same calls on the same rows, so
every corpus file renders bit-identically to before.

| preset | before | after |
|---|---|---|
| `v_rs2` | 1.220x | 1.013x |
| `v_rs4` | 1.155x | 0.937x |
| `v_ec8` (colour 2x, alpha 8x) | 1.248x | 1.018x |
| whole corpus | 0.9753x | **0.9647x** |

Single files: `flower.v_rs4` 28.9 -> 17.9 ms, `flower.v_rs2` 40.0 -> 29.6,
`flower_alpha.v_rs2` 95.1 -> 80.5. Nothing else moved outside the noise.

Coverage: no file had both resampling and an orientation, so neither the
streaming path under orientations 2..4 nor the fallback under 5..8 ran.
`v_rs4` now carries `v_orient`'s spread of EXIF orientations (decoding is
unchanged by it; all eight values occur across its 73 files), and matches
the previous build's output on every one.

### Lossless alpha: the effort-1 loop, and a store-forwarding stall
Subtracting each decoder's time on `flower.<preset>` from its time on
`flower_alpha.<preset>` gives the alpha channel's own cost. For most presets
that is within 0.94-1.09x of libjxl's. The VarDCT presets' remaining gap is
colour, not alpha. Their alpha goes through the generic WP tree path, whose
hottest instructions are the MA tree walk (dependent loads, one per level)
and the ANS table lookup -- libjxl's `PredictTreeWPNEC` design, left alone.
The outlier was effort 1 (`m_e1`, alpha 1.36x), and it was the effort-1
loop as a whole, colour included.

That loop called `pfx_read` and `jxl_br_refill` out of line and checked the
bit reader three times per symbol. It now refills inline once whenever
fewer than 46 bits are buffered (the most one symbol can take) and decodes
with no further checks, as libjxl's `ReadHybridUintClusteredHuffRleOnly`
does; a stream's last 8 bytes fall back to the checked reader. **-23%** on
every effort-1 file (`flower.m_e1` 86 -> 67 ms, `flower_alpha.m_e1` 117 ->
90, `hdr_room.m_e1` 5.6 -> 4.3). Pixels identical on all 1580 files, and
identical results to the old build on 631 truncations of 8 `m_e1` files.

The first version held the bit reader in a local `jxl_br` and made
`hdr_room.m_e1` **60% slower** while `flower` got faster. Sampling by
instruction address put two-thirds of the time on two instructions: MSVC
split the struct only partly, storing `buf` (8 bytes) and `nbits` (4)
separately each symbol and then reloading them as one 16-byte `movups`,
which store forwarding cannot serve. A loop that keeps a bit reader in
registers must use three scalar locals (`jxl_rbr_refill`), never a struct.

Applying the same scalar reader to the VarDCT HF-coefficient loop was 1-2%
*slower*: ANS consumes bits only on renormalisation, so the reader is not
on that loop's critical path. Not kept.

### The four slowest file kinds: PQ, JPEG transcodes, resampled, 1/8 alpha
Profiled first, two ways that need no Administrator prompt: stage timers in
a scratch copy of the sources, and a 50 us sampler (a second thread suspends
the decoder, reads RIP, resumes; DbgHelp symbolises from the PDB) against the
amalgamation, so inlining is what ships. Then, per change, an A/B that
differs only in that change, pinned, interleaved, best of five.

| change | effect | output |
|---|---|---|
| PQ curve on SSE2/AVX2 (`tf_pq_x4` / `_x8`) | `v_pq` 1.35x -> 1.03x libjxl; `flower.v_pq` colour transform 36 -> 9 ms | bit-identical to scalar, all 67 PQ files |
| HF coefficients: ANS state and bit reader in locals for the DCT8 loop | 3-4.5% on every sizeable VarDCT and JPEG file | same symbols, same pixels |
| 8x upsampling: one walk of the 25 inputs per output row, 8x8 transpose store | `v_ec8` 4-7% | bit-identical to scalar |

Every corpus file renders bit-identically to before.

Whole corpus afterwards (`31010b4` against `11d7830`, same method as before,
all 1580 files): **0.9805x -> 0.9731x libjxl** -- lossless Modular 0.94x,
lossy VarDCT 1.06x. PQ went 1.35x -> 1.06x; nothing else moved outside the
+-2% noise band in a run where libjxl's own total moved 8% between rounds.
The slowest presets are now `v_ec8` (1.24x), `jpeg` (1.22x), `v_rs4` and
`v_rs2` (1.22x, 1.21x).

What did not work, and why the rest is where it is:
- **JPEG transcodes** are half ANS symbol decoding -- the alias-table lookup
  itself, which libjxl pays too -- then coefficient placement, then zeroing
  three full-size coefficient planes. Only the call overhead around the
  lookup was ours to remove (the change above).
- **Resampled frames**: the 2x filter is not arithmetic-bound. FMA made it
  5% *slower*; FMA with split accumulators, 9% slower. What it is bound by
  is memory: each upsampled plane is a new full-resolution float buffer
  (41 MB for three channels at 2268x1512), and first-touch page faults on it
  cost about as much as the filter (6.4 ms against 8.8 on `flower.v_rs2`),
  before the colour transform and the output writer each stream all of it
  again. libjxl upsamples into small row buffers and goes straight to the
  output. Matching it means streaming upsampling -> colour transform ->
  output a band of rows at a time for a frame that needs nothing else at
  full resolution -- a structural change, not a kernel one.
- **`flower_alpha.v_pq`** stays slow for an unrelated reason: half of it is
  the lossless Modular alpha channel (weighted predictor), the same cost
  every `flower_alpha` file pays.

### HLG and gray Modular EPF, the two costs the re-measure found
**HLG** (66 `v_hlg` files: 880 -> 627 ms, 1.47x -> 1.05x libjxl). The
inverse OOTF did a `powf` per pixel and the HLG curve a `logf` per sample.
libjxl evaluates both with FastLog2f / FastPow2f, which `color.c` already had
for the 709 curve (scalar, SSE2, AVX2), so the OOTF ratio is now
pow2(log2(y) * e) and the curve's log is ln 2 * fast_log2f, each with SSE2
and AVX2 forms checked bit-identical to the scalar one (`-DJXL_COLOR_FORCE_SCALAR`
against both, all 66 files). Against libjxl nothing moved: every HLG file
has the same peak and RMS as before.

**Gray Modular with Gaborish/EPF** (`grayscale_public_university`, 2880x1620:
115 -> ~87 ms, already ahead of libjxl's ~135). Gray goes through the loop
filters as three identical channels, as in libjxl, and they stay identical:
Gaborish is per channel with (by default) the same weights, and EPF applies
one set of weights per sample, computed from the distance summed over the
channels, to each. So:
- one buffer instead of three copies, and Gaborish once (custom weights that
  differ by channel keep the old three-buffer path);
- EPF has a `gray` form that reads and writes channel 0 and folds its
  distance in as cs0 * a + cs1 * a + cs2 * a -- the operations the
  three-channel code performs on equal channels, in the same order -- so
  the output is bit-identical to filtering three copies. EPF went from ~47
  to ~27 ms on this file.

Each AVX2 EPF kernel body is written once with `gray` as a compile-time
constant and instantiated twice through a force-inlined wrapper, so the
three-channel path compiles to what it was. Checked: every non-HLG corpus
file renders bit-identically to before in the default, `-DJXL_NO_AVX2` and
`-DJXL_EPF_FORCE_SCALAR` builds.

Whole corpus afterwards, measured the same way as the entry below
(`bb1769f` against `31010b4`, pinned to CPU 4, two alternating rounds of
best-of-three, all 1580 files): **0.9966x -> 0.9875x libjxl**. HLG went
1.50x -> 1.05x; every other preset stayed within the +-2% noise band
(libjxl's own total swung 22% between rounds -- other agents were busy --
which the interleaved ratio absorbs). By family: lossless Modular 0.94x,
lossy VarDCT 1.08x. Still the slowest relative to libjxl, and so the place
to look next:

| preset | jxldec / libjxl |
|---|---|
| `v_pq` (PQ) | 1.34x |
| `jpeg` (JPEG transcodes) | 1.28x |
| `v_rs2`, `v_rs4` (resampled frames) | 1.25x, 1.21x |
| `v_ec8` (alpha at 1/8 resolution) | 1.25x |

### Re-measured after the conformance work
The last numbers (1.10x) were from before the audit and the conformance
fixes, on the 1245-file corpus. Measured again: `5fe3b66` (the last commit
before that work) against `bb1769f`, both from the amalgamation, MSVC,
single-threaded, pinned to CPU 4 (a P-core), two alternating rounds of
best-of-three, native output format. libjxl runs interleaved with ours on
every file, so the ratio against it cancels most background noise -- there
was a lot (other agents running; libjxl's own total drifted ~8% between
rounds), so changes under ~2% per preset are noise.

| | files | jxldec / libjxl |
|---|---|---|
| old decoder, files it decodes | 1515 | 1.056x |
| new decoder, the same files | 1515 | 0.997x |
| new decoder, whole corpus | 1580 | 0.993x |
| new decoder, files of the old 1245-file corpus | 1248 | 0.981x |

(The old decoder refuses or fails 65 of today's files: mixed-resolution
extra channels, `-P 13`, spot colour.) The old one measures 1.056x here
rather than 1.10x because the comparison differs: the native format, and
the larger corpus.

What moved, new against old, libjxl-normalised:
- **PQ 57% faster**: libjxl's rational polynomial instead of two `powf`
  per sample, which was also the accuracy fix.
- **HLG 27% slower**: the inverse OOTF added one `powf` per pixel.
- **`grayscale_public_university` 2.5x slower** (54 -> 121 ms): the
  Modular frame that now gets Gaborish and 3-pass EPF. The old decoder
  skipped them, and was wrong.
- **`-P 13` 4% slower**: AvgAll leaves are off the flat-run fast path.
- **Lossless Modular 2-5% faster** (`m_e9`, `m_rct7`, `m_e7`): the
  allocation cleanups -- fewer scratch rows, `ans_parse` on the stack.
- Everything else within +-2%.

### A real file with custom dequant tables
The x64 scale on custom IDENTITY (Hornuss) and DCT2 dequant weights went in
with the audit, from reading libjxl's `quant_weights.cc`; nothing could check
it, because `cjxl` always writes default tables. PR #1 (MadameMinty) reported
the same bug from the other end -- saturated 8x8 specks on every IDENTITY
block of files written by the `jixel` Rust encoder, seen in SumatraPDF -- and
came with a reproducer. It is now `test/data/custom_dequant_identity.jxl`
(attribution in `test/data/README.md`) and decodes within one step of libjxl.
That verifies encoding mode 1. Mode 2 (DCT2) is the same omission and the
same fix, and still has no file behind it.

### The last two rejections: mixed extra-channel resolution, gray spot colour
Both used to be refused with an error on the grounds that nothing could
produce a file to check them against. Both grounds were wrong.

**Extra channels at their own resolution.** `cjxl --ec_resampling` produces
them. The frame header's `ec_upsampling` is on top of the channel's
`dim_shift`, so the two are folded at read time (and, as in libjxl, the
product may not be below the colour factor). Decoding then follows libjxl's
`late_ec_upsample` rule: if the colour channels are upsampled and every
extra channel shares their factor, everything is upsampled together after
patches and splines; otherwise each extra channel goes to full size by its
own factor *before* patches and only the colour planes are upsampled later.
Checked on sixteen combinations of `--resampling` 1/2/4 with
`--ec_resampling` 2/4/8, lossless and lossy: all within one step of libjxl.
Two alpha-only presets, `m_ec2` and `v_ec8`, keep it covered. A factor
above 8 is still rejected; libjxl has no kernel for it either.

This also retires a quiet inaccuracy: a channel with `dim_shift > 0` used to
be accepted and nearest-neighbour scaled at output. It is upsampled properly
now.

**Spot colour on a grayscale image.** No tool emits one, so
`test/gen_gray_spot.c` makes two with libjxl's encoder API (lossless Modular
and lossy XYB) and they are checked in under `test/data/`. What libjxl does:
its pipeline carries three identical channels for gray and outputs the
first, so the gray is mixed with the ink's *red* component.

Making the lossy fixture turned up something the RGB conformance file could
not: where the mix happens depends on the frame. libjxl applies the transfer
curve early only when blending or a saved reference needs encoded samples,
and the spot stage sits after that point -- so for a plain XYB frame the ink
is mixed in **linear light**, before the curve (peak 35 if done after). The
conformance `spot` file is two blended layers, which is why mixing into
encoded samples matched there.

### Conformance files, an all-frames oracle, and everything they exposed
The previous entry ended with a list of suspected bugs that had no test file.
Two things changed that. The JPEG XL conformance testcases
(`deps/conformance`, now cloned by `get-deps` and part of the corpus) are
hand-made files for what `cjxl` will not emit. And `test/jxl_ref.c` links
libjxl and dumps every *coalesced* frame, so `tests.ts -all-frames` can check
frames after the first -- `djxl` only ever wrote frame 0 to PAM, which is why
nothing had noticed that animation was wrong.

What was wrong, each now matching libjxl:
- **Animation frames after the first** (`animation_icos4d`, peak 255). A
  cropped frame whose blend source slot was never written must blend onto
  transparent black; we fell back to the previous canvas. And a displayed
  frame with `save_as_reference == 0` must not be saved at all.
- **Layers** (`blendmodes`, `sunset_logo`, `cmyk_layers`). Zero-duration
  frames were stored raw instead of blended. `walk_frames` now follows
  libjxl's pipeline order; the rules are in AGENTS.md under "Frames".
- **Gaborish/EPF on a Modular frame** (`grayscale_public_university`, peak
  68): the filters only ran for VarDCT.
- **16-bit alpha over 12-bit colour** (`alpha_premultiplied`): extra channels
  were scaled with the colour bit depth.
- **Float samples** (`lossless_pfm`) were read as integers.
- **Spot colour** (`spot`) was refused; it is ten lines, placed after
  blending.
- **HLG** had no inverse OOTF, and **PQ** ignored `intensity_target`. It
  turned out `cjxl -x color_space=RGB_D65_202_Rel_PeQ` (or `..._HLG`) does
  emit them on a lossy frame, so both are corpus presets now.

Fixed from reading alone, no file available: palette channel width with
`nb_deltas > 0`, the preview frame (stepped over at open), three varblock
checks (quant field clamp, sharpness range, multi-block transform with
chroma subsampling), leftover non-zeros at the end of a block.

Denial of service: `jxl_read_permutation` was quadratic (a memmove per
Lehmer entry, with the entry count straight from the file); it is libjxl's
Fenwick-tree decode now. Splines get libjxl's estimated-draw-area bound.

Housekeeping that changes behaviour:
- A still image reports one frame without walking the file, so
  `jxl_doc_info` / `jxl_decode_size` are header-only as documented.
  `jxl_doc_frame_info` no longer decodes pixels.
- `-DJXL_DCT_FORCE_SCALAR` / `-DJXL_VARDCT_FORCE_SCALAR` on an AVX2+FMA
  machine used to run empty stubs for the batched DCT8 path. The
  "bit-identical to scalar" comments were wrong for the AVX2+FMA kernels and
  now say so.
- The `JXL_DEBUG_TREE` / `JXL_DEBUG_TRACK` dumps need `-DJXL_DEBUG_MODULAR`;
  a normal build no longer calls `getenv`.
- The `sec_half` table for DCT64..256 is a constant, not filled on first use
  (a data race across contexts).
- Write-only struct fields and the header values nothing reads are gone; the
  bits are still consumed.

Test side: presets `m_rct7`, `m_p13`, `v_pq`, `v_hlg`; `tests.ts` compares
files whose `djxl` output has a different MAXVAL (12-bit files) and prints
how many files were byte-exact; the fuzz target derives its flags from the
last byte and the length (the first byte is always 0xFF or 0x00, so only two
combinations ever ran), turns on `srgb_output`, and exercises
`jxl_frame_render_into` and `jxl_decode_size`.

The 1245 files of the old corpus decode to exactly the same per-file numbers
as before all of this. Performance was not re-measured.

### Whole-project audit: two decode bugs, parser hardening, libjxl divergences
A read of every source file against libjxl and jxl-oxide. None of what follows
was visible to `cmd/tests.ts`: the corpus still decodes 1245/1245 with the
same per-file numbers before and after, which is the point -- each item lives
in a path no corpus file takes.

Wrong pixels on valid files (both reproduced against `djxl`, then fixed):
- **Permutation-only RCT** (`cjxl -d 0 -C 7`, also 14/21/28/35). `rct_inverse`
  "applied" a type-0 RCT by swapping `jxl_mchan` views in the chanlist, but
  every consumer reads `jxl_modular.base[]`, so the permutation was dropped
  (max diff 120 on a 64px test image). It also broke `squeeze_inverse`'s
  assumption that a residual sits right behind its channel in one buffer. The
  shortcut is gone; the kernels move the samples.
- **`JXL_PRED_AVG_ALL` in the flat-run fast path** (`cjxl -d 0 -e 5 -P 13`):
  "bad ANS final state". The flat test pins W, N, NW, NE but AVG_ALL also
  reads NN and NEE; such leaves now take the general path.

Memory safety / undefined behaviour reachable from a crafted file:
- ICC predictor `stride * 4 >= out.len` wrapped for a huge stride, giving a
  wild `memcpy` source. Now libjxl's overflow-safe form.
- A VarDCT frame with `USE_LF_FRAME` after a one-colour-plane (gray, Modular)
  LF frame read `lf_image.plane[1..2]` past the plane array.
- Patch count `total += count` wrapped past `max_patches`.
- `bits_per_sample` was never range-checked (1..64, then `1u << bits`); now
  libjxl's limits. Palette implicit colours clamp the bit depth to 24 and
  write 0 for channels past RGB, as libjxl does.
- `495 * presets * clusters` could wrap in 32 bits; block-context clusters
  are capped at 16 (libjxl's limit) and the product is checked.
- Splines: libjxl's +-2^23 position limit, a zero-arc-length spline is
  skipped instead of adding NaN, and the splat box is clamped as floats.
- `squeeze_tendency` in int64; noise LUT index clamped before conversion.
- The frame walk computed a frame's end in `size_t`; on 32-bit a wrapped
  value could re-parse the same frame forever. Now 64-bit.
- `jxl_dec_init` leaked its partial allocations on a bad histogram (most
  callers just return); it frees them itself now.

Header parsing brought in line with libjxl where jxl-oxide differs:
- extra-channel `BlendingInfo.source` is conditional on that channel's own
  mode, not the colour channels';
- the patch alpha-channel symbol is read when `num_extra_channels > 1`, not
  when there are two alpha channels;
- custom Hornuss / DCT2 dequant weights are scaled by 64;
- an ICC command stream that ends inside the tag table still has to produce
  `output_size` bytes.

Still open (found, not fixed -- each needs a test file or a design decision):
frame compositing for zero-duration layers and the reference-slot rule
(`walk_frames`), the preview frame is not skipped, extra channels are scaled
with the colour bit depth, float samples are read as integers, Modular frames
never get Gaborish/EPF, palette `nb_deltas` channel width, and the quadratic
Lehmer decode in `jxl_read_permutation`. (All closed by the next entry up.)

### Optional sRGB output for linear-light images
SumatraPDF issue #5919: a 6000x4000 photo came out dark and over-contrasty
next to the Windows Photos app. The file is xyb-encoded, 16-bit, no ICC, sRGB
primaries — and declares a **linear** transfer function. We decode to the
image's own colour encoding, so `jxl_linear_to_tf` was a no-op and the caller
blitted linear light to an sRGB display. Every viewer that colour-manages
(Photos, anything on libjxl + a CMS) applies the sRGB curve; a caller that
hands our output straight to a display cannot, because by then it is 8-bit.

`jxl_ctx_set_srgb_output(ctx, 1)` rewrites the output encoding's transfer
function to sRGB when the image declares linear, so the curve runs inside the
existing per-row float stage — before the 8/16-bit quantiser, so the darks do
not band. Off by default: the default output stays what `djxl` writes, which
is what `cmd/tests.ts` compares against.

Verified on pairs of the same photo encoded twice, once linear (`_709_g1`) and
once sRGB (`_srgb8`), decoded to PAM and differenced. Seven pairs, mean abs
difference in 8-bit levels:

| pair | flag off | flag on |
|---|---|---|
| HUAWEI-EVA-L09-16bit | 64.82 | 1.22 |
| ra0ed45_alfann24 | 70.63 | 0.47 |
| tmshre_riaphotographs | 69.55 | 0.27 |
| u76c0g_bliznaca | 31.55 | 0.47 |
| vgqcws_vin | 13.10 | 2.79 |
| q3a0b3_d17ws | 5.28 | 0.16 |
| t0gho7_orlaustral | 1.95 | 0.45 |

Files that declare any other transfer function decode bit-identically with the
flag on or off, and `-rand 120` against `djxl` stays 120/120.

Two deliberate limits. Only **xyb-encoded** images are touched: an image
stored in its original colour space keeps samples that are not ours to
reinterpret — `cafe.jxl` declares linear, is not xyb, and applying the curve
to it blows the image out. And only the transfer function: primaries are left
alone, so a linear BT.2020 file still lands a few levels off its sRGB twin.
Note the corpus under `deps/corpus/gen` cannot exercise this — `cjxl` converts
the `_g1` sources to sRGB while encoding, so every generated file declares
sRGB. The files used above came from SumatraPDF's own jxl test set.

### The sRGB transfer function eight wide, after getting it wrong once
With `flower.v_e3` (pure VarDCT, 2.13x) profiled properly, the stage-by-stage
comparison against libjxl is:

| stage | ours | libjxl |
|---|---|---|
| EPF | `epf_row8` **14.8%** | `EPF1Stage::ProcessRow` 4.5% |
| sRGB transfer | `tf_srgb_x4` **6.4%** | `FromLinearStage` 2.2% |
| entropy | `dec_read_symbol` 5.4% | `ReadHybridUintClustered` 6.2% |
| HF coefficients | 11.0% incl | `DecodeACVarBlock` 8.7% incl |

Entropy decoding is at parity, which is worth knowing. The transfer function
is the one with an obvious cause -- libjxl runs its render pipeline eight wide
and we were four -- so that is the one taken here.

The first attempt was **2% slower**. Everything either side of the table
lookup widened cleanly, but the sixteen-entry power table cannot be indexed
from a vector, so eight indices are spilled to memory, looked up as scalars,
and reassembled. Writing them back and reloading the buffer with a 32-byte
load is eight narrow stores followed by a wide load of the same address, which
cannot store-forward; that stall cost more than the extra width won. The
four-lane version had never had the problem because it reassembles with
`_mm_setr_epi32`, in registers. Doing the same with `_mm256_setr_epi32` turned
a 2% loss into a win.

Modest but real -- five VarDCT presets aggregated, five runs, three passes:

| | 4-lane | 8-lane |
|---|---|---|
| pass 3 | 1.7365x (4566ms) | **1.7143x (4472ms)** |
| pass 4 | 1.7397x (4560ms) | **1.7125x (4496ms)** |
| pass 5 | 1.7400x (4555ms) | **1.7208x (4500ms)** |

About 1.3%, no overlap. Scalar, SSE2-only and AVX2 all diffed byte-identical
over the 1242 corpus files. Corpus **1.45x -> 1.44x**. ASan clean, 115
reproducers clean, amalgamation compiles.

EPF is left alone deliberately. It is the bigger gap at 3.3x, but counting the
work does not explain it: the four 5-point SAD windows share only 4 of their
20 absolute differences, and libjxl's own kernel comes out only ~25% cheaper
on an operation count. Something else accounts for the rest, and guessing at
it would be the third speculative EPF change in a row. It wants a proper
investigation, not a patch.

### Profiling the right file: noise synthesis, and a measurement mistake
Re-profiling turned up something that had been hidden for several rounds. The
VarDCT presets were being profiled on `flower_alpha`, and those files carry an
alpha channel decoded through Modular -- where we are only 1.2-1.3x -- which
*dilutes* the ratio. Comparing the same source and preset with and without
alpha:

| preset | `flower` (no alpha) | `flower_alpha` |
|---|---|---|
| `v_noise` | **2.32x** | 1.55x |
| `v_e3` | **2.13x** | 1.49x |
| `v_d1` | **2.04x** | 1.45x |

The pure VarDCT path is the weak one, and every profile taken of it so far had
been of a file where Modular masked it. Worth remembering when picking a file
to profile: the biggest file for a preset is not necessarily the most
representative one.

Profiling `flower.v_noise` instead put the answer immediately:

| | |
|---|---|
| ours `jxl_render_noise` | **21.4% inclusive** |
| libjxl `ConvolveNoiseStage::ProcessRow` | **2.6%** |

with `KiPageFault` at another 9% inclusive. The reason for both is that the
stage allocated **seven full-image float planes** -- three raw, three
convolved, one row-sum scratch -- which is 96MB on a 2268x1512 frame, freshly
faulted in every frame.

Two of those groups were unnecessary. The vertical pass reads `centre[x]` and
writes `dst[x]` at the same index, so it can run in place and the three
`conv` planes disappear. And it never looks further than two rows either side,
so the row sums do not need a plane at all: five rows in a ring, filled just
before first use, is the same arithmetic with the scratch staying in cache
instead of a full plane written once and streamed back five times. A slot is
only recycled for row y+5, which is first needed at output row y+3, by which
point row y has left the window.

Seven planes to three plus five rows: **96MB -> 41MB**.

| preset | 7 planes p1 / p2 | ring p1 / p2 |
|---|---|---|
| `v_noise` | 1.858x / 1.889x (1186/1191ms) | **1.774x / 1.772x (1124/1129ms)** |
| `v_d1` | 1.677x / 1.681x | 1.683x / 1.688x (no noise) |
| `v_e3` | 1.886x / 1.888x | 1.882x / 1.880x (no noise) |

The two controls not moving is the check that the gain is where it claims.
Output byte-identical to the previous commit across all 1242 corpus files.
Corpus **1.45x**. ASan clean, 115 reproducers clean, amalgamation compiles.

### FMA: costs reproducibility, buys nothing
The one lever left after the fused-loop rewrite failed. libjxl uses FMA in
its upsampling stage, so the obvious place to try it is `up_block8`, which
does 25 multiply-adds per output.

Two things had to be got right before measuring. FMA3 needs its own CPUID
bit alongside AVX2 (every AVX2 part has it, so requiring both costs nothing),
and -- the part that would have been a silent bug -- the `fma` target feature
must **not** be added to the shared `JXL_TARGET_AVX2` macro. clang defaults
to `-ffp-contract=on`, so enabling fma for a translation unit lets it fuse
written-out multiply-then-add pairs as well, and the spline, DCT and EPF
kernels are spelled that way precisely so they round like their scalar twins.
A separate `JXL_TARGET_AVX2_FMA` on the one kernel keeps it contained, and
the corpus diff confirmed it: 80 resampled files changed, **0 others**.

What it costs: output stops being reproducible across machines. The same file
decodes differently on an AVX2 host than on one without. The difference is
small -- max **1** in the last bit of an 8-bit sample, on 5-14 bytes out of
750,063 -- but it is a property this decoder otherwise has and libjxl does
not.

What it buys, interleaved, five runs, two passes:

| preset | mul+add p1 / p2 | FMA p1 / p2 |
|---|---|---|
| `v_rs2` | 1.997x / 2.062x (563/581ms) | 2.046x / 2.045x (577/577ms) |
| `v_rs4` | 1.880x / 1.859x (352/351ms) | 1.848x / 1.836x (348/344ms) |

Nothing. `v_rs2` overlaps entirely; `v_rs4` is maybe 1.5%. The reason is the
same one that made the three-accumulator experiment a wash: this loop is
**load-bound**, not FLOP-bound. Each output takes 25 unaligned 32-byte loads
and 25 broadcasts, and halving the arithmetic does not touch that. libjxl
gets its speed here from eight lanes -- which we now also have -- not from
the fusing.

Reverted, and the reason is recorded at `JXL_TARGET_AVX2` so that adding
`fma` there later is a deliberate act rather than an accident.

### The fused-loop rewrite: the shadow rows are not redundant
libjxl decodes a Modular channel in one function with the neighbour tracking,
the property fill, the tree walk and the ANS read all inlined together. Ours
splits that across `props_compute`, `ma_get_leaf`, `jxl_dec_read_clustered`,
`predict_sample` and `pred_record`. Fusing them is the obvious remaining
structural idea, and the row-indexed rewrite of the *fixed-leaf* track earlier
had already won 11% on `m_e1` doing exactly this.

The part worth attacking is `pred_record`'s scratch. It keeps two width-sized
rows and copies every decoded sample into one of them -- a second store per
sample, plus a pointer swap per row -- to hold values the channel already
has. Reading the code, the two buffers are cleverer than they look: within a
row, `curr_row[x-2]` is the current row's already-written west-west sample
while `curr_row[x]` is still row *y-2*, so one buffer serves both `pred_ww`
and `pred_nn`. Both are nevertheless in the channel, at `[y][x-2]` and
`[y-2][x]`, so the buffers can be dropped and every neighbour indexed
directly.

Done, byte-identical over all 1242 corpus files -- and **3-4% slower**,
everywhere:

| preset | shadow rows p1 / p2 | channel-indexed p1 / p2 |
|---|---|---|
| `m_resp` | 1.337x / 1.330x | 1.389x / 1.386x |
| `lm_d1` | 1.335x / 1.331x | 1.390x / 1.394x |
| `m_e9` | 1.209x / 1.205x | 1.252x / 1.245x |
| `m_e7` | 1.234x / 1.221x | 1.272x / 1.270x |
| `v_prog` | 1.880x / 1.907x | 1.948x / 1.972x |
| `m_e3` | 1.326x / 1.321x | 1.356x / 1.345x |

(The absolute times overlap here because libjxl's own column drifted 6.7%
between runs; the ratio is what to read, since both decoders run interleaved
in the same process. Six presets, two passes, no overlap in any of them.)

The scratch rows were buying **locality**, not just bookkeeping. Two
width-sized buffers stay in L1 together; the channel's rows y, y-1 and y-2
are a stride apart, so on a wide channel each is a different set of lines,
and the index needs a multiply where the buffer needed a pointer add. The
extra store per sample is cheaper than the three scattered loads it saves.

Which also explains why the same transformation *did* pay on the fixed-leaf
track: there the predictors only reach n/w/nw, so it touches rows y and y-1 --
adjacent and hot -- and it removed a per-sample switch and the whole state
machine along with them. Here row y-2 is needed too and nothing else got
simpler.

Taken with force-inlining the Modular chain having measured 8.7% slower
earlier, the conclusion is that our split into separate functions is not what
costs us against libjxl. `ma_get_leaf` at ~4 dependent loads per sample,
`sc_predict`, and the ANS read are each near their own local optimum, and
fusing them does not make any of them do less work.

### v_prog: no v_prog-specific problem, and the MA walk is already short
`v_prog` at 1.93x was the worst remaining ratio and the one preset never
profiled. It turns out to have nothing of its own wrong with it. The `-vs`
profile is the same shape as `m_resp`'s:

| | |
|---|---|
| libjxl `DecodeModularChannelMAANS<0>` | 19.3% |
| ours `ma_get_leaf` | **14.2%** |
| ours `sc_predict` | 9.7% |
| ours `dec_read_symbol` | 6.3% |
| ours `jxl_modular_decode` (self) | 3.6% |
| ours `sc_record` | 2.6% |

36.4% against libjxl's 19.3% for the identical work. `v_prog` is simply a
VarDCT file whose Modular part -- the LF image, decoded once per pass --
dominates, so it inherits the Modular gap rather than having one of its own.
There is no progressive-specific work being repeated.

Three things checked, all negative:

**The fold threshold, again.** `v_prog`'s global tree is 1693 entries and its
channels go down to 32x64 = 2048 samples, so the rebuild looked nearly 1:1
with the samples it serves -- a much worse ratio than the `m_resp` case that
had already been swept. Sweeping it anyway: 1.932x at the current threshold,
1.932x / 1.942x / 1.964x / 1.967x as it rises. Flat then worse, same as
before. The earlier sweep not covering `v_prog` was a real gap in that test;
covering it changes nothing.

**Cache pressure from the big tree.** 1693 entries is 47KB, past L1, which
would explain a slow walk. But folding already collapses it: **1693 -> 185
for a 32x64 channel, 377 for 128x256**. The tree actually walked is 5-10KB.
Not the mechanism.

**Walk length.** Instrumenting `ma_get_leaf`: 4.20 entries per walk on
`v_prog`, 2.95 on `m_resp`, 5.16 on `m_e9`. Each entry covers two tree
levels, so that is 6-10 levels for trees of 185-377 entries -- about what a
balanced tree of that size costs, and there is no anomaly to remove.

So `ma_get_leaf` is at a local optimum given its shape: roughly four
dependent loads per sample, already two levels per load, already walking a
folded tree that fits L1. Closing the rest of this gap means what libjxl
does -- one fully inlined per-sample loop specialised per tree shape, with
the walk, the predictor and the ANS read fused -- which is a much larger
change than any single optimisation left on the list.

### The vertical squeeze was walking the image a column at a time
Two ideas came out of profiling `m_resp`, the biggest remaining loss. Only
the second one was right.

**The specialisation guard, which was wrong.** `m_resp`'s streams carry 20
channels of 32x64, so 2048 samples against a ~389-entry tree rebuild -- that
looked like the per-channel folding paying for itself many times over on tiny
channels, and the guard (`w*h >= nflat`) looked far too loose. Sweeping the
multiplier says otherwise:

| threshold | `lm_d1` | `m_resp` | `m_e3` |
|---|---|---|---|
| `x1` (current) | **1.480x** | 1.416x | 1.332x |
| `x8` | 1.545x | 1.406x | 1.324x |
| `x64` | 2.199x | 1.440x | 1.314x |
| never fold | 2.879x | 1.597x | 1.316x |

Raising it only makes things worse, and `lm_d1` collapses -- folding pays even
on a 2048-sample channel, because it shortens *every* walk and the rebuild is
one pass. The guard is already in the right place.

**The vertical squeeze, which was.** `squeeze_inverse_v` was 4.4% of `m_resp`
against libjxl's ~1.5%, and the reason is memory, not arithmetic. It walked
one column at a time: for a 2268-wide channel that is a strided gather
touching a separate cache line for all 1512 rows, then the next column comes
back for the same lines once they have been evicted, and the stores go back
out the same way.

The lifting step down a column is genuinely serial -- `top` feeds the next
row's tendency -- so this cannot be vectorised across y. But neighbouring
columns are completely independent, so a strip of 16 of them runs in lockstep:
64 bytes, so every cache line fetched is used in full, and the copy in, the
tendency pass and the stores back all run sequentially. `squeeze_tendency`
itself is left alone; it has int64 arithmetic and a divide by 12 that SSE2
would not enjoy, and it did not need touching.

| preset | per-column p1 / p2 | strip-16 p1 / p2 |
|---|---|---|
| `lm_d1` | 1.483x / 1.451x (1877/1707ms) | **1.318x / 1.335x (1568/1608ms)** |
| `m_resp` | 1.411x / 1.405x (2806/2635ms) | **1.346x / 1.333x (2503/2522ms)** |
| `m_e3` | 1.332x / 1.320x | 1.331x / 1.331x (no squeeze) |

The horizontal squeeze needs no equivalent -- it already runs along rows, so
its accesses were contiguous to begin with.

The arithmetic is untouched, so output is byte-identical to the previous
commit across all 1242 corpus files. Corpus **1.48x -> 1.46x**. ASan clean,
115 reproducers clean, amalgamation compiles.

### Upsampling eight wide, and one thing that looked obvious and was not
`v_rs2` and `v_rs4` were the worst ratios left, and a `-vs` profile of
`P3-sRGB-red.v_rs2` made the comparison unusually direct, because both
decoders name the same stage:

| | |
|---|---|
| ours `up_block4` | **26.4%** |
| libjxl `UpsamplingStage::ProcessRowImpl<2>` | **6.2%** |

Four times slower at the identical filter. Reading libjxl's version, the
algorithm is the same -- 25 taps per output, vectorised across x -- and it
differs in three ways: it runs eight lanes on AVX2, it uses FMA, and it sums
into **three** accumulators rather than one.

The three accumulators looked like the interesting one. Twenty-five products
summed into a single register is a 25-deep chain of dependent adds, and at
~4 cycles each that is 100 cycles of pure latency per output. Splitting it
three ways (and taking libjxl's exact grouping, so the rounding would match
the reference too) should have been most of the gap.

It is a **wash**: 700/683ms against 691/693ms on `v_rs2`. The reason is that
the chain was never exposed -- the `ox` loop already runs N independent
outputs over the same taps, so the out-of-order engine had plenty to overlap
the chain with. Reverted; it was 25 lines of unrolled code for nothing.

The gap was simply lanes. `up_block8` is `up_block4` widened, and only the
store needed thought: each vector holds one output column for eight input
samples while the row wants them interleaved, so splitting each accumulator
into its two 128-bit halves turns the problem back into exactly the
four-sample interleave that already existed, applied twice -- no 8-wide
shuffle network, and the N == 2 unpack and N == 4 transpose are reused as-is.
No FMA, so all three builds still agree bit for bit.

| preset | SSE2 4-wide p1 / p2 | AVX2 8-wide p1 / p2 |
|---|---|---|
| `v_rs2` | 2.405x / 2.417x (681/689ms) | **2.055x / 2.020x (587/585ms)** |
| `v_rs4` | 2.310x / 2.315x (438/445ms) | **1.828x / 1.854x (354/355ms)** |

Corpus **1.49x -> 1.48x**. Scalar, SSE2-only and AVX2 builds diffed
byte-identical over all 1242 corpus files, verdicts unchanged, ASan clean,
115 reproducers clean, amalgamation compiles.

### Caching the WP lookup table on the tree
The WP-error table is 16384 tree walks to build, and it was built **per
channel**. That is fine for one big channel and bad for the way frames are
actually laid out: `flower_alpha.m_e3` decodes 54 group streams of 4 channels
each, so it built 216 copies of the same table. `flower_alpha.v_e3` builds 54
(one alpha channel per group, each 256x256 -- exactly the size threshold, so
the table cost a quarter of the samples it served).

The table is a function of the WP error alone whenever no real node tests the
channel or stream index, which is exactly what `ma_tests_const_props` already
reports for the folding pass. Both files come back `fold=0`, so one table
serves every channel of every stream, and it now lives on the `jxl_ma_config`
and is built once.

That condition is doing double duty and both halves matter. It is what makes
the table channel-independent, and it is also what guarantees `cma == ma`, so
the leaf pointers the table stores point into `ma->flat` rather than into a
per-channel specialised tree that gets freed at the end of the channel.
Caching a table of dangling pointers is the obvious way to get this wrong.

| preset | rebuild p1 / p2 | cached p1 / p2 |
|---|---|---|
| `m_e3` (ours, ms) | 2858.6 / 2864.0 | **2745.3 / 2738.2** |
| `v_d1` (ours, ms) | 919.5 / 942.8 | 910.9 / 956.1 |

`m_e3` is a clean 4.2% with libjxl's column flat at 2070-2122ms. The VarDCT
presets do not move, and the reason is visible in the same debug line that
gave `fold`: `m_e3` carries four channels per stream against `v_e3`'s one, so
it had four times the redundant builds to remove. Predicting this would help
the alpha-heavy VarDCT files was wrong -- 54 rebuilds saved is real work, but
it is small next to the entropy decode those files are actually spending
their time in.

Output byte-identical to the previous commit across all 1242 corpus files.
Corpus stays at **1.49x** -- the gain is concentrated in one preset and does
not move the total. ASan clean, 115 reproducers clean.

`JXL_DEBUG_TRACK` now also prints `fold` and the first channel's dimensions,
which is what made the four-channels-versus-one explanation visible.

### Restructuring the fixed-leaf loop the way libjxl does
Reading `encoding.cc` again for the shape rather than the tracks: libjxl does
not just specialise on the *tree*, it specialises on the **predictor**, and
its fast tracks index the channel's own rows. Its "Gradient very fast track"
is a plain double loop with `left`, `top` and `topleft` read out of `r[x-1]`
and the row above, and the guess spelled out inline.

Ours resolved the leaf once and then still ran, per sample, a
`predict_sample` switch on a runtime predictor plus `pred_record` -- a state
machine maintaining n/w/nw and swapping a pair of scratch rows. All of that
to produce values that were already sitting in the channel: the scratch rows
hold exactly what the channel rows hold, both written from the same `value`,
and row y+1 is untouched until row y is done.

So the fixed-leaf track now switches on the predictor *outside* the loop and
indexes the channel directly. The edge cases have to be reproduced exactly,
and they turn out to be the same convention libjxl uses: `pred_record` leaves
n = w = nw equal to the previous sample on row 0 and equal to `prev_row[0]` at
the start of every later row, which is `left` falling back to `top` and
`top`/`topleft` falling back to `left`. Predictors that reach further than
n/w/nw -- north-east, west-west, the averages over them -- keep the state
machine, which knows how to find those.

| preset | state machine p1 / p2 | row-indexed p1 / p2 |
|---|---|---|
| `m_e1` | 1.921x / 1.937x | **1.724x / 1.722x** |
| `lm_d1` | 1.507x / 1.522x | **1.458x / 1.451x** |
| `m_e3` | 1.348x / 1.357x | 1.346x / 1.343x |
| `m_resp` | 1.402x / 1.402x | 1.398x / 1.402x |
| `v_e3` | 1.856x / 1.856x | 1.883x / 1.890x |

`m_e1` is 11% faster -- 922/946ms down to 837/832ms. `v_e3` reads worse but
is not: ours spans 1042-1070ms on *both* sides and libjxl's own column swings
561-577ms across the same runs, so that column is inside the noise. Only the
presets that actually take the fixed-leaf track move, which is the check that
the gain is where it claims to be.

The values computed are identical, only their source changed, so output is
byte-identical to the previous commit across all 1242 corpus files. Corpus
**1.51x -> 1.49x**. ASan clean, 115 reproducers clean, amalgamation compiles.

### Making the weighted predictor's bit-scans branchless: measured, reverted
`sc_predict` is still the single biggest item in a VarDCT-with-alpha decode
(13.5% on `flower_alpha.v_e3` -- the alpha channel is Modular-coded, and its
streams already take the WP lookup-table track, so the predictor itself is
the irreducible part). Its hottest line is the four `sc_weight_one` calls at
2.9%, and each contains a branch around a bit-scan:

```c
uint32_t shift = v > 1 ? jxl_floor_log2_u64(v) : 0;
```

`floor_log2(v | 1)` produces exactly the same value for every input -- 0 for
both 0 and 1 -- and removes the branch. Same trick applies to the `log_weight`
computation a few lines down. Four of these run per sample.

It does not pay. Interleaved, five runs, two passes, with libjxl's column flat
at 550-554ms throughout:

| preset | branch p1 / p2 | branchless p1 / p2 |
|---|---|---|
| `v_e3` | 1.849x / 1.843x | **1.900x / 1.891x** (worse) |
| `v_prog` | 1.905x / 1.934x | 1.925x / 1.947x (worse) |
| `m_e3` | 1.349x / 1.342x | 1.341x / 1.337x (better) |
| `m_e9` | 1.198x / 1.196x | 1.188x / 1.192x (better) |
| `m_e7` | 1.215x / 1.210x | 1.212x / 1.210x |

Small gain on the Modular presets, a real 2.3% loss on `v_e3` -- ours went
1024ms -> 1045ms while libjxl did not move, so it is the change and not the
machine. Reverted.

The explanation is that the branch was *predictable*. Error sums are usually
small, so `v <= 1` most of the time and the branch skipped the bit-scan
entirely; forcing `BSR` to run always puts its latency on the dependency
chain into `shift`, which then feeds both the table index and the final shift.
A well-predicted branch that skips a latency chain beats a branchless form
that cannot. Worth remembering before reaching for the next `| 1`.

### The weighted predictor was round-tripping through memory
With `m_e1`'s prefix decoding fixed, the biggest remaining losses were `m_e3`
(807ms) and `m_resp` (716ms), both ANS-coded. A `-vs` profile of
`flower_alpha.m_e3` put the whole thing in one place:

| | |
|---|---|
| libjxl `DecodeModularChannelMAANS<0>` | 41.9% -- the whole Modular decode |
| ours `sc_predict` | **21.7%** |
| ours `dec_read_symbol` | 8.2% |
| ours `ma_get_leaf` | 6.1% |
| ours `sc_record` | 5.7% |

`sc_predict` plus `sc_record` is 27.4% -- the weighted predictor is more than
half of our Modular time.

`sc_predict` computes four sub-predictions and a prediction, writes each
straight into the caller's `jxl_sc_result`, and then reads them back a few
lines later for the weighted sum and the clamp. Because they go out through a
pointer the compiler has to assume they might alias the `jxl_sc_pred` input,
so every one of those stores came straight back as a reload -- once per
sample. Keeping them in locals and storing once at the end is the same fix
the weight lanes in this function already had (they were unrolled out of
stack arrays for exactly this reason, and that was worth 6.7% at the time).

| preset | via `out` p1 / p2 | locals p1 / p2 |
|---|---|---|
| `m_e3` | 1.419x / 1.390x | **1.353x / 1.343x** |
| `m_e7` | 1.276x / 1.243x | **1.216x / 1.217x** |
| `m_e9` | 1.247x / 1.225x | **1.197x / 1.200x** |
| `m_resp` | 1.423x / 1.391x | 1.397x / 1.400x |
| `lm_d1` | 1.546x / 1.476x | 1.509x / 1.533x (noise) |

The three that move are the ones that lean hardest on the weighted
predictor; `lm_d1` barely uses it and its numbers are inside the run-to-run
spread. The arithmetic is untouched, so output is byte-identical to the
previous commit across all 1242 corpus files.

Corpus **1.52x -> 1.51x**. ASan clean, 115 reproducers clean.

### The bit reader was refilling on every peek
`m_e1` was the worst ratio among the files that lose real time -- 2.24x, 590ms
across the preset -- which is odd, because it takes the *cheapest* Modular
track there is: its tree is five nodes, folds to a single leaf, and skips the
property fill entirely. So the cost had to be in the entropy decode, and a
`-vs` profile (ours and libjxl in one process, both symbolized) said exactly
that:

| | |
|---|---|
| libjxl `DecodeModularChannelMAANS<1>` | **25.6%** -- the whole Modular decode |
| ours `pfx_read` | 22.3% |
| ours `read_uint` | 12.6% |
| ours `jxl_br_peek` | 4.4% |

`jxl_br_peek` appearing as its own entry is the tell: it was an out-of-line
call per decoded symbol. And it called `jxl_br_refill` *unconditionally* --
loading eight bytes, shifting and OR-ing them into the buffer even when the
buffer already held 56 bits and the refill would add nothing.

Both fixed together: `peek`, `consume` and `read` moved into the header as
inline functions, and the refill happens only when `nbits < n`. That is safe
for the obvious reason -- peeking n bits reads only the low n of the buffer,
and a refill only ever adds bits *above* position `nbits`, so skipping it
while `nbits >= n` returns the identical value. A short stream still refills
and still sets the sticky error.

| preset | out-of-line p1 / p2 | inlined p1 / p2 |
|---|---|---|
| `m_e1` | 2.243x / 2.248x | **1.904x / 1.905x** |
| `m_e3` | 1.388x / 1.398x | 1.385x / 1.400x |
| `m_e7` | 1.243x / 1.253x | 1.245x / 1.247x |
| `m_resp` | 1.399x / 1.392x | 1.389x / 1.387x |
| `lm_d1` | 1.506x / 1.508x | 1.500x / 1.498x |

Only `m_e1` moves, and that is the point rather than a disappointment: it is
the preset that codes with **prefix** (Huffman) codes, where `pfx_read` calls
peek and consume per symbol. The others use ANS, whose inner loop does its own
bit handling and never went through `jxl_br_peek`. Which says where to look
next.

Corpus **1.54x -> 1.52x**. Verdicts unchanged, ASan clean, 115 reproducers
clean, amalgamation still compiles.

### Packing output pixels without shuffling
`write_pixels` was 8.0% of a VarDCT decode -- about 12 cycles a pixel for
what is a quantise and a store. The quantise was already vectorised; the
store was not. Four pixels came back from `quantize4` as four separate
`uint32` arrays and were then written component by component, through a
per-pixel chain of tests on `gray`, `bgr`, `has_alpha`, `wide` and `ncomp`
that are fixed for the entire image.

The two common 8-bit RGB formats need no shuffling at all to pack. Each
lane's components are already 0..255 in separate 32-bit lanes, so
`r | g<<8 | b<<16 | a<<24` lays out a whole pixel per lane and four pixels
become one store. RGBA32 stores those sixteen bytes directly.

RGB24 has no fourth component to absorb the alpha slot, so each pixel is
written as a **4-byte** store whose top byte lands on the next pixel and is
overwritten by it. The loop stops four pixels short of the row so the final
overhang stays inside the row, and the scalar tail rewrites it. ASan over
the corpus is the check that the bound is right.

Measured interleaved, five runs, two passes:

| preset | scalar p1 / p2 | packed p1 / p2 |
|---|---|---|
| `jpeg` | 1.973x / 1.984x | **1.855x / 1.856x** |
| `v_icc` | 1.708x / 1.734x | **1.642x / 1.641x** |
| `v_d1` | 1.775x / 1.761x | **1.703x / 1.706x** |

The packed path produces the same bytes as the scalar one, so output should
be exactly unchanged, and all 1242 corpus files decode byte-identically to
the previous commit's binary. Corpus **1.58x -> 1.54x**. ASan clean, 115
reproducers clean.

### Two buffers that were being zeroed for nothing
`memset_repstos` sat at 7.6% of a VarDCT decode, and the coefficient planes
-- the obvious suspect, 41MB a frame -- genuinely need their zeros, because
the HF scatter writes only the non-zero coefficients and accumulates them
with `+=`. But 41MB is about 2% of that decode, not 7.6%, so the arithmetic
did not add up and it was worth counting rather than assuming. Instrumenting
`jxl_calloc` to report every allocation over 64KB gave 65MB zeroed per
decode:

| | |
|---|---|
| 3 x 13.7MB | coefficient planes -- **required** |
| 1 x 10.3MB | the output image buffer |
| 3 x 4.0MB | the LZ77 windows |

The other 23MB is waste. `write_pixels` covers every byte of the output
buffer -- its stride is exactly `width * bpp` and it writes all of them --
so zeroing it first is pure cost. And the LZ77 window never reads a slot it
has not written: a copy reads `window[copy_pos]` for `copy_pos` in
`[num_decoded - distance, num_decoded)`, `distance` is clamped to
`num_decoded` immediately above, and every index below `num_decoded` was
written by the store at the end of `jxl_dec_read_clustered`. That holds for
malformed streams too, so the output stays deterministic rather than
depending on what the allocator handed back.

Both arguments are the kind that are easy to get wrong, so neither is left
as an argument: `-DJXL_POISON_UNINIT` fills both buffers with 0xCD, and that
build was diffed against the zero-filled one over the whole corpus. No file
changed. (A first attempt at this checked nothing -- it passed an env var
the test runner does not read, so it silently re-ran the ordinary build.)

Measured interleaved, five runs, two passes:

| preset | calloc p1 / p2 | malloc p1 / p2 |
|---|---|---|
| `v_icc` | 1.891x / 1.892x | **1.698x / 1.713x** |
| `jpeg` | 2.076x / 2.076x | **1.983x / 1.993x** |
| `v_d1` | 1.826x / 1.834x | **1.764x / 1.777x** |

Corpus **1.60x -> 1.58x**. Verdicts unchanged, ASan clean, 115 reproducers
clean.

### Gaborish in place, with two saved rows
`memcpy_repmovs` was 6.0% of a VarDCT decode even after the coefficient
planes stopped being copied out. Most of what was left was gaborish: it
filled a full w*h scratch plane and then copied the whole thing back, three
full passes over the image per channel, all of it through DRAM.

None of that is needed. The filter writes row y from rows y-1, y and y+1 of
the *input*, and row y+1 has not been written yet when row y is produced --
so it can be read straight out of the plane. Only rows y-1 and y need to
survive being overwritten, and two saved rows is enough to run the whole
filter in place: save row y into a two-row ring just before writing over it,
and row y-1 is still in the other half from the previous iteration. A
row-sized buffer that stays in L1 replaces a full-image scratch plane.

Measured interleaved, five runs, two passes:

| preset | scratch p1 / p2 | in-place p1 / p2 |
|---|---|---|
| `v_icc` | 1.934x / 1.909x | **1.869x / 1.875x** |
| `v_d1` | 1.881x / 1.879x | **1.816x / 1.822x** |
| `jpeg` | 2.064x / 2.046x | 2.067x / 2.063x |

`jpeg` does not move because those files mostly do not run gaborish at all,
which is a reasonable check that the measurement is attributing the gain to
the right thing.

The arithmetic is untouched -- only where its inputs are read from -- so the
output should be *exactly* what it was, and that was checked rather than
assumed: all 1242 corpus files decode byte-identically to the previous
commit's binary. Corpus **1.60x**. ASan clean, 115 reproducers clean.

### The DCT column pass, eight wide
With dequantisation and chroma-from-luma vectorised, `dct_1d_v4` was left
holding 16.5% of a VarDCT decode -- the largest single item and, unlike the
memset beside it, actual arithmetic.

It was already four lanes wide. The reason to widen only the *column* pass is
structural: that pass gathers a whole row per step, and four consecutive
floats from a row are exactly four columns' values at that row, so the gather
already is the transpose and widening it is a wider load and nothing else.
The row pass would need a real 8x8 transpose in and out to match. On the 8x8
blocks that dominate a VarDCT frame, this turns the two column passes into
one.

`dct4_v8` and `dct_1d_v8` mirror the four-lane pair expression for
expression, so every lane performs the same operations in the same order as
the scalar code. No FMA, for the usual reason: fusing would round once where
the other two round twice.

Measured interleaved, five runs, two passes -- because the first full-corpus
sweep came back 1.64x against 1.63x and it was worth establishing whether
that was the change or the noise. It was the noise:

| preset | SSE2 pass 1 / 2 | AVX2 pass 1 / 2 |
|---|---|---|
| `v_icc` | 2.011x / 2.017x | **1.922x / 1.916x** |
| `v_d1` | 1.932x / 1.948x | **1.873x / 1.868x** |
| `jpeg` | 2.084x / 2.079x | **2.045x / 2.063x** |

Corpus **1.61x** (best of five; the `-runs 3` sweeps this session read about
a point higher and vary by about that much between runs). Scalar, SSE2-only
and AVX2 builds all diffed byte-identical over the 1242 corpus files,
verdicts against libjxl unchanged, ASan clean, 115 reproducers clean.

### Two VarDCT loops: a divide per sample, and a scalar dequantiser
With the presets clustered around 2x and no single file standing out, the
next targets came from the shared VarDCT core rather than any one preset.
`jxl_dequant_varblock` was 7.6% of a decode and `jxl_cfl_hf` 4.1%.

**Chroma-from-luma** was the sillier of the two. Its two correlation factors
are indexed by `x / 64`, so they are constant across each run of 64 columns,
but the loop recomputed both per sample -- an int-to-float and a **divide**
each, to produce a value that had not changed in 63 iterations. Walking the
row in runs of 64 hoists them out, and what remains is two multiply-
accumulates over contiguous floats, which vectorise directly.

**Dequantisation** is a per-coefficient convert-from-int, a biased rounding
correction, and two multiplies. The correction picks between `v * bias` and
`v - numerator / v` on `|v| <= 1`. Vectorised, both legs are computed and
selected bitwise -- and the divide in the discarded leg is by zero exactly
when the small leg is taken, so it is an infinity that the select throws
away rather than anything that can reach the output.

| preset | before | after |
|---|---|---|
| `jpeg` | 2.28x | **2.10x** |
| `v_icc` | 2.09x | **2.01x** |
| `v_d1` | 2.02x | **1.96x** |

Corpus **1.66x -> 1.63x**, the first time under 1.65x. Scalar and SSE2 builds
diffed byte-identical over all 1242 corpus files (`-DJXL_VARDCT_FORCE_SCALAR`),
verdicts against libjxl unchanged, ASan clean, 115 reproducers clean.

The 41MB of `memset` per frame that shows up alongside these is *not* a
target: the HF coefficient scatter writes only the non-zero coefficients and
accumulates them with `+=` across passes, so the plane genuinely has to start
at zero.

### Handing the coefficient planes over instead of copying them out
The VarDCT coefficient planes are padded out to whole 8x8 blocks, so they are
wider than the image. Cropping them into the output planes was a row-by-row
`memcpy` of the whole image, three times per frame -- 41MB on a 2268x1512
image -- plus three full-image allocations to copy into. `memcpy_repmovs` was
**9.4%** of a VarDCT decode and `memset_repstos` another 6.0%, the two of them
second only to the DCT.

None of it was necessary. A `jxl_fplane` already carries its own stride, so
the crop is nothing more than a smaller `w` and `h` over the same buffer: the
plane can simply take ownership of the coefficient allocation and keep the
block padding as stride. No copy, no second allocation, and the pages are
already warm.

What made this a real change rather than a one-liner is that two things
downstream assumed a plane's rows were contiguous -- `jxl_ycbcr_to_rgb` and
the `jxl_xyb_to_linear` / `jxl_linear_to_tf` pair were each handed
`w * h` samples as one run. Both now go a row at a time, which costs nothing
measurable: a row is thousands of samples, far more than the vector loops
inside them need to amortise a call. Everything else in the pipeline -- the
loop filters, upsampling, splines, noise, `write_pixels` -- was already
reading `plane.stride` and needed no change.

Every VarDCT preset moved, which is the point of it:

| preset | before | after |
|---|---|---|
| `jpeg` | 2.28x | **2.28x** |
| `v_prog` | 2.32x | **2.22x** |
| `v_icc` | 2.24x | **2.09x** |
| `v_e3` | 2.20x | **2.08x** |
| `v_p3` | 2.17x | **2.04x** |
| `v_d1` | 2.17x | **2.02x** |
| `v_2020` | 2.14x | **2.01x** |

Corpus **1.70x -> 1.66x**. Verdicts against libjxl unchanged, ASan clean --
which is the check that matters here, since the fix moves ownership of an
allocation and a stale free would show up as a double free. 115 reproducers
clean.

### The 709 curve was paying for precision libjxl does not use
`v_2020` sat at 2.61x while `v_p3` -- same kind of file, same pipeline --
sat at 2.17x. The only difference is the transfer function: P3 files declare
sRGB, and sRGB already had libjxl's polynomial-and-table fast path, while
Rec.2020 files declare **709**, which was a `powf(v, 0.45f)` per sample.
The profile put `powf` at **23.6%** of the whole decode, the hottest thing
in the file by a factor of three, with `jxl_linear_to_tf` at 34.1% inclusive.

libjxl does not call `powf` there either. Its own encode path evaluates the
curve with two rational polynomials -- `FastLog2f` and `FastPow2f` in
`base/fast_math-inl.h`, together about 3e-5 relative error -- so the exact
`powf` was not buying accuracy against the reference, it was buying
*disagreement* with it. Porting the same pair, scalar and four lanes wide,
makes the output closer to libjxl rather than further away.

Against an 8-bit output step of 1/255 there are four orders of magnitude to
spare, and the corpus agrees: every `v_2020` file reports byte-for-byte the
same error statistics against libjxl as before the change (`max 1, rms
0.499` and so on), and no verdict anywhere in the corpus moved.

| | before | after |
|---|---|---|
| `v_2020` | 2.61x | **2.14x** |
| `v_p3` (control) | 2.17x | 2.17x |

Which lands `v_2020` on top of `v_p3`, as it should be -- the transfer
function was the whole gap.

Only the 709 curve is switched. The gamma, DCI and PQ paths still call
`powf`: nothing in the corpus exercises them, so the change could not have
been measured or verified there, and an unverifiable change to numerics is
not worth making. Corpus **1.72x -> 1.70x**; scalar and SSE2 builds diffed
bit-identical, ASan clean, 115 reproducers clean.

### Upsampling: across x, not across the taps
`v_rs2` at 3.82x and `v_rs4` at 3.23x were the worst remaining ratios, and
`jxl_upsample_plane` was 36% of a resampled file's decode -- still 35.8%
after the easy fixes below, so the shape of the loop was the problem, not
its details.

The filter expands each input sample to an NxN block, every output of which
is a 5x5 weighted sum of the input neighbourhood, then clamps it to the min
and max of that neighbourhood. Written per output sample that is: gather 25
taps into a scratch array, reduce them to a min and a max, then do NxN
25-tap dot products each ending in a horizontal reduction.

Vectorising **across x** instead changes all of it. The tap a lane wants is
`srow[py][x + px - 2]`, so four consecutive x are four consecutive floats:
the neighbourhood is never gathered, each tap is one unaligned load feeding
four outputs at once, and the horizontal reduction disappears -- one
accumulator per output column, 25 products added in plain scalar order. The
clamp bounds come from five sliding 5-wide min/max windows over the same
loads. Each vector then holds one output column for four input samples, so
the row wants them interleaved: N=2 is an unpack pair, N=4 a 4x4 transpose.

Two smaller fixes first, both worth having on their own: the 25-element min
and max was 48 scalar compares per input sample, and the two innermost loops
re-tested `dx >= out_w` and `dy >= out_h` per output sample when they can
only fire on the last partial block. Together 3.82x -> 3.51x and
3.23x -> 2.93x; the restructure took it the rest of the way.

| | before | +bounds/minmax | +across-x |
|---|---|---|---|
| `v_rs2` | 3.82x | 3.51x | **2.81x** |
| `v_rs4` | 3.23x | 2.93x | **2.63x** |

The wide path handles the interior; the first and last two columns, the last
partial block, and any plane too narrow for it still go one sample at a time.
Those helpers are now plain scalar, which is a **correctness** improvement as
much as a simplification: the hand-vectorised 25-tap dot product they used to
run summed four partial accumulators and reduced them, an association the
scalar loop does not use, so the scalar and vector builds had never actually
agreed. Diffing the two builds over the corpus found 56 files differing.
With the interior on the wide path and the border scalar, all 1242 agree
byte for byte -- which is what `-DJXL_UPSAMPLE_FORCE_SCALAR` now exists to
check.

Corpus **1.76x -> 1.72x**. Verdicts against libjxl unchanged, ASan clean,
115 reproducers clean.

### The spline splat, four and eight lanes wide
With the Modular work done, the single worst file in the corpus was
`splines.jxl`: 743ms lost at 4.30x, 2.5% of the whole corpus in one 81-byte
file. The profile was unambiguous -- `jxl_render_splines` was **87.6%** of
all samples, 84% of it on two source lines:

```
   45.8%  factor = spline_erf((half + 0.354f) * inv_sigma) -
                   spline_erf((half - 0.354f) * inv_sigma);
   38.5%  rows[c][x] += vs[c] * ff;
```

Per pixel that is a `sqrtf`, two rational-approximation `erf`s (a divide
each), and three read-modify-writes. Pure arithmetic over x with no
cross-lane dependency, which is the case where vectorising is bit-identical
rather than merely close: each lane runs the identical operations in the
identical order and rounds the same way. So `spline_erf` gained a 4-lane and
an 8-lane twin and the splat loop runs AVX2, then SSE2, then a scalar tail.

Two details worth keeping. The sign restore selects on `x < 0` rather than
copying x's sign bit, because `-0.0f` has the sign bit set but must take the
*positive* branch to match the scalar `x < 0.0f ? -result : result`. And no
FMA anywhere: fusing would round once where the scalar rounds twice.

Unlike the element-wise kernels -- where AVX2 measured a net negative and was
removed -- this loop is divide- and sqrt-bound, so the wider lanes pay:
421ms -> 306ms and 422ms -> 300ms, interleaved, two passes.

| | `splines.jxl` |
|---|---|
| before | 969ms, 4.30x |
| SSE2 | 370ms, 1.68x |
| AVX2 | **256ms, 1.15x** |

Corpus **1.80x -> 1.76x**. All three paths -- scalar, SSE2-only and AVX2 --
were diffed against each other over all 1242 corpus files and produce
byte-identical output; that is what `-DJXL_SPLINE_FORCE_SCALAR` and
`-DJXL_NO_AVX2` exist for. 1245/1245, ASan clean, 115 reproducers clean.

### Folding the constant tests out of the tree, per channel
Properties 0 and 1 are the channel and the stream index. Neither changes
while a channel is being decoded, so every test on them has an answer before
the first sample is read -- and `lm_d1` turned out to be almost nothing but
those tests. Instrumenting the walk:

| stream | entries/walk | of which constant |
|---|---|---|
| `lm_d1` main | 11.96 (~24 tests) | **20.52** |
| `lm_d1` others | 3.13 | 4.94 |
| `m_resp` | 4.51 | 1.52 |
| `m_e7` | 4.85 | 0.51 |
| `m_e9` | 5.07 | 0.76 |

85% of `lm_d1`'s longest walk was re-deciding, per sample, a question fixed
for the whole channel. So each channel now rebuilds the flat tree with those
folded away, and walks that instead. Afterwards:

| | entries/walk |
|---|---|
| `lm_d1` main | 11.96 -> **1.60** |
| `lm_d1` others | 3.13 -> 0.46 |
| `m_resp` | 4.51 -> 3.73 |

The folding has to happen *inside* the flattening, not as a pass over the
binary tree first. An entry packs two levels, so removing a node shifts which
node lands at which level, and only the flattening knows that. `ma_flatten`
therefore grew a `fold` flag and calls `ma_fold` on each node it is about to
place; `ma_fold` walks past runs of constant tests, terminating for the same
reason the sample walk does -- child indices are already known to increase.
The binary tree and the leaf array are kept in `jxl_ma_config` for this,
where before they were freed once the flat form existed.

Entries/walk under 1 is the interesting part of that table: it means most
walks now end at the root because the whole tree collapsed to a leaf for that
channel. That is the existing fixed-leaf track, so its test changed from "the
tree only tests properties 0 and 1" to "what is left after folding is a
single leaf" -- strictly more cases, since a tree that tests real properties
elsewhere can still collapse down the branch one channel takes. Worth 1.65x
-> 1.53x on `lm_d1` by itself, on top of the folding.

Two guards. The rebuild is O(tree) against one walk per sample, so a channel
needs more samples than the tree has entries to be worth it. And a tree that
never tests properties 0 or 1 must skip the rebuild entirely -- which cannot
be asked of `ma_props_mask`, because flattening pads the slot of a child that
is a leaf with property 0 and an unreachable split, setting bit 0 on nearly
every tree. `ma_tests_const_props` asks the binary tree instead, where every
node is a real test. (An earlier note here read "property 0 is in every mask"
as if that meant something; it was this padding.)

| preset | before | after |
|---|---|---|
| `lm_d1` | 2.81x | **1.55x** |
| `m_resp` | 1.62x | **1.44x** |
| `v_d1` | 2.14x | 2.15x (tests neither, unchanged) |

Corpus **1.92x -> 1.80x**. 1245/1245 with per-file verdicts unchanged,
ASan clean, 115 reproducers clean, and a bounded fuzz run that found nothing.

### The property mask for `lm_d1`: measured, did not pay, reverted
The two specialised tracks each require the tree to test almost nothing, so
the obvious generalisation was to compute *only* the properties the tree
actually tests, whatever they are. `ma_props_mask` already reports that set.
Of the sixteen properties only three cost more than a couple of ALU ops --
12, 13 and 14 read a neighbour out of the previous or current row behind an
edge test -- so those were the ones to skip. `JXL_DEBUG_TRACK`, added here,
says which streams could benefit:

| preset | mask | tree | track |
|---|---|---|---|
| `m_e1` | `0x1` | 5 | fixed leaf |
| `m_e3` | `0x8001` | 85 | WP lookup table |
| `m_e7` | `0xbe01` | 541 | general, tests 12 and 13 |
| `m_e9` | `0xffff` | 853 | general, tests everything |
| `m_resp` | `0x1f1` | 57 / 489 | general, **skips 12-14** |
| `lm_d1` | `0x1f3` | 289 | general, **skips 12-14** |
| `v_d1` | `0x80c7` | 77 | general, **skips 12-14** |

So `lm_d1` should have skipped all three. It gained nothing: **2.811x ->
2.803x**, with `m_resp` 1.624x -> 1.619x and `v_d1` unchanged. Interleaved
A/B, 5 runs, libjxl column flat throughout.

Written first as three `mask & bit ? load : 0` expressions it was *slower*
(2.842x): the compiler picks cmov, which performs the load anyway and adds
the mask arithmetic on top. Rewriting it as one branch on a flag that is
constant for the whole channel -- which does genuinely skip the loads --
recovered that and no more. Both forms reverted.

The lesson is about where the time is, not about the mask. Those three reads
hit rows that are already in L1 with branches that predict perfectly, so they
were never costing anything. What `lm_d1` actually spends its time on is
walking a **289-node tree** per sample, and the way to make that cheaper is
to make the walk shorter, not the property fill thinner. Property 0 is in
every mask in the table above and properties 0 and 1 -- channel and stream
index -- are constant for a whole channel, so the nodes testing them could be
partial-evaluated away per channel, pruning whole subtrees off the top. That
is the generalisation of the fixed-leaf track worth trying; this one was not.

### Specialising the Modular inner loop on the tree's shape
On branch `modular-fused-loop`. The `-vs` profile said libjxl does the whole
per-sample Modular pipeline in one function at 35.5% where ours takes five at
54.5%, and force-inlining made that *worse*, so the difference is not call
overhead. Reading `encoding.cc` shows what it actually is: libjxl keeps
**specialised inner loops** picked by the shape of the MA tree
(`is_gradient_only`, `is_wp_only`), and in those it replaces the tree walk
with a precomputed `context_lookup[]` table and computes **one** property
instead of sixteen.

Measuring our own trees first, rather than guessing which specialisation is
worth writing:

    m_e1   props=0x1     only property 0 (channel)
    m_e3   props=0x8001  channel + property 15 (the WP error)
    m_e7   props=0x9e01  channel + 9..12 + WP
    m_e9   props=0xfffd  nearly everything

Property 0 is the channel index and 1 the stream index, both constant for a
whole channel. So when the tree tests nothing else, **the leaf is constant for
the channel** -- resolve it once and the tree walk leaves the per-sample loop.
And since `predict_sample` only reads the property struct for the
self-correcting predictor, with no weighted predictor in play the whole
sixteen-property fill goes as well: `props_compute` and `ma_get_leaf` both
disappear for trees shaped like `m_e1`'s.

    flower_alpha.m_e1   292.5ms  3.10x -> 233.3ms  2.27x   (-20%)
    flower.m_e1                            171.6ms  2.24x

Corpus **1.99x -> 1.96x**. 1245/1245 ok with Modular still byte-exact, ASan
clean, 115 fuzz reproducers clean.

**The WP table, the second track.** When the tree tests nothing but channel,
stream and the weighted-predictor error, the leaf is a function of one value,
so it can be tabulated: 16384 entries from the clamped error, built once per
channel, replacing the walk with an array index. `sc_predict` still runs --
the predictor's state is sequential and libjxl computes it too -- but the walk
and fifteen of the sixteen property slots leave the loop.

The table is only valid if clamping the index cannot change a decision. The
walk tests `v > split`, so clamping to HI agrees with the truth when
`split < HI`, and to LO when `split >= LO`; `ma_wp_lut_ok` checks every split
tested against property 15 and refuses the track otherwise, which is the same
bail-out libjxl's `TreeToLookupTable` has. Building it costs 16384 walks, so
it is only taken on channels with several times that many samples.

    flower.m_e3   449.4ms  1.61x -> 347.2ms  1.25x   (-23%)

Both tracks together, by preset:

    m_e1   2.41x     m_e3   1.42x     m_e7   1.31x
    m_e9   1.27x     m_resp 1.65x     lm_d1  2.86x

Corpus **1.99x -> 1.91x** over the two tracks. What is left in Modular is
`sc_predict` itself, which neither decoder can avoid, and `lm_d1` at 2.86x --
lossy Modular, whose tree tests properties 0,1,4..8 and so takes neither
track.

### Profiling libjxl next to ourselves
`bun cmd/prof.ts -vs <file>` profiles the *benchmark* harness rather than the
standalone one, so both decoders run the same work in one process, and links
it against a second libjxl built RelWithDebInfo (`deps/libjxl-dbg`, built on
demand). libjxl's own functions are then attributed by name instead of showing
up as one opaque module, which is what makes "where are we slower" answerable
rather than a guess.

Two things had to be fixed to get a usable trace. samply silently fails to
attach when handed a **relative** exe path -- the symptom is a trace full of
unrelated system processes and a duration far shorter than the run, which is
easy to misread as "the profiler does not work here". And `prof.ts` treated
every flag as taking a value, so `-vs <file>` swallowed the filename; the same
bug `tests.ts` had with `-tol`.

On `flower.m_e3`, 61k samples over 16s:

    35.5%  jxl::detail::DecodeModularChannelMAANS<0>   (libjxl, all of it)
    25.3%  sc_predict                                  (ours)
    11.0%  ma_get_leaf
     7.5%  ans_read_symbol
     5.9%  jxl_modular_decode (self)
     4.8%  sc_record
           ------
    35.5%  libjxl total vs 54.5% ours -- 1.53x, matching the measured 1.65x

The structural difference is visible: libjxl templates its whole per-sample
Modular pipeline into **one** function, where ours is five with a call each.
That looked like the explanation, so I forced the three hot ones inline --
and it was 8.7% *slower* (`m_e3` 1.65x -> 1.76x). Call overhead is not the
cost; the bloat is worse than the calls. Reverted.

What did help, slightly, came out of reading `sc_predict` line by line
afterwards: `div_lookup()` rebuilt a 65-entry table behind an init check on
every call, and it is called once per sample. As a `static const` table that
is a call and a branch per sample gone -- worth 1-3% on Modular files
(`lm_d1` 2.42x -> 2.35x), and nothing at corpus level.

### A software bit-scan was 37% of a Modular decode
Every profile so far had been taken on a VarDCT file, so all the SIMD work
went there -- while Modular is about 60% of the corpus by time. Profiling
`flower.m_e3` instead put `sc_predict` at **37.2% self**, `ma_get_leaf` at
22.6% and `sc_record` at 8.0%: the weighted predictor, not anything that had
been touched.

Inside `sc_predict`:

    uint64_t v = ((uint64_t)err_sum[i] + 1) >> 5;
    uint32_t shift = 0;
    while (v > 1) { v >>= 1; shift++; }

That is `floor(log2(v))` written as a loop, and it runs **five times per
sample** -- four in the weight loop, once for `log_weight`. `err_sum` is a
sum of accumulated prediction errors, so the loop can run twenty-odd
iterations. On a 3.4MP three-channel image that is on the order of a billion
iterations to compute something the machine does in one instruction.

`jxl_floor_log2_u64` uses `_BitScanReverse64` on MSVC and `__builtin_clzll`
elsewhere, with the loop kept as a portable fallback. It computes the same
value, so nothing about the output changes -- and Modular is byte-exact
against libjxl, so the corpus would have caught it instantly if it did.

    flower.m_e3    556.3ms  1.94x -> 453.3ms  1.65x   (-18%)
    flower.m_e9                      575.0ms  1.25x
    flower.lm_d1                     377.5ms  2.42x

Corpus **2.18x -> 2.02x**, 39.0s -> 33.3s. The single biggest step of the
whole effort, and it was neither SIMD nor an algorithm change -- just a loop
that should never have been a loop. The same shape as `noise_mirror`,
`sample_clamped` and the per-tap mirroring in `epf_pass`: the recurring bug
in this codebase is computing something per sample that the hardware or a
hoist could do once.

1245/1245 ok, ASan clean, 115 fuzz reproducers clean.

### AVX2 with runtime dispatch -- and why only one kernel kept it
`jxl_has_avx2()` in `core.c` does the detection: CPUID for the feature bit,
plus OSXSAVE and XCR0, because a CPU that reports AVX2 under a kernel that
does not save the upper halves would corrupt them across a context switch.
Cached after the first call.

The kernels sit beside their SSE2 twins in the same translation unit, so
`dist/jxl.c` stays one file. MSVC accepts AVX2 intrinsics without
`/arch:AVX2`; clang takes `__attribute__((target("avx2")))` per function.
Neither needs a separate object with different flags, and neither lets the
compiler emit AVX2 into code that has not been guarded. `-DJXL_NO_AVX2`
forces SSE2, which is how the two are diffed: 313 files, identical. No
`_mm256_fmadd_ps` anywhere -- a fused multiply-add rounds once where the
scalar code rounds twice.

**The interesting part is what got removed.** I widened the easy things
first -- the XYB inverse, `tf_srgb`, the output quantiser -- because they are
simple element-wise loops. Measured against an otherwise identical SSE2
build, ten decodes, best of three:

    file                     sse2    all-avx2        epf-only
    P3-sRGB-color-bars.v_d1  0.51s   0.49s (-3.9%)   0.48s (-5.9%)
    splines.v_e3             1.84s   1.64s (-10.9%)  1.58s (-14.1%)
    flower.v_d1              1.72s   1.67s (-2.9%)   1.66s (-3.5%)
    flower.v_prog            1.86s   1.76s (-5.4%)   1.74s (-6.5%)
    flower.m_e3              6.19s   6.27s (+1.3%)   6.23s (+0.6%)

Every file is faster with the element-wise kernels *gone*. They are
memory-bandwidth-bound, so a wider vector buys nothing, and `quantize8` is
called once per eight pixels and returns straight into SSE and scalar store
code -- an AVX-to-SSE transition each time. So only `epf_pass` keeps an AVX2
path: 12 kernel taps x 5 SAD offsets x 3 channels per sample out of an
L1-resident window, which is the one place in the decoder that is genuinely
compute-bound. An octet also suits it better than the quad does, since sigma
blocks are 8 wide and `border_sad_mul` then applies to lanes 0 and 7 only.

Corpus-wide this is small -- **2.19x -> 2.18x** -- because the corpus is
Modular-heavy and Modular never runs EPF. The gain is real but concentrated:
3.5-14% on VarDCT files, nothing elsewhere. 1245/1245 ok, ASan clean, 115
fuzz reproducers clean.

### Not zeroing planes that get overwritten, and vectorising the quantiser
The last two single-digit items on the profile, and the first one was the
interesting one because the obvious version of it is wrong.

`memset_repstos` at 8.4% was `jxl_fplane_alloc`'s `calloc` clearing a frame's
worth of planes that the very next loop overwrites. The tempting fix -- swap
the allocator to `jxl_malloc` -- would have been a **security bug**, not just
a risky optimisation: `jxl_fimage_blank_like` allocates a canvas and writes
*nothing*, relying on the zeros, so blank frames would have started showing
whatever the heap last held. Checking the six callers individually, four fill
their plane completely (the VarDCT assembly, the two Modular ones, and
`jxl_fimage_copy`, plus the upsampler's destination) and one does not. So the
uninitialised version is a separate entry point, `jxl_fplane_alloc_uninit`,
and the zeroing one stays the default.

`-DJXL_FPLANE_ALWAYS_ZERO` turns it back into `calloc`, which converts "every
sample really is written" from an argument into a diff: any plane read before
being written would show up as garbage against zeros. 210 files, identical.

`write_pixels` at 8.2% is eight formats crossed with orientation and BGR
order, so vectorising the *packing* would have been a lot of code for a
single-digit share. Its time goes on `quantize` -- a multiply, an add, two
compares and a truncating convert, per component per pixel -- so only that is
vectorised, four samples at a time into a small array that the existing scalar
store loop reads. All the format handling stays in one place.

    P3-sRGB-color-bars.v_d1   28.0ms  3.40x -> 27.2ms  3.30x
    flower.v_d1              145.2ms  3.10x -> 139.6ms 3.04x
    flower.m_e3 (Modular)                      557.0ms 1.99x

Corpus **2.23x -> 2.19x**, 37.1s -> 36.2s. Across all six rounds: 2.74x ->
2.19x, 48.4s -> 36.2s, a quarter of the wall clock, every step verified
against a scalar twin. 1245/1245 ok, ASan clean, 115 fuzz reproducers clean.

### The colour conversion, four lanes at a time
`jxl_linear_to_tf` at 11% and `jxl_xyb_to_linear` at 6.1% both looked like
transcendental-function costs and were not. `tf_srgb` is already libjxl's
polynomial-and-table approximation rather than a `powf`, and the `cbrtf` in
the XYB inverse is already hoisted out of the loop. Both loop bodies are pure
arithmetic, which means they vectorise **bit-identically** -- no approximation
argument needed, and no tolerance risk.

The XYB inverse is a straight four-at-a-time rewrite. `tf_srgb` needed one
concession: its 16-entry power table is indexed by the exponent, so those four
lookups are extracted, done scalar and reassembled -- still far cheaper than
the cubic polynomial around them, which is the bulk of the work.

Worth noting how the mistake in this one surfaced. The SSE2 detection block
sat *below* `jxl_xyb_to_linear` in the file, so its `#ifdef` was false and the
vector path silently compiled to nothing -- a build that succeeds, tests that
pass, and no speedup. Only the benchmark showed it. Moved above both uses.

    P3-sRGB-color-bars.v_d1   31.6ms  3.80x -> 28.0ms  3.40x
    flower.v_d1              155.8ms  3.39x -> 145.2ms 3.10x
    flower.v_prog            162.8ms  2.86x -> 152.3ms 2.65x

Corpus **2.31x -> 2.23x**, 38.1s -> 37.1s. Over the four rounds: 2.74x ->
2.23x, 48.4s -> 37.1s, a quarter of the wall clock gone, every step verified
bit-identical against its scalar twin. 1245/1245 ok, ASan clean, 115 fuzz
reproducers clean.

### Both DCT passes, four lanes at a time
With the loop filters vectorised, `dct_1d` was 27% self and `jxl_dct_2d` 31%
inclusive -- the single biggest cost by a wide margin.

The column pass came almost free. It already had to gather each column out of
the row-major block, and **four consecutive floats from a row are exactly the
four columns' values at that row**, so the gather *is* the transpose: load
four columns into the lanes, run the transform, store back. `dct_1d_v4` and
`dct4_v4` mirror their scalar twins expression for expression, including how
the additions associate, so every lane performs the same operations in the
same order and the result is bit-identical. Divisions by 2 and 4 become
multiplies by 0.5 and 0.25, exact for powers of two.

The row pass needed a real transpose, since rows are contiguous --
`_MM_TRANSPOSE4_PS` in, the same kernel, transpose out -- but the arithmetic
each lane sees is unchanged, so it stays bit-identical too.

One thing worth recording: `dct_1d` has a hand-written `n == 8` case whose
expressions differ from what the general recursion produces for the same
length (`(a-b)/2*sec` against `(a-b)*sec/2`, among others). `dct_1d_v4` has no
such case and takes the general path at 8, which is the length that matters
most. Those *should* agree -- scaling by a power of two is exact, so the
rounding commutes -- but "should" is what `-DJXL_DCT_FORCE_SCALAR` is for, and
140/140 files came out identical.

    P3-sRGB-color-bars.v_d1   39.7ms  4.81x -> 31.6ms  3.80x
    flower.v_d1              177.6ms  3.82x -> 155.8ms 3.39x
    flower.v_prog            185.8ms  3.27x -> 162.8ms 2.86x
    splines.v_e3             171.7ms  4.53x -> 163.1ms 4.32x

Corpus total **2.43x -> 2.31x**, 40.3s -> 38.1s. Over the three rounds of
this work: 2.74x -> 2.31x, 48.4s -> 38.1s, a fifth of the wall clock gone.
1245/1245 ok, ASan clean, 115 fuzz reproducers clean.

### SSE2 in the two loop filters, proved bit-identical
With the noise stage fixed, a samply profile of `P3-sRGB-color-bars.v_d1`
(`bun cmd/prof.ts`, which now also finds samply under `../exp/samply`) put
`epf_pass` at 6.8% self and **`jxl_apply_gabor` at 16.7%** -- and `dct_1d`
above both. EPF's share was low only because the file is small; disabling EPF
outright showed it was still **half the decode** of the slow files
(`P3-sRGB-color-bars.v_d1` 0.14s -> 0.07s, `splines.v_e3` 0.30s -> 0.15s).

Both filters are now SSE2, vectorised **across x rather than across taps**.
That choice is what makes the result bit-identical: each lane executes the
same operations in the same order as the scalar code, so there is no tolerance
question and the scalar path remains the reference. `_mm_div_ps` rather than
`_mm_rcp_ps` for the same reason.

- **`epf_pass`**: four samples per iteration when the whole quad is in the
  mirror-free interior. Sigma blocks are 8 wide and the quad is 4-aligned, so
  `x/8` is constant across it; `border_sad_mul` applies only to lanes 0 and 7
  of a block, which is two fixed patterns.
- **`jxl_apply_gabor`** had the same shape as the noise and upsampling bugs:
  `sample_clamped`, four branches, called eight times per sample even in the
  interior. Row pointers are now clamped once per row and the interior needs
  no clamping at all. Its scratch was `calloc`ed and fully overwritten, too.

`-DJXL_EPF_FORCE_SCALAR` builds the scalar side alone so the claim can be
checked rather than asserted, and it earned its keep immediately: the first
gaborish vector version paired the loads as `(n+s)+(w+e)` where the scalar
expression associates `((n+s)+w)+e`. Float addition is not associative, so 18
of 80 files differed in the last bit. Fixed, then 120/120 identical.

    P3-sRGB-color-bars.v_d1   50.9ms  6.57x -> 39.7ms  4.81x
    splines.v_e3             256.8ms  6.80x -> 171.7ms 4.53x
    flower.v_d1              244.3ms  5.27x -> 177.6ms 3.82x
    flower.v_prog            248.2ms  4.33x -> 185.8ms 3.27x

`jxl_apply_gabor` drops from 16.7% self to 2.3%. Corpus total **2.61x ->
2.43x**, 43.2s -> 40.3s. 1245/1245 ok, ASan clean, 115 fuzz reproducers clean.

### The noise convolution was doing 25 taps where 10 would do
Re-benchmarking after the corpus grew put `v_noise` at the top on both axes:
worst ratio (5.99x) and the largest share of our total decode time (8.4%).
Subtracting the same image without noise isolates the stage -- `flower` cost us
257ms of noise against libjxl's 14ms, `splines` 313ms against 15.5ms. Roughly
**18-21x slower than libjxl on that stage alone**, against ~5x everywhere else.

Three compounding problems, all in the 5x5 high-pass:

- **The box is separable and nothing exploited it.** A 5x5 box sum is a
  horizontal 5-tap followed by a vertical one: ten adds a sample instead of
  twenty-five multiply-adds.
- **`noise_mirror` -- a loop -- ran for every tap of every sample**, five for
  the rows and twenty-five for the columns, including deep in the interior
  where the answer is always `x+dx`. Exactly the mistake `epf_pass` had.
  Rows now mirror once per row, and each row splits into an interior span that
  needs no mirroring and two short edges that do.
- **Six frame-sized planes were `calloc`ed** and immediately overwritten --
  24 bytes per pixel of zeroing thrown away. Groups tile the frame and each
  writes its whole extent, so `jxl_malloc` is enough.

The two hot loops are SSE2, which is baseline on x64 -- no runtime dispatch,
and the lanes are summed in the same order as the scalar path, four at a time.

    flower.v_noise    509.7ms  7.97x -> 262.4ms  4.46x
    splines.v_noise   600.9ms  9.54x -> 337.9ms  5.51x
    P3-color-bars     106.7ms  9.82x ->  57.5ms  4.92x
    v_noise preset    5.99x, 4086ms -> 3.61x, 2335ms

The stage itself is now ~25ms against libjxl's 13.5ms on `flower`: from 18x
down to 1.85x, and `flower.v_noise` is now *faster relative to libjxl* than
the same image without noise.

The same treatment on `upsample.c`, which had the identical per-tap mirroring
and is the innermost loop of the whole filter, took `v_rs2` from 5.96x to
4.90x and `v_rs4` from 5.17x to 4.07x; its 25-tap dot product is SSE2 now too.
Less dramatic because that filter is genuinely 25 taps per *output* sample and
is not separable -- each of the N*N positions has its own kernel -- so what is
left is arithmetic libjxl also does, just 8 lanes wide to our 4.

Corpus total: **2.74x -> 2.61x**, our wall clock 48.4s -> 43.2s. 1245/1245 ok,
ASan clean, all 115 fuzz reproducers clean.

### Importing other decoders' crashes
Two JPEG XL projects ship their crash reproducers, and both were already on
disk under `deps/`:

- `deps/libjxl/testdata/oss-fuzz` -- 44 ClusterFuzz testcases against
  `djxl_fuzzer`, already minimised.
- `deps/jxl-oxide/crates/jxl-oxide-tests/tests/fuzz_findings` -- 63 regression
  findings, each *named for the bug it caught*: `dequant_matrix_band`,
  `hf_varblock_across_group`, `ec_upsampling`, `icc_parse_oob`,
  `hybrid_integer_bits`, and so on. That naming is a map of where a JPEG XL
  decoder actually breaks.

**All 115 pass, including our own eight.** The check is not vacuous: 93 of the
106 external files get far enough to parse a header and 11 decode completely,
so they are reaching real frame-decoding and error-handling code rather than
bouncing off the signature check.

They are referenced from `deps/`, not copied in -- `get-deps` already fetches
both repos. `bun cmd/fuzz.ts -check` replays the lot in seconds as a
regression gate, and the first fuzz run now seeds from them as well, which
matters more than the check: each is a minimised input that already broke a
decoder, so they are far better mutation starting points than anything cjxl
emits.

Also looked at, and worth recording so nobody repeats the search:
`libjxl/jxl-rs` and `imazen/zenjxl-decoder` keep no checked-in crash
artifacts (both use ClusterFuzzLite, whose corpora live server-side). jxl-rs
does ship the 38 official conformance images under
`jxl/resources/test/conformance_test_images`, which is a better feature corpus
than ours in places -- but not for the PQ/HLG gap: 21 declare sRGB, 2 declare
709, one a gamma curve, and the remaining 14 carry an ICC profile instead.
`tf_pq` and `tf_hlg` stay dark.

### Fuzzing, and the first crash it found
`cmd/tests.ts` only ever feeds the decoder *valid* files, and a valid file
takes no error path: `jxl_errorf`, which every `JXL_ERR` in the decoder
funnels into, does not execute once across all 1245 corpus files. Everything
the decoder does when the bytes lie to it was unverified.

`bun cmd/fuzz.ts` is libFuzzer + ASan over `test/fuzz_target.c`, modelled on
`../heicdec`'s. The target opens the input, reads info and the ICC profile,
then renders up to four frames in two formats. It installs a budgeted
allocator (512 MB live per input): a crafted size header can declare an
enormous canvas, and the decoder has no pixel limit of its own, so bounding
allocation makes those inputs fail through the library's own
allocation-failure paths -- more error handling under test -- instead of
tripping libFuzzer's RSS limit and stopping the run. The corpus seeds from the
1245 real files, so mutation starts from valid codestreams.

It found a crash within minutes, and the same one eight times:

    jxl_image_metadata_free   headers.c:387
    jxl_doc_close             doc.c:52
    jxl_doc_open              doc.c:44        <- the *failure* path

`image_metadata_read` assigned `meta->num_extra` straight from the bitstream
and only allocated `ec_info` afterwards. Both early returns in between -- the
"too many extra channels" rejection and the calloc failure -- left num_extra
non-zero with ec_info still NULL, and `jxl_doc_open`'s cleanup calls
`jxl_doc_close`, which walks num_extra entries of that null array. A read of
address 0x18, the offset of `name` in the first entry.

The count is now published only once the array behind it exists, and the free
refuses to trust num_extra on its own, since its caller sees metadata
abandoned at whatever point parsing gave up. All eight artifacts replay clean;
they are kept in `fuzz/crashes/` (tracked) as regression seeds. 1245/1245 still
ok, ASan clean.

Worth noting what this says about the corpus: a null-deref reachable from
`jxl_doc_open` on a 62-byte input survived 1245 conformance files and every
ASan run over them, because none of them is malformed.

### Fuzz slow-unit: ICC stream without a preamble check
libFuzzer reported `slow-unit-d9a5dc9ea912...` (39 bytes). Under MSVC -O2 it
spent ~2.4 s failing with `icc: bad ANS final state`; under the ASan fuzzer
it ran past the 20 s slow-unit threshold and hung a single-input replay.

Cause: `read_icc_stream` allocated and entropy-decoded the full claimed
`enc_size` (up to 256 MiB) before looking at the two varints that declare
`output_size` / `commands_size`. A crafted stream with LZ77 can expand a
handful of input bits into millions of symbols; the final ANS-state check
only runs after that walk finishes.

Fix matches libjxl's `CheckPreamble` and jxl-oxide's quick validity check:
decode at most 18 preamble bytes, reject when
`output_size + 65536 < enc_size` (or the commands range is nonsense), then
decode the rest. A secondary libjxl-style expansion bound
(`decoded_bytes > 256 * bits_consumed`) aborts LZ77 bombs that still pass
the size relationship. Also call `jxl_dec_begin` on the ICC decoder (was
missing; prefix-coded ICC hid it).

After: the unit rejects in 0 ms under ASan with
`icc: encoded profile far larger than output`. 20/20 sample `v_icc` files
and three oracle compares (flower / 358colors / hdr_room) still ok; all 121
`-check` reproducers clean.

### Non-sRGB primaries, finally exercised -- and correct
Acting on what the coverage run below reported. The obstacle was never the
decoder: it was that every corpus source is a PAM, which carries no colour
information, so cjxl tags everything sRGB. `v_icc` did not help because
ProPhoto is *too* wide -- cjxl embeds it verbatim rather than matching an enum,
and on that want_icc path `doc.c` deliberately resets primaries to sRGB to
match libjxl's CMS-less fallback.

The fix is to pick profiles narrow enough for cjxl to enumerate. DisplayP3-v4
lands as `Primaries: P3`, Rec2020-v4 as `Primaries: Rec.2100` with
`Transfer function: 709`, which between them put the decoder through
`jxl_opsin_matrix_for`'s non-sRGB branch and `tf_bt709`. Two presets, `v_p3`
and `v_2020`, 66 sources each -- the seven grayscale ones reject an RGB
profile, exactly as they do for `v_icc`, and the skip report now says so.

`color.c` goes from 30.3% to 66.9% of regions and 35.9% to 80.9% of lines;
uncovered functions across the decoder drop from 21 to 15. All 132 files match
`djxl` at max 1, so the Bradford-adapted matrix was right all along -- it had
simply never run.

`tf_pq` and `tf_hlg` are still dark and stay that way for now. They need a
*lossy* frame declaring PQ or HLG: `jxl_linear_to_tf` is only reached on the
XYB path, so testdata's `pq_gradient.jxl` does not do it (grayscale lossless,
samples already in the target space). Compact-ICC-Profiles has no PQ or HLG
profile, and this cjxl cannot read PNG at all -- libpng is deliberately not
built -- so the tagged HDR sources in testdata are out of reach too.

Worth recording for whoever picks this up: `Rec2020-g24-v4.icc` reaches the
`tf_have_gamma` branch and passes, but runs hotter than the rest of the corpus
(max 0-3 over 14 sources against max 1 for sRGB), so a preset for it may sit
on the peak threshold rather than under it.

### Measuring the untested paths instead of guessing at them
Every decoder bug in this run -- the noise seed, the loop-filter edge, missing
upsampling, spot colour -- lived in a path nothing in the corpus exercised, and
each was found by guessing where such paths were. `bun cmd/coverage.ts` builds
a clang source-coverage variant (`build.ts cov`, `-O0` so inlining cannot fold
one function's lines into another's), decodes the corpus under it, and reports
per-file line coverage plus every function that never ran.

Over all 1113 files: **83.8% of lines, 91.0% of functions, 21 functions never
executed.** The full list is in the tool's output; the one that matters:

**`color.c` is 30.3% covered, and the entire non-sRGB colour path is dark** --
`get_primaries`, `get_white_point`, `primaries_to_xyz`, `adapt_to_xyz_d50`,
`mat3_inv`, `tf_pq`, `tf_hlg`, `tf_bt709`. The status table above claimed
non-sRGB primaries were done and Bradford-adapted. The code is there; nothing
runs it. Every corpus file declares `Primaries: sRGB` -- including
`P3-sRGB-color-bars`, `R2020-sRGB-red` and `phu1or_alfann24_2020_g1`, whose
names describe their *content*, not their declared encoding. They are built
from PAM, which carries no colour information, so cjxl tags them sRGB. The
`v_icc` preset does not help either: on the want_icc path `doc.c` deliberately
forces primaries back to sRGB, matching libjxl's CMS-less fallback. So the
claim has been resting on nothing, and the table now says so.

Other unexercised paths worth naming: `read_dct_params` and `read_fixed` in
`vardct.c` (custom dequant matrices), `preview_header_read` and `read_customxy`
in `headers.c`, `pred_nee` and `props_get_extra` in `modular.c`.

Two things the tool got wrong at first and no longer does: it filed the test
harness under decoder code, because it took "everything after the first
`/src/`" as the project-relative path and this checkout lives under a path that
itself contains `/src/`; and it listed a header's static inlines once per
translation unit, so one unused inline read as sixteen findings.

### EXIF orientation: untested, and correct
The first path this run that turned out fine. `unapply_orientation` had never
been exercised: nothing in libjxl's testdata carries a non-default
orientation, and the corpus is built from PAM, which has nowhere to put one.

cjxl has no orientation flag, but it will take a raw Exif blob via
`-x exif=<file>`, and libjxl reads it with `IsExif` + `FindExifTagPosition`
(`lib/jxl/base/exif.h`) -- which wants the bare little-endian TIFF, not the
4-byte-prefixed payload a JXL Exif *box* carries (that form is rejected). A
26-byte blob holding nothing but tag 274 is enough, and `exifOrientationBlob`
generates one per value.

All eight match `djxl` at max 1, transposes included -- and they are genuinely
being applied by both sides, not ignored by both: 510x532 comes out 532x510
for orientations 5 through 8. Orientations 6 and 8 share those dimensions and
differ only in pixel order, so the comparison would catch them being swapped.

One preset rather than eight: `orientationFor` spreads the values across the
sources by a hash of the filename, so `v_orient` reaches every arm of the
switch (10 sources at 1, 6-13 at each of the rest) for 73 files instead of
584. Stable per name, so a file keeps its orientation as the source set moves.

### The corpus stopped hiding what it could not encode
`corpusFiles` did `if (!runCjxl(...)) continue;`, so a source cjxl refused
vanished from the corpus with no signal at all -- the same silent-coverage-loss
shape as the basename collision below. It now collects cjxl's own reason for
each failure and prints them. Nine, immediately:

- **Seven grayscale sources fail `v_icc`** (`JxlEncoderSetICCProfile() failed`)
  -- an RGB profile cannot be attached to a gray image, so that preset has
  been covering 66 sources, not 73, for as long as it has existed. Not worth
  working around: the only gray profile in Compact-ICC-Profiles is sGrey, and
  cjxl reduces it to the enumerated Grayscale/D65/sRGB fields, so it never
  takes the want_icc path the preset exists to exercise.
- **`flower_small.cmyk.jpg`** -- this cjxl build cannot read a CMYK JPEG at
  all ("Getting pixel data failed", with or without
  `--allow_jpeg_reconstruction 0` or `--lossless_jpeg=0`), so there is no CMYK
  coverage to be had from it.
- **`flower.png.im_q85_rgb_subsample_blue.jpg`** -- its encoder rejects it.

All three are libjxl-side limits rather than ours. The point is not that they
are fixable; it is that the corpus is now 1040 files *and says so* when it
would otherwise have been more.

### Spot colour is refused, not guessed at
`headers.c` parses the four spot-colour floats and nothing consumed them, so a
file with a spot channel would have decoded with the colour silently unmixed
-- the same shape as the upsampling bug. libjxl mixes it after the colour
transform (`stage_spot.cc`), and the whole operation is

    mix = spot[3] * s[x];   p[c][x] = mix * spot[c] + (1 - mix) * p[c][x]

for the three colour channels. Ten lines, deliberately not written: nothing in
libjxl's testdata carries a spot channel and cjxl cannot emit one, so it would
be untested code that merely looks handled -- which is precisely what the two
entries below were. `jxl_frame_decode` refuses such a frame instead. Every
other extra-channel type (depth, selection mask, CFA, thermal, black) is
carried through as a plane, which is what libjxl does with it too; only
kSpotColor gets a compositing stage there.

### Upsampling was missing entirely, and failed silently
`cjxl --resampling=2|4|8` codes the frame at 1/2, 1/4 or 1/8 resolution and
leaves the decoder to upsample. We never did. `CustomTransformData` was parsed,
weights and all (`headers.c`), and `fh->upsampling` was used to size extra
channels -- but no filter existed, so the frame stayed at its coded size.
`walk_frames` then saw `tmp.w != doc->size.width`, concluded the frame was a
crop, and blended the half-size image into the corner of a blank full-size
canvas. Output was the right dimensions, exit code 0, and **max 255, rms 168,
mean 150** -- three quarters blank. Silently wrong, which is the worst way to
be wrong.

`src/upsample.c` implements it: each input sample expands to an NxN block, and
each output sample is a 5x5 weighted sum of the input neighbourhood using a
different set of 25 weights per position in the block, clamped to the min and
max of that neighbourhood (which is what keeps it from ringing at edges). The
codestream stores only one quadrant of the weight set and only its upper
triangle, since the kernel is symmetric under both reflections and under
transposition; `build_kernel` expands it. The stage runs between splines and
noise, where libjxl's pipeline puts it, so noise is synthesised at full
resolution.

2x, 4x and 8x all land at max 1 against `djxl`, alpha included. Two presets
lock it down: `v_rs2` and `v_rs4`. Both are needed -- at 2x the weight table
is a single quadrant (H=1), so the quadrant mirroring only gets exercised from
4x up. cjxl downsamples the input itself, so neither preset inflates the
corpus.

Not implemented: an extra channel whose upsampling factor differs from the
colour channels'. libjxl handles it with a separate, earlier pass
(`!late_ec_upsample`), and our extra-channel plane sizing is wrong for it, so
`jxl_frame_decode` refuses the frame instead of misplacing the channel.
`--resampling=1 --ec_resampling=2` is the way to produce one.

1040/1040 ok, 0 failed. ASan clean.

### Noise was seeded one frame too early, and untested
Two problems, the second of which hid the first.

**No coverage.** `PROGRESS.md` claimed noise "reproduces approximately (max 5,
mean 0.47 on a photon-noise file)" and called it uninvestigated -- but nothing
exercised it: testdata ships no noisy image and no preset asked for one, so
that figure came from an ad-hoc file and no regression could have been caught.
`cjxl --photon_noise_iso=3200` sets `JXL_FF_NOISE`, so a `v_noise` preset costs
one line. It failed 47 of 73 immediately, peaking at 55 counts -- an order of
magnitude worse than the claim.

**The bug.** `walk_frames` counted `visible_frames` / `invisible_frames` after
rendering each frame. libjxl advances them in `InitFrame`, *before* decoding
(`dec_frame.cc`), so the first visible frame synthesises its noise with
`visible_frame_index` already 1. Every single-frame image was therefore seeded
0 where libjxl seeds `1 << 32`.

Everything downstream of the seed was already right, which is exactly why it
was hard to see: the XorShift128+ state init, `Fill`, `BitsToFloat`, the 5x5
high-pass and the 1/128-vs-127/128 channel mix all match libjxl line for line.
So the noise had the correct distribution and no relation to libjxl's. On a
flat 2048x2048 gray image the two fields agreed on standard deviation to 0.3%
(4.131 vs 4.145), agreed on the 5x5 autocorrelation to three decimals, agreed
on the 0.98 cross-channel correlation -- and correlated with each other at
-0.0025, at every spatial shift. Chasing the magnitude would never have found
it; only asking what the field's *statistics* said, versus its *values*, did.
Advancing the counters before the decode takes the correlation to 0.9928, the
remainder being ordinary float rounding.

`v_noise` now passes 73/73, peak 1, and the corpus is `1040/1040 ok, 0 failed`.
ASan clean.

### Three testdata images were never being tested
`sourceImages()` named each converted `.pam` after the source PNG's basename
alone, but testdata ships three names in two directories:
`external/wesaturate/500px/` and `.../64px/` hold *different* images called
`cvo9xd_keong_macan_srgb8.png`, `tmshre_riaphotographs_srgb8.png` and
`u76c0g_bliznaca_srgb8.png`. Both copies collapsed onto one `.pam`, so the
64px image was never converted and the 500px one was enumerated twice per
preset -- 821 paths, 788 distinct. That is why the failure list used to print
each of those files twice.

A colliding basename is now qualified with its parent directory
(`64px_u76c0g_bliznaca_srgb8.pam`); unique names keep the short form, so an
existing corpus is not regenerated wholesale. The corpus is still 821 files
but all 821 are distinct, and the 33 that were shadowed are real coverage:
15 byte-exact, 18 within one count. All pass.

Worth noting the 64px images are 64x64 -- a multiple of 8, so they would have
been the control that made the loop-filter edge bug obvious. Being silently
dropped, they weren't.

### The loop filters ran over the block padding, not the image
Every VarDCT file whose width or height is not a multiple of 8 had a wrong
last column and last row. `decode.c` called `jxl_apply_gabor` and
`jxl_apply_epf` with `vd.pw x vd.ph` -- the size rounded up to whole 8x8
blocks -- so on a 500-wide image the filters treated x=500..503, the partial
block's padding, as image content. At x=499 gaborish read a padding sample as
its east neighbour where libjxl mirrors: its render pipeline allocates and
mirrors at `frame_dimensions_.xsize_upsampled`, the real size
(`render_pipeline/simple_render_pipeline.cc`). Passing `color_w, color_h` with
the stride still `vd.pw` is the whole fix.

Found by asking where the outliers actually were rather than how big they
were. On `u76c0g_bliznaca_srgb8.v_icc` (500x500), 76 of the 80 samples off by
more than one sat in column 499; on `cvo9xd_keong_macan_srgb8.v_icc`, 61 of
112 sat in row 499. The control was `vgqcws_vin_srgb8` at 64x64 -- a multiple
of 8 -- with zero outliers, and `flower_small.rgb` at 510x532 put 115 in
column 509 and 46 in row 531.

The corpus had pointed at the `v_icc` preset, which was a red herring: `v_icc`
differs from `v_d1` only by an embedded ProPhoto profile, and on the want_icc
path `doc.c` falls back to linear output, where the same float discrepancy
maps to a bigger integer step. It was the most sensitive detector of the bug,
not the cause -- `v_d1` on the same image had 109 of 110 outliers in the same
column, quietly under the old tolerance.

Peak error over the whole corpus drops from 10 to 1: `821/821 ok, 0 failed`,
from 758/821. ASan clean.

### Splitting the MA node so a big tree fits in cache
`ma_get_leaf` is **72% of a lossy-Modular decode** -- by far the hottest
function left. The cost is not arithmetic: `flower_alpha.lm_d1` has a
1901-node tree, and at 28 bytes per node that is 53KB walked as a chain of
dependent loads, so it misses L1 at nearly every level. Only `property`,
`value`, `left` and `right` are read during a walk; `cluster`, `predictor`,
`offset` and `multiplier` are read once, at the leaf. Splitting those four out
into a separate `jxl_ma_leaf` array leaves a 16-byte node -- four to a cache
line -- and since the node array is breadth-first, the decision nodes a walk
actually passes through sit in its first half.

Measured interleaved A/B, 5 runs each, two passes, ours (libjxl column flat
throughout, so this is not machine drift):

| file | tree | before | after |
|---|---|---|---|
| `flower_alpha.lm_d1` | 1901 nodes, 53KB | 1166ms, 4.11x | 1096ms, 3.93x |
| `flower.lm_d1` | large | 593ms, 3.71x | 569ms, 3.60x |
| `flower_alpha.m_e9` | <=1175 nodes | 1207ms, 1.83x | 1169ms, 1.78x |
| `flower_alpha.m_e3` | 67 nodes, 1.9KB | 819ms, 2.23x | 816ms, 2.22x |
| corpus total | | 2.73x | 2.71x |

The last row of the table is the point: a 67-node tree is 1.9KB and was
already L1-resident, so halving the node does nothing for it. That is what the
cache explanation predicts and what a "fewer instructions" explanation does
not, and it is the reason to trust the other rows. Corpus-wide the effect is
small (~0.8%) because large-tree files are a minority; `ma_get_leaf` fell from
72.4% to 69.1% self on `flower_alpha.lm_d1`, 11025 to 9582 samples.

### One child index instead of two: 16 bytes -> 12
The rebuild feeds its FIFO with strictly decreasing indices and pops two per
decision node, so a node's two children are **always** neighbours, right
second. That is structural, and measuring it agreed: `right == left + 1` on
3665 of 3665 decision nodes across 120 corpus files. So only the left index is
stored and the walk derives the right one as `child + 1`, which also makes the
step branchless (`child + (v <= value)`). `jxl_ma_config_read` rejects a tree
where the invariant does not hold rather than trusting it silently.

Interleaved A/B, 5 runs, two passes, libjxl column flat throughout:

| file | 16-byte | 12-byte |
|---|---|---|
| `flower_alpha.lm_d1` | 1157ms | 1130ms |
| `flower.lm_d1` | 601ms | 586ms |
| `flower_alpha.m_e9` | 1249ms | 1208ms |
| `flower_alpha.m_e3` (control) | 852ms | 847ms |
| total of the five | 4549ms | 4454ms (-2.1%) |

### Two things tried on the MA walk that did not work
Both were measured interleaved A/B, 5 runs, two passes, and both were
reverted. The walk as it stands looks like a local optimum.

**Three levels per entry, instead of two.** The obvious follow-on: if one load
per two levels beat one per level, one per three should be better again. It is
**6% slower** (2.20x, 2.22x against 2.08x, 2.09x on the five-file set). Eager
evaluation is what makes the flattening pay, and it does not scale: covering
three levels needs 7 tests to advance 3 levels (2.33 per level) where two
levels need 3 to advance 2 (1.5 per level), and only 3 of those 7 are ever on
the taken path. Enough wasted evaluation to turn the loop from latency-bound
into throughput-bound. Two levels balances the two effects; do not "finish the
job" by going wider.

**Padding the entry from 28 to 32 bytes.** At 28 bytes an entry straddles a
64-byte cache line about 44% of the time, which looks like an easy fix. It is
a wash: `flower.lm_d1` and `splines.lm_d1` gain ~5%, `m_e9` and `m_e3` lose
~2-3%, netting to nothing (2.08x, 2.07x against 2.06x, 2.07x). Not worth 14%
more memory for no consistent direction.

### Reading all three tests up front, not two of them in sequence
Flattening halved the *loads*, but the chain that was left ran
`eval -> select -> eval -> load`: picking the second test only after the first
had decided made the second property read depend on the first result, so two
L1 loads that could have issued together were serialised.

Both candidate tests are already in the entry, so read all three properties up
front and select afterwards. The three loads are independent and issue
together; the chain per entry becomes one property read plus the node load.
Evaluating the not-taken branch's property is safe -- `props_get_extra`
bounds-checks and returns 0 for anything out of range -- and cheap, because
almost every property is a `cache[]` hit.

This is worth more than the flattening it builds on. Interleaved A/B, 5 runs,
two passes; absolute times drifted between passes here, so read the ratio
column, which is measured against libjxl in the same process:

| file | select-then-read | read-then-select |
|---|---|---|
| `flower_alpha.lm_d1` | 3.35x, 3.33x | 2.67x, 2.67x |
| `flower.lm_d1` | 3.30x, 3.20x | 2.53x, 2.61x |
| `splines.lm_d1` | 4.71x, 4.87x | 3.83x, 3.80x |
| `flower_alpha.m_e9` | 1.59x, 1.55x | 1.42x, 1.41x |
| five-file total | 2.44x, 2.40x | 2.08x, 2.11x (-13.6%) |
| corpus total | 2.54x | **2.33x** |

`ma_get_leaf` drops to 5627 samples and 57.4% self, from 8225 and 65.7%.
The lesson generalises: in this walk the binding constraint has been the
*length of the dependency chain* every time, not the instruction count and not
the footprint.

### Two tree levels per entry: the walk's chain, halved
The two shrinks above made the chain *narrower*. This one makes it *shorter*,
and it is worth more than both together. Average leaf depth is 16.7 (max 31)
on `flower_alpha.lm_d1`, 10.9 on `flower.lm_d1`, 5.1 on the small `m_e3`
trees, so the worst file serialised ~17 dependent loads per sample.

Each entry now holds two levels: its own test plus the test at whichever child
that first test selects. The four grandchildren sit contiguously at
`child + 0..3` as LL, LR, RL, RR, so the second level picks
`child + 2*o0 + o1` and one load advances two levels. A leaf carries its
payload inline instead of pointing into a side array, which also removes the
last indirection of every walk. A child that is a leaf has no test to
contribute: its slot gets property 0 (the channel index -- always defined,
always cheap) with a split of `INT32_MAX`, so the comparison is
unconditionally false and both of its grandchild slots hold that same leaf.

Interleaved A/B, 5 runs, two passes, libjxl column flat throughout:

| file | one level | two levels |
|---|---|---|
| `flower_alpha.lm_d1` | 1126ms, 3.90x | 991ms, 3.40x |
| `flower_alpha.m_e9` | 1203ms, 1.72x | 1099ms, 1.55x |
| `flower.lm_d1` | 581ms, 3.54x | 549ms, 3.26x |
| `splines.lm_d1` | 666ms, 5.31x | 637ms, 4.92x |
| `flower_alpha.m_e3` | 854ms, 2.21x | 821ms, 2.12x |
| total of the five | 4430ms | 4097ms (-7.5%) |
| corpus total | 2.71x | **2.54x** |

`ma_get_leaf` is 8225 samples, from 9374 before this change and 11025 at the
start of the three. Unlike the two shrinks, this one also helps the 67-node
`m_e3` trees, which is the expected signature of a load-*count* win rather
than a footprint one.

### Correction: node size was not the mechanism
The two entries below explain their gains as cache-footprint effects. A later
experiment says that is wrong, so do not reason from it. Padding the 12-byte
node back out to 20 with a field nothing ever reads -- pure footprint, no
extra loads, no extra work -- costs **nothing measurable** (3726/3760ms padded
against 3770/3758ms unpadded over four alternating runs). At these sizes the
array footprint is simply not the binding constraint.

The gains were real and repeatable, but they came from the fields that were
*removed being fields the walk actually loaded* -- `right` every step, and the
leaf payload riding along in the same access -- not from the array getting
smaller. That is also why the flattening above pays so much better: it attacks
the number of dependent loads, which is what actually binds. When optimizing
this walk, count loads, not bytes.

### MA tree walk: a leaf is now always a leaf (not a speedup)
`ma_get_leaf` carried a step counter that `break`s out of the walk once it
exceeds the node count, which returns a **decision** node to the caller --
which then reads `cluster`, `multiplier` and `predictor` off a node that has
none, decoding garbage instead of failing. The termination condition belongs
at parse time: the rebuild in `jxl_ma_config_read` fills each node from a
queue holding only indices greater than that node's, so children always point
forwards and every walk strictly increases the index. That invariant is now
checked once, after the rebuild, and a tree violating it is rejected. The walk
itself lost the guard, the `property == 0 / == 1` special cases (`props_compute`
writes both into `cache[0..1]` with the rest) and the `props_get` wrapper.

This was attempted as an optimization and **is not one**. Interleaved A/B over
the three heaviest Modular files, 7 runs each: 1086/1093ms with the change,
1090/1098ms without -- inside the run-to-run spread of either version alone,
and the per-file ratios against libjxl (the in-process control) are flat. MSVC
was already hoisting the two static-property tests and the guard increment out
of the loop. Keep the change for the correctness and the simpler walk; do not
expect time back, and do not re-profile this loop hoping for it.

### EPF and spline hot loops
See **Performance** above: three loops were repeating per-channel work that
does not depend on the channel, and `epf_pass` was calling `jxl_mirror` 720
times per sample. 3.22x -> 2.64x over the corpus, bit-identical output.

### YCbCr, ICC, and lazy dequant matrices
- JPEG-transcoded files (YCbCr frames) decode, including every chroma
  subsampling mode. The subtleties: the block grid rounds up to a whole
  number of subsampled blocks, so LF group rects are measured in blocks, not
  pixels; a subsampled channel lives in the top-left corner of each plane, so
  the per-group coefficient and LF-quant *views* start at the shifted block
  origin (getting this wrong decodes plausibly but wrongly, mean 4/255);
  chroma-from-luma is skipped entirely when anything is subsampled.
- `want_icc` images output **linear sRGB**. Recovering the real primaries and
  transfer curve from the profile is colorimetrically right but is not what
  libjxl does — without a CMS it falls back to linear sRGB and hands the
  profile to the caller. Matching libjxl took eight test profiles from
  max diff 74-169 to max 1.
- Grayscale XYB leaves three identical planes; dropping two is required or
  the extra-channel plane indices are off by two and alpha reads luma.
- Dequant matrices are built on demand. Materializing all 17 slots (including
  256x256) cost 8ms on files libjxl decodes in 0.2ms.

### VarDCT + multi-frame
- Frame iteration now decodes non-displayed frames (LF, reference-only) for
  their side effects and returns the requested *displayed* frame. LF frames
  (progressive DC) feed the next frame's LF image directly, skipping CfL and
  adaptive smoothing.
- Bug found: `jxl_read_toc` never called `jxl_dec_begin` after parsing the
  permutation decoder, so every permuted TOC (which is what `--progressive`
  produces) decoded to garbage offsets.
- Lossy Modular stores XYB as `(Y, X, B)` integers that must be scaled by the
  LF dequant weights (`m_*_lf / 128`), with `B += Y` first — not as [0,1]
  samples.

### VarDCT core
- Ported quantizer, dequant matrices (all 7 encoding modes incl. raw Modular
  matrices), HF block contexts, coefficient orders, HF coefficient decoding,
  per-varblock dequant, chroma-from-luma, and all 27 inverse transforms.
- The `natural order` generator keeps libjxl's `x < lbw && y < lbw` quirk
  (`lbw` twice, not `lbh`) — "fixing" it breaks large transforms.
- libjxl's sRGB encode is a rational-polynomial approximation, not `powf`;
  `color.c` ports it so the 8-bit output rounds the same way.

### Modular
- Byte-exact against `djxl` for lossless at effort 1/3/7/9, single- and
  multi-group, grayscale/RGB/RGBA, 8- and 16-bit, and `--responsive=1`.
- Two bugs worth remembering: the ANS end-of-stream signature is `0x130000`
  (not `0x13000`), and MA tree leaves store an *already clustered* index, so
  reading them must bypass the context→cluster map.

### Scaffolding
- djvudec-style layout: one internal header, `cmd/*.ts` build/test scripts,
  `dist/` amalgamation, MSVC + clang builds, ASan harness.
- The corpus is generated: `cmd/png.ts` decodes libjxl's testdata PNGs in
  TypeScript (libpng is deliberately not built into the oracle), `cmd/corpus.ts`
  encodes them with `cjxl` across 10 presets.
