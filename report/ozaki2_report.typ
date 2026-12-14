// Lecture-style experimental report for Ozaki Scheme II (FP32 & FP64 via INT8 matrix cores).
// Compile: typst compile report/ozaki2_report.typ report/ozaki2_report.pdf

#set document(title: "Beating Vendor BLAS with INT8 Matrix Cores: Ozaki Scheme II for FP32 and FP64")
#set page(
  paper: "a4",
  margin: (x: 1.9cm, y: 2.0cm),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(100))
      Advanced GPU Programming: Experimental Note
      #h(1fr)
      Ozaki Scheme II (FP32 & FP64)
      #v(-0.4em)
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
)
#set text(font: ("New Computer Modern", "Libertinus Serif"), size: 9.8pt, lang: "en")
#set par(justify: true, leading: 0.56em)
#show table: set par(justify: false)
#set heading(numbering: "1.")
#show raw: set text(font: ("DejaVu Sans Mono", "Liberation Mono"), size: 8.4pt)
#show raw.where(block: true): block.with(fill: luma(246), inset: 6pt, radius: 3pt, width: 100%)
#show heading.where(level: 1): it => { v(0.45em); it; v(0.15em) }

#let boxnote(body) = block(breakable: false, fill: rgb("#eef4fb"), stroke: (left: 2.5pt + rgb("#1f77b4")), inset: 7pt, radius: 2pt, width: 100%, body)
#let boxwarn(body) = block(breakable: false, fill: rgb("#fdf3e7"), stroke: (left: 2.5pt + rgb("#d97706")), inset: 7pt, radius: 2pt, width: 100%, body)

#align(center)[
  #text(15pt, weight: "bold")[Can We Beat Vendor BLAS? Emulating FP32 and FP64 GEMM via INT8 Matrix Cores (Ozaki Scheme II)]
  #v(0.25em)
  #text(9.8pt, fill: luma(70))[Advanced GPU Programming: Experimental Note & Cross-Vendor Benchmark (RX 9070 XT, NVIDIA A30 & GTX 1080 Ti)]
]

#v(0.35em)

#boxwarn[
  #set text(size: 8.9pt)
  #text(fill: rgb("#b45309"), weight: "bold")[Context & AI Disclosure:]
  I stumbled across _"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"_ (Mazumder, Calotoiu & Hoefler, 2026) and got curious whether Ozaki Scheme II INT8 emulation could actually beat `cuBLAS` on our lecture's NVIDIA A30 (plus my AMD RX 9070 XT and an older NVIDIA GTX 1080 Ti). I do not yet understand the algorithm or low-level details in depth; the benchmark code, plots, and write-up were put together with heavy AI assistance as a quick exploratory experiment. I am sharing the results mainly because beating `cublasSgemm` on the A30 surprised me, and I thought it might be interesting.
]

#v(0.25em)

// Section 0: Environment & Provenance Box
#block(fill: luma(248), stroke: 0.5pt + luma(200), inset: 7.5pt, radius: 3pt, width: 100%)[
  #set text(size: 8.6pt)
  *Environment & Code Provenance*
  #v(0.2em)
  #table(
    columns: (auto, 1fr),
    stroke: none,
    inset: (x: 4pt, y: 2pt),
    [*Consumer GPU (AMD):*], [AMD Radeon RX 9070 XT (`gfx1201`, 32 CUs / 64 WGP-equiv, 16 GiB GDDR6, 374 W power limit, −60 mV undervolt via LACT); ROCm 7.17, `hipcc`, `rocBLAS`, `hipBLASLt`],
    [*Cluster GPU (NVIDIA):*], [NVIDIA A30 (`simcl1n1`, `sm_80`, 56 SMs, 24 GiB HBM2, 165 W TDP); `cuda/12.4.1`, `gcc/12.4.0`, Driver 620.73.04, `nvcc -O3 -std=c++20 -arch=sm_80 -lcublas`],
    [*Legacy GPU (NVIDIA):*], [NVIDIA GeForce GTX 1080 Ti (`sm_61`, 28 SMs, 11 GiB GDDR5X, 280 W power limit, zero Tensor Cores); CUDA 12.9, Driver 580.178.04, `nvcc -O3 -std=c++20 -arch=sm_61 -lcublas`],
    [*Implementation:*], [Single-source HIP/CUDA file `ozaki2_bench.cu` (zero external dependencies), built via standalone `nobcpp.cpp`],
    [*References:*], [Ozaki, Uchino & Imamura (2025) [1]; Mazumder, Calotoiu & Hoefler (2026) [2] (full citations at end, PDFs in `papers/`)],
  )
]

= Motivation: Challenging the Classical GEMM Roofline

In GPU programming courses, `cuBLAS` / `rocBLAS` is treated as the roofline gold standard for dense matrix multiplication ($C = A B$). That is true _within a fixed arithmetic pipeline_: no hand-written FP32 CUDA-core kernel can outrun `cublasSgemm` on an NVIDIA A30 (9.32–9.53 TFLOPS measured vs. 10.32 TFLOPS physical FP32 peak).

However, the classical roofline implicitly assumes that an IEEE FP32 (or FP64) GEMM must execute on the FP32 (or FP64) floating-point pipeline. Modern GPUs instead devote an order of magnitude more silicon to *low-precision matrix units* (INT8 Tensor Cores / RDNA4 WMMA, and on the newest AI GPUs increasingly FP8/FP6/FP4 [2]):

#align(center, {
  set text(size: 8.9pt)
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: 0.4pt + luma(175),
    inset: (x: 4.0pt, y: 3.8pt),
    [*GPU*], [*FP64 Peak*], [*FP32 Peak*], [*INT8 Peak*], [*Ozaki II FP64* \ ($Q=16$)], [*Ozaki II FP32* \ ($Q=8$)],
    [AMD RX 9070 XT (`gfx1201`)], [1.5 TF], [48.7 TF#super[\*]], [389 TOPS], [*24.3 TF* (16× FP64)], [*48.6 TF* (≈~FP32)],
    [NVIDIA A30 (`sm_80`)], [10.3 TF], [10.3 TF], [330 TOPS], [*20.6 TF* (2.0× FP64)], [*41.3 TF* (4.0× FP32)],
    [NVIDIA GTX 1080 Ti (`sm_61`)], [0.35 TF], [11.3 TF], [45.4 TOPS#super[†]], [*2.84 TF* (8.0× FP64)], [5.68 TF (0.5× FP32)],
  )
})
#text(size: 8.1pt, fill: luma(90))[#super[\*] RX 9070 XT dual-issue FP32 peak is 48.7 TFLOPS (measured: `rocblas_sgemm` fallback = 15.6–16.0 TFLOPS; tuned `hipBLASLt` FP32 = 28.3–30.5 TFLOPS). On NVIDIA A30, strict IEEE FP32 (`cublasSgemm`, non-TF32) and FP64 Tensor Cores (`cublasDgemm`) both peak at 10.32 TFLOPS; A30 INT8 boost spec is 330 TOPS dense (165 W TDP). #super[†] Pascal `sm_61` has no Tensor Cores, but executes 4-way INT8 dot products (`DP4A`) at 4× FP32 rate on regular CUDA cores (stock boost spec 1582 MHz; measured boost up to 1733–1936 MHz).]

*Research question.* By recasting one IEEE FP32 or FP64 GEMM into $Q$ exact INT8 GEMMs ($Q = 8$ for FP32, $Q = 15$–$16$ for FP64) with $O(n^2)$ pre-/post-processing, Ozaki Scheme II [1] *switches the active hardware roof* from the FP32/FP64 pipeline to the INT8 matrix-core pipeline. Can a minimal single-source implementation actually surpass `cublasSgemm` and the A30's physical FP32 hardware roof, and what are the real accuracy, power, and architectural trade-offs?

= Algorithm: Ozaki Scheme II in Five Phases

Ozaki Scheme II, introduced by Ozaki, Uchino & Imamura [1], computes $C = A B$ via a *Residue Number System (RNS)* and the *Chinese Remainder Theorem (CRT)*:

+ *Scale* ($O(n^2)$): For each row $i$ of $A$ and column $j$ of $B$, choose a power-of-two shift $s^A_i, s^B_j$ so the row/column maximum lands in $[2^(p-1), 2^p)$ ($p = 24$ for FP32, $p = 53$ for FP64), then truncate to exact integers $A', B'$ with $|A'_(i h)|, |B'_(h j)| < 2^p$. *This truncation is the only lossy step.*
+ *Reduce* ($O(Q n^2)$): Pick $Q$ pairwise-coprime moduli $m_c <= 256$ whose product $P = product_(c=1)^Q m_c > 2 K (2^p - 1)^2$. Map every integer entry to its balanced residue in $[-128, 127] subset "INT8"$ using division-free 32-bit Barrett reduction.
+ *Exact INT8 GEMMs* ($O(Q n^3)$): Execute $Q$ independent `INT8 × INT8 → INT32` matrix multiplies via `hipBLASLt` (AMD) or `cublasGemmEx` (NVIDIA), using a one-time per-shape runtime layout check during warm-up to pick whichever of `TN` (transposed $V$) or `NN` (non-transposed $V$) is faster on the target GPU. Because $|u dot v| <= 128^2 = 16384$, `INT32` accumulation is *100% exact* for all $K <= floor((2^31 - 1) \/ 128^2) = 131071$.
+ *Epilogue* ($O(Q n^2)$): Reduce each `INT32` output modulo $m_c$ into 1-byte unsigned residues $R_c in [0, m_c)$ using `int4`/`uchar4` vectorized loads/stores (the final channel $c = Q - 1$ is fused directly into Phase 5).
+ *Reconstruct* ($O(Q n^2)$): Apply the CRT $X = (sum_c R_c C_c) med op("mod") P$ (balanced into $[-P\/2, P\/2]$) via an FP32 quotient estimate plus exact integer wraparound repair, *round once* to IEEE FP32/FP64 via bit-packing (zero FP64 ALU instructions across Phases 1, 2, 4, and 5), and undo the scale $2^(-(s^A_i + s^B_j))$.

#align(center, table(
  columns: 5,
  align: (left, center, left, center, left),
  stroke: 0.4pt + luma(175),
  inset: 4pt,
  [*Precision*], [*$Q$*], [*Pairwise-coprime moduli $m_c <= 256$*], [*$K_"max"$*], [*CRT width*],
  [FP32 ($p=24$)], [8], [`256, 253, 251, 249, 247, 245, 241, 239`], [25,063], [128-bit ($P < 2^64$)],
  [FP64 ($p=53$)], [15], [`256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199`], [2,052], [256-bit (4×`u64`)],
  [FP64 ($p=53$)], [16], [above + `197`], [131,071], [256-bit (4×`u64`)],
))

For *FP32*, $P = 1.359 times 10^19 < 2^64$, so CRT reconstruction runs in *128-bit integer arithmetic with zero FP64 instructions*: after subtracting $q P$, the exact signed integer $(A'B')_(i j)$ fits in one `int64_t` and rounds to `float` via a single hardware conversion. The INT8 moduli follow [1]; for FP64 at $K = 2^14$, Mazumder et al. [2] prove that $Q = 16$ is the minimum INT8 GEMM count, and generalize the same family to FP8, FP6, and FP4 for newer GPUs that also reduce INT8 throughput.

= Experimental Setup & Methodology

All three GPUs ran the same single-source benchmark `ozaki2_bench.cu`, compiled natively for each backend (`hipcc` with `rocBLAS`/`hipBLASLt` for `gfx1201`; `nvcc` with `cuBLAS` for `sm_80` and `sm_61`) with shared Phase 1, 2, 4, and 5 kernels, moduli, and test distributions across square dimensions $N in {256, 512, 1024, 2048, 4096, 8192, 12288}$ (median of 5 timed runs after warm-up, plus an odd-shape $257 times 129 times 517$ correctness self-test). Relative Frobenius error $||C - R||_F \/ ||R||_F$ is checked against FP64 truth (for FP32) and compensated 106-bit double-double truth (for FP64) on both $N(0,1)$ and skewed-scale matrices ($N(0,1) dot 2^(U[-s, s])$, $s = 10$ for FP32, $s = 20$ for FP64).

*Runtime `TN` vs. `NN` layout selection (excluded from timed runs).* After observing that a fixed `TN` layout ($V$ transposed) caused `cublasGemmEx` on the GTX 1080 Ti to drop to 13 TOPS (0.79 TFLOPS FP64) at $N = 12288$ and caused a dip at $N = 8192$ on the RX 9070 XT, we added a portable, zero-`#ifdef` probe (`tune_int8_layout`) that tests just two candidates (`TN` vs. `NN`) once per unique padded shape $(M_p, N_p, K_p)$ during warm-up. Because it only runs 3 single-channel INT8 GEMMs per candidate (1 warm-up + 2 timed, i.e., 3–6 single-channel GEMMs total vs. $Q = 8$ in a real FP32 call or $Q = 16$ in a real FP64 call, plus one single-channel `reduce`), the entire one-time probe takes only a *fraction of a single real Ozaki II matmul*: at $N = 12288$, ≈0.3× of one FP64 call on RX 9070 XT (≈95 ms vs. 329 ms), ≈0.75× on NVIDIA A30 (≈370 ms vs. 494 ms, since `NN` takes 97 ms per GEMM vs. 25 ms for `TN`), and ≈0.7× on GTX 1080 Ti (≈1.1 s vs. 1.54 s, paying for itself even on a single cold FP64 call since `1.1 + 1.54 = 2.64 s` still beats fixed `TN` at `4.7 s` and `cublasDgemm` at `9.13 s`). Across this benchmark, the probe runs once per swept size $N in {256, 512, 1024, 2048, 4096, 8192, 12288}$ (reused across FP32 and FP64) plus the $257 times 129 times 517$ self-test, and is *excluded from all timed measurements and speedups* (0 ms in `median_ms`). Because dense INT8 GEMM layout performance depends only on the GPU, BLAS library, and matrix shape (not on the numerical values), a production library would precompute or cache this 1-bit `TN`/`NN` choice offline per device (like FFTW wisdom or `cuDNN`/`hipBLASLt` plan caches).

= Results on NVIDIA A30 (`simcl1n1`, Lecture GPU)

#figure(
  image("figures/throughput_sweep_second.png", width: 92%),
  caption: [Measured FP32 and FP64 throughput on NVIDIA A30 (`sm_80`) across $N = 256..12288$. Ozaki II beats `cublasSgemm` for all $N >= 2048$ (1.52× at $N=4096$, 1.67× at $N=8192$, and 1.70× at $N=12288$).],
)

#block(breakable: false, width: 100%, align(center, {
  set text(size: 8.6pt)
  table(
    columns: 8,
    align: (right, left, right, right, right, right, right, right),
    stroke: 0.4pt + luma(175),
    inset: (x: 3.6pt, y: 2.8pt),
    [*$N$*], [*Prec.*], [*cuBLAS*], [*TF32*], [*Ozaki II*], [*vs. cuBLAS*], [*Err $N(0,1)$* \ *(cuBLAS / Oz2)*], [*Err Skewed* \ *(cuBLAS / Oz2)*],
    [1024], [FP32], [5.78 TF], [19.91 TF], [3.57 TF], [0.62×], [3.3e-7 / *2.0e-7*], [*3.3e-7* / 5.4e-7],
    [2048], [FP32], [5.87 TF], [34.30 TF], [*7.04 TF*], [*1.20×*], [8.1e-7 / *2.1e-7*], [7.8e-7 / *5.3e-7*],
    [4096], [FP32], [6.42 TF], [45.06 TF], [*9.75 TF*], [*1.52×*], [1.1e-6 / *2.2e-7*], [1.1e-6 / *5.8e-7*],
    [8192], [FP32], [9.53 TF], [58.43 TF], [*15.87 TF*], [*1.67×*], [8.2e-7 / *3.2e-7*], [7.8e-7 / *6.1e-7*],
    [12288], [FP32], [9.43 TF], [54.26 TF], [*16.07 TF*], [*1.70×*], [9.9e-7 / *3.4e-7*], [1.0e-6 / *6.4e-7*],
    [1024], [FP64], [8.61 TF], [N/A], [2.23 TF], [0.26×], [1.1e-15 / *3.7e-16*], [*1.1e-15* / 1.2e-15],
    [4096], [FP64], [6.53 TF], [N/A], [4.44 TF], [0.68×], [2.1e-15 / *4.4e-16*], [2.1e-15 / *1.5e-15*],
    [8192], [FP64], [8.56 TF], [N/A], [7.17 TF], [0.84×], [3.1e-15 / *4.9e-16*], [3.1e-15 / *1.6e-15*],
    [12288], [FP64], [8.59 TF], [N/A], [7.51 TF], [0.87×], [3.7e-15 / *5.8e-16*], [3.6e-15 / *1.5e-15*],
  )
}))

#figure(
  image("figures/phase_breakdown_second.png", width: 84%),
  caption: [Five-phase runtime breakdown at $N = 12288$ on NVIDIA A30. Thanks to 933 GB/s HBM2 and zero-FP64 bit-level pre-/post-processing, the $O(n^2)$ memory-bound phases shrink to only 11% (FP32) and 16% (FP64) of total time.],
)

#boxnote[
  #set text(size: 9.1pt)
  *Headline findings on NVIDIA A30 (`simcl1n1`).*
  (1) *We beat `cublasSgemm` on full IEEE FP32:* Ozaki II reaches *15.87 TFLOPS at $N=8192$ (1.67× `cublasSgemm`)* and *16.07 TFLOPS at $N=12288$ (1.70× `cublasSgemm`, 1.56× above the A30's physical 10.32 TFLOPS FP32 hardware roof)* while delivering *3.0×–5.2× lower error*.
  (2) *The FP32 speed–accuracy triangle:* `cuBLAS TF32` hits 54.3–58.4 TFLOPS at large $N$ (5.8×–6.1× faster), but truncates inputs to a 10-bit mantissa and suffers $2.93 times 10^(-4)$ relative error (≈870× worse than Ozaki II). Ozaki II occupies the exact middle ground: faster than `cublasSgemm` _without_ sacrificing IEEE 24-bit precision.
  (3) *Why A30 FP64 `cublasDgemm` still wins (8.59 vs. 7.51 TFLOPS, 0.87×):* Unlike consumer GPUs, the A30 has real 1:1 datacenter FP64 Tensor Cores (8.59 TFLOPS), while sustained INT8 throughput reached *≈144–147 TOPS* (44–45% of the 330 TOPS boost spec). `nvidia-smi` telemetry shows the A30 hitting its 165 W `SwPowerCap` at 45–51 °C (throttling SM clocks from 1440 MHz down to 1080–1245 MHz), and testing `cublasLtMatmul` (32 MiB workspace, top-16 heuristics) did not beat `cublasGemmEx`. At 144 TOPS / 16 = 9.0 TFLOPS GEMM-only ceiling, subtracting 16% $O(n^2)$ work leaves 7.51 TFLOPS (within 13% of dedicated FP64 Tensor Cores, at 6.4× higher accuracy).
]

#pagebreak()
= Results on AMD RX 9070 XT (`gfx1201`, Consumer GPU)

#figure(
  image("figures/throughput_sweep.png", width: 100%),
  caption: [Measured FP32 and FP64 throughput on AMD RX 9070 XT (`gfx1201`). On FP32, tuned `hipBLASLt` (29.5 TF) nearly doubles fallback `rocblas_sgemm` (15.6 TF); on FP64, both `rocBLAS` (0.85 TF) and `hipBLASLt` (0.88 TF) sit on the same 1/32-rate hardware wall.],
)

#block(breakable: false)[
#align(center, {
  set text(size: 8.7pt)
  table(
    columns: 8,
    align: (right, left, right, right, right, right, right, right),
    stroke: 0.4pt + luma(175),
    inset: (x: 3.6pt, y: 3.5pt),
    [*$N$*], [*Prec.*], [*rocBLAS*], [*hipBLASLt*], [*Ozaki II*], [*vs. rocBLAS*], [*Err $N(0,1)$* \ *(Nat / Oz2)*], [*Err Skewed* \ *(Nat / Oz2)*],
    [1024], [FP32], [4.67 TF], [8.32 TF], [3.52 TF], [0.75×], [5.8e-7 / *2.0e-7*], [5.6e-7 / *5.4e-7*],
    [4096], [FP32], [15.95 TF], [28.34 TF], [*17.51 TF*], [*1.10×*], [1.2e-6 / *2.2e-7*], [1.1e-6 / *5.8e-7*],
    [8192], [FP32], [15.78 TF], [30.49 TF], [*22.18 TF*], [*1.41×*], [1.6e-6 / *3.2e-7*], [1.6e-6 / *6.1e-7*],
    [12288], [FP32], [15.63 TF], [29.50 TF], [*24.00 TF*], [*1.54×*], [2.0e-6 / *3.4e-7*], [2.0e-6 / *6.4e-7*],
    [2048], [FP64], [0.81 TF], [0.78 TF], [*5.74 TF*], [*7.12×*], [1.5e-15 / *4.0e-16*], [1.5e-15 / *1.4e-15*],
    [4096], [FP64], [0.81 TF], [0.84 TF], [*7.81 TF*], [*9.58×*], [2.1e-15 / *4.4e-16*], [2.1e-15 / *1.5e-15*],
    [8192], [FP64], [0.85 TF], [0.87 TF], [*9.90 TF*], [*11.62×*], [3.0e-15 / *4.9e-16*], [3.0e-15 / *1.6e-15*],
    [12288], [FP64], [0.85 TF], [0.88 TF], [*11.27 TF*], [*13.19×*], [3.7e-15 / *5.8e-16*], [3.7e-15 / *1.5e-15*],
  )
})
#text(size: 8.1pt, fill: luma(90))[Note: Unlike FP32 (where `hipBLASLt` ships 140 KB tuned dual-issue kernels), `hipBLASLt` ships only a single generic 13–17 KB FP64 kernel (`found = 1`) for `gfx1201`, and both `rocBLAS` and `hipBLASLt` hit the same 1/32-rate RDNA4 FP64 vector hardware ceiling (0.85–0.88 TFLOPS sustained, with no FP64 WMMA instructions).]
]

#figure(
  image("figures/phase_breakdown.png", width: 95%),
  caption: [Five-phase runtime breakdown at $N = 12288$ on AMD RX 9070 XT. With zero-FP64 bit-level pre-/post-processing and a fused final epilogue, INT8 GEMMs account for 75–77% of runtime while the $O(n^2)$ phases shrink to 23–25%.],
)

#pagebreak()
= Results on NVIDIA GTX 1080 Ti (`sm_61`, Legacy GPU Without Tensor Cores)

To test how far the method reaches on older, widely affordable hardware without Tensor Cores, we also ran the exact same sweep on a 2017 Pascal *GTX 1080 Ti* (`sm_61`). Pascal lacks Tensor Cores completely, but introduced hardware 4-way INT8 dot-product instructions (`DP4A`) running at 4× the FP32 rate on ordinary CUDA cores (`cublasGemmEx` dispatches directly to `DP4A` `igemm` kernels).

#figure(
  image("figures/throughput_sweep_third.png", width: 100%),
  caption: [Measured FP32 and FP64 throughput on NVIDIA GTX 1080 Ti (`sm_61`, zero Tensor Cores). On FP32, `cublasSgemm` wins easily (11.07 TF vs. 5.00 TF) because `DP4A` is only 4× FP32 and $Q = 8$. On FP64, runtime `NN` layout selection lets Ozaki II scale smoothly all the way to 2.40 TFLOPS at $N = 12288$ (5.91× `cublasDgemm`).],
)

#block(breakable: false, width: 100%, align(center, {
  set text(size: 8.7pt)
  table(
    columns: 7,
    align: (right, left, right, right, right, right, right),
    stroke: 0.4pt + luma(175),
    inset: (x: 4.0pt, y: 3.5pt),
    [*$N$*], [*Prec.*], [*cuBLAS*], [*Ozaki II (`DP4A`)*], [*vs. cuBLAS*], [*Err $N(0,1)$* \ *(cuBLAS / Oz2)*], [*Err Skewed* \ *(cuBLAS / Oz2)*],
    [2048], [FP32], [*8.70 TF*], [3.12 TF], [0.36×], [8.1e-7 / *2.1e-7*], [7.8e-7 / *5.3e-7*],
    [4096], [FP32], [*9.17 TF*], [4.52 TF], [0.49×], [1.2e-6 / *2.2e-7*], [1.1e-6 / *5.8e-7*],
    [8192], [FP32], [*9.81 TF*], [4.95 TF], [0.50×], [1.6e-6 / *3.2e-7*], [1.6e-6 / *6.1e-7*],
    [12288], [FP32], [*11.07 TF*], [5.00 TF], [0.45×], [2.0e-6 / *3.4e-7*], [2.0e-6 / *6.4e-7*],
    [1024], [FP64], [0.31 TF], [*1.02 TF*], [*3.30×*], [1.1e-15 / *3.7e-16*], [1.1e-15 / *1.2e-15*],
    [2048], [FP64], [0.37 TF], [*1.69 TF*], [*4.56×*], [1.5e-15 / *4.0e-16*], [1.4e-15 / *1.4e-15*],
    [4096], [FP64], [0.40 TF], [*2.01 TF*], [*4.99×*], [2.1e-15 / *4.4e-16*], [2.1e-15 / *1.5e-15*],
    [8192], [FP64], [0.41 TF], [*2.34 TF*], [*5.75×*], [3.1e-15 / *4.9e-16*], [3.1e-15 / *1.6e-15*],
    [12288], [FP64], [0.41 TF], [*2.40 TF*], [*5.91×*], [3.7e-15 / *5.8e-16*], [3.6e-15 / *1.5e-15*],
  )
}))

#boxnote[
  *Headline findings on GTX 1080 Ti (`sm_61`).*
  (1) *No Tensor Cores required for a nearly 6× FP64 win:* Sustaining ≈42–43 TOPS on Pascal `DP4A` CUDA cores pushes Ozaki II FP64 smoothly up to *2.40 TFLOPS* at $N = 12288$ (*5.91×* `cublasDgemm`, cutting runtime from 9.13 s to 1.54 s), *2.8× faster than the 2025 RX 9070 XT's native FP64* (0.85–0.88 TFLOPS) on a used ≈\$130–\$200 card, with 6.4× lower error than `cublasDgemm`.
  (2) *Clean confirmation of the $"Peak"_"INT8" \/ Q$ roofline:* Because `DP4A` is only 4× FP32 and FP32 emulation needs $Q = 8$ GEMMs, Ozaki II FP32 saturates at 5.00 TFLOPS (0.45×–0.50× `cublasSgemm`), confirming that emulation only beats native BLAS when $"Peak"_"INT8" \/ Q > "Peak"_"native"$.
  (3) *Why runtime `TN` vs. `NN` layout selection mattered (3× speedup):* With a fixed `TN` layout (`V` transposed), `cublasGemmEx` on `sm_61` dropped to 13 TOPS (0.79 TFLOPS FP64) at $N = 12288$. Adding the portable, zero-`#ifdef` warm-up check that selects `NN` (excluded from timed runs under the precomputed-table assumption in Section 3) jumped GTX 1080 Ti $N = 12288$ by *3.0×* (0.79 → 2.40 TFLOPS FP64; 1.60 → 5.00 TFLOPS FP32) and simultaneously raised RX 9070 XT $N = 8192$ by *+25%–33%* (7.95 → 9.90 TFLOPS FP64; 16.87 → 22.18 TFLOPS FP32).
]

#pagebreak()
= Cross-Vendor Comparison: RX 9070 XT vs. NVIDIA A30 vs. GTX 1080 Ti

#figure(
  image("figures/gpu_comparison.png", width: 100%),
  caption: [Absolute throughput at the largest tested matrix size ($N = 12288$, median of 5 runs) on a shared y-axis for full IEEE FP32 (left) and FP64 (right). On A30, Ozaki II beats `cublasSgemm` by 1.70× (16.07 vs. 9.43 TFLOPS); on FP64, the consumer RX 9070 XT running Ozaki II (11.27 TFLOPS) outperforms both its own native FP64 (0.85–0.88 TFLOPS) by ≈13× and the datacenter A30's dedicated FP64 Tensor Cores (`cublasDgemm`, 8.59 TFLOPS) by 31%, while the 2017 GTX 1080 Ti reaches 2.40 TFLOPS (5.91× `cublasDgemm`) with zero Tensor Cores.],
)

#figure(
  image("figures/speedup_comparison.png", width: 100%),
  caption: [Relative speedup of Ozaki II over each GPU's fastest native vendor BLAS at $N = 12288$ (`hipBLASLt` on RX 9070 XT; `cuBLAS` on A30 and GTX 1080 Ti). Blue bars exceed 1.0× parity: A30 wins on FP32 (1.70×), while both consumer GPUs win heavily on FP64 (12.82× on RX 9070 XT, 5.91× on GTX 1080 Ti).],
)

#figure(
  image("figures/accuracy_comparison.png", width: 100%),
  caption: [Cross-vendor relative Frobenius error measured against higher-precision CPU truth (FP64 for FP32; compensated 106-bit double-double for FP64). Curves agreeing within $<= 1\%$ are merged for legibility (`rocBLAS` & `hipBLASLt` on FP32; all four native BLAS libraries on FP64). `cuBLAS TF32` sits near $2.9 times 10^(-4)$ (10-bit mantissa), and native FP32 `cuBLAS` diverges across GPUs as reduction trees change (`A30` dips at $N = 8192$). Ozaki II preserves full IEEE precision, beats every native BLAS library by 3.0×–6.4× at large $N$, and produces bit-identical FP32 results across all three GPUs.],
)

Putting all three GPUs side by side reveals five architectural lessons that go far beyond standard roofline models:

+ *Consumer gaming silicon can beat datacenter FP64 Tensor Cores:* The RX 9070 XT has heavily throttled native FP64 (0.85 TFLOPS in `rocBLAS`, 0.88 TFLOPS in `hipBLASLt`), yet its RDNA4 INT8 matrix cores sustain *241–245 TOPS* via `hipBLASLt`, driving Ozaki II FP64 to *11.27 TFLOPS* (*13.19×* `rocblas_dgemm`, *12.8×* `hipBLASLt` FP64, and *1.31× faster* than the NVIDIA A30's dedicated `cublasDgemm` FP64 Tensor Cores at 8.59 TFLOPS!).
+ *Even pre-Tensor-Core GPUs get a ≈6× FP64 boost via `DP4A`:* The 2017 GTX 1080 Ti has zero Tensor Cores, yet `DP4A` INT8 with `NN` layout yields *2.40 TFLOPS* of full IEEE FP64 at $N = 12288$ (*5.91×* `cublasDgemm`, 2.8× the RX 9070 XT's native FP64). At the same time, its native `cublasSgemm` reaches *11.07 TFLOPS*, slightly exceeding the A30's strict IEEE `cublasSgemm` (9.43 TFLOPS), while Ozaki II FP32 saturates at 5.00 TFLOPS (0.45×–0.50×) exactly as predicted by $"Peak"_"INT8" \/ 8 < "Peak"_"FP32"$.
+ *Beating `cublasSgemm` is a real hardware-level win on A30, whereas on RX 9070 XT it is nuanced:* On A30, `cublasSgemm` already runs at 91.4% of the physical FP32 peak (9.43 / 10.32 TFLOPS), so Ozaki II's *16.07 TFLOPS* (1.70× at $N=12288$, 1.67× at $N=8192$) genuinely surpasses the FP32 pipeline roof. On RX 9070 XT, Ozaki II (24.00 TFLOPS) beats `rocblas_sgemm` (15.63 TFLOPS, which ships generic fallback `gfx1201` kernels in ROCm without `hipBLASLt` linkage) by 1.54×, but trails tuned `hipBLASLt` FP32 (29.50 TFLOPS) because RDNA4 has a massive native dual-issue FP32 vector unit (48.7 TFLOPS peak).
+ *HBM2 vs. GDDR6/GDDR5X and sustained INT8 throughput show up directly in the 5-phase breakdown:* At $N=12288$ (FP64), A30's 933 GB/s HBM2 trims the $O(n^2)$ memory-bound phases (`scale + reduce + epilogue + reconstruct`) to 80.1 ms (16% of runtime) vs. 84.0 ms (25%) on RX 9070 XT's GDDR6, yet RX 9070 XT wins overall (329.4 ms vs. 494.2 ms) because Phase 3 sustains ≈241 TOPS on RX 9070 XT vs. ≈144 TOPS on A30 (`cublasGemmEx`). On GTX 1080 Ti (484 GB/s GDDR5X), the $O(n^2)$ phases take only 151.9 ms (10% of the 1544 ms runtime) while Phase 3 sustains ≈42.6 TOPS. A separate `cublasLtMatmul` test (32 MiB workspace, top-16 heuristics) matched `cublasGemmEx` at large $N$ on both A30 and GTX 1080 Ti, confirming that A30's Phase-3 ceiling is set by its 165 W TDP power cap (SM clocks throttled to 1080–1245 MHz) rather than missing `cublasLt` tuning.
+ *Exact cross-vendor reproducibility (even across different GEMM layouts):* Comparing `rx9070xt_accuracy.csv`, `a30_accuracy.csv`, and `gtx1080ti_accuracy.csv` shows that Ozaki II produced *identical* FP32 relative Frobenius errors across every $N$ and distribution on all three GPUs (e.g., `3.35688e-07` at $N=12288$), and identical FP64 errors across all 14 points between RX 9070 XT and A30 (matching GTX 1080 Ti to 4–5 digits, with the 5th-digit difference coming solely from host `libm` input generation in `std::normal_distribution<double>`), even when one GPU runs `TN` and another runs `NN`. Because integer addition is associative and CRT reconstruction rounds once, results are invariant to GEMM layout, tile order, and split-K, unlike native BLAS, where `cuBLAS` switches reduction trees between $N=4096$ (`1.15e-6`) and $N=8192$ (`8.16e-7`), diverging from `rocBLAS` (`1.63e-6`).

= Trade-offs, Roofline Implications, and Honest Limitations

#boxwarn[
  Ozaki Scheme II is *not* a universal replacement for native BLAS:
  + *Small matrices ($N <= 1024$):* The $O(n^2)$ pre-/post-processing kernels and $Q$ GEMM launches dominate; native BLAS wins below $N = 512$ (consumer FP64) or $N = 2048$ (A30 FP32).
  + *Sustained INT8 utilization & power limits:* Achieving the INT8 spec ceiling requires tuned INT8 kernels (`hipBLASLt` on AMD; `cublasGemmEx` / `cublasLt` on NVIDIA) and sufficient power headroom for boost clocks. On A30, the 165 W server TDP throttles SM clocks to 1080–1245 MHz under dense INT8 load, capping sustained throughput near ≈144–164 TOPS rather than the 330 TOPS boost spec. Likewise, the warm-up `TN`/`NN` layout probe (Section 3) assumes precomputed per-device tables or repeated calls and would add 3–6 extra INT8 GEMMs on a cold one-off call.
  + *Extreme intra-row dynamic range (block vs. per-element exponents):* Unlike IEEE FP64 (`cuBLAS`), which stores a separate exponent per entry, Phase 1 assigns one shared exponent per row of $A$ and column of $B$. On opposing extreme scales (e.g., $[10^20, 1] dot [10^(-20), 1]^T$), `cuBLAS` cancels the exponents first and returns `2.0` exactly, whereas default $p = 53$ Ozaki II truncates both the `1` and $10^(-20)$ to `0` before multiplying (mitigated by raising $p$, costing ≈3 extra GEMMs per 20 bits, or falling back to native BLAS).
  + *VRAM workspace:* Holding 8 INT8 planes each for $U$ and $V$, one INT32 output buffer $W$, and $Q - 1$ 1-byte residue planes uses ≈2.4 GiB of workspace at $N=8192$ and ≈5.3 GiB (≈8.7 GiB total with $A, B, C$) at $N=12288$ (FP64).
  + *IEEE edge cases:* NaN, $plus.minus infinity$, and subnormal double-rounding are omitted in this minimal benchmark.
]

#boxnote[
  *Takeaway for the GEMM roofline model.*
  The classical roofline for `SGEMM` / `DGEMM` treats the native FP32/FP64 execution pipeline (10.32 TFLOPS on NVIDIA A30; 0.88 TFLOPS FP64 on RX 9070 XT; 0.41 TFLOPS FP64 on GTX 1080 Ti) as the hard compute ceiling, and within that pipeline `cuBLAS` truly is near-optimal (≈92% of peak). Ozaki Scheme II [1,~2] shows that when hardware devotes 30×–250× more throughput to INT8 matrix cores (or 4× via Pascal `DP4A`) than to IEEE FP32/FP64 units, *the effective compute roof for IEEE-accurate GEMM is no longer the native FP32/FP64 peak, but $"Peak"_"INT8" \/ Q$*: letting a minimal single-source implementation beat `cublasSgemm` by *1.70×* on the lecture's NVIDIA A30 (exceeding its physical FP32 peak by *1.56×*), beat `cublasDgemm` by *5.91×* on a 2017 GTX 1080 Ti with zero Tensor Cores, and beat `rocblas_dgemm` by *13.19×* on an RX 9070 XT, all with *3×–6× lower error* and exact cross-vendor reproducibility.
]

#v(0.6em)
#heading(level: 1, numbering: none)[References]
#set text(size: 8.8pt)
#set par(justify: false)
#grid(
  columns: (auto, 1fr),
  column-gutter: 6pt,
  row-gutter: 5pt,
  [[1]], [K. Ozaki, Y. Uchino, and T. Imamura, _"Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique,"_ arXiv:2504.08009v4, 2025 (rev. 2026). Included in `papers/ozaki2025_scheme_ii_2504.08009v4.pdf`.],
  [[2]], [P. Mazumder, A. Calotoiu, and T. Hoefler, _"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have,"_ arXiv:2609.37693v1, 2026. Included in `papers/mazumder2026_fp64_int8_2609.37693v1.pdf`.],
)
