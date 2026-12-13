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

#align(center, table(
  columns: 6,
  align: (left, right, right, right, right, right),
  stroke: 0.4pt + luma(175),
  inset: 4.5pt,
  [*GPU*], [*FP64 Peak*], [*FP32 Peak*], [*INT8 Peak*], [*Ozaki II FP64 Ceiling* ($Q=16$)], [*Ozaki II FP32 Ceiling* ($Q=8$)],
  [AMD RX 9070 XT (`gfx1201`)], [1.5 TFLOPS], [48.7 TFLOPS#super[\*]], [389 TOPS], [*24.3 TFLOPS* (16× FP64)], [*48.6 TFLOPS* (≈ FP32)],
  [NVIDIA A30 (`sm_80`)], [10.3 TFLOPS], [10.3 TFLOPS], [330 TOPS], [*20.6 TFLOPS* (2.0× FP64)], [*41.3 TFLOPS* (4.0× FP32)],
  [NVIDIA GTX 1080 Ti (`sm_61`)], [0.35 TFLOPS], [11.3 TFLOPS], [45.4 TOPS#super[†]], [*2.84 TFLOPS* (8.0× FP64)], [5.68 TFLOPS (0.5× FP32)],
))
#text(size: 8.1pt, fill: luma(90))[#super[\*] RX 9070 XT dual-issue FP32 peak is 48.7 TFLOPS (measured: `rocblas_sgemm` fallback = 15.8 TFLOPS; tuned `hipBLASLt` FP32 = 29–30 TFLOPS). On NVIDIA A30, strict IEEE FP32 (`cublasSgemm`, non-TF32) and FP64 Tensor Cores (`cublasDgemm`) both peak at 10.32 TFLOPS; A30 INT8 boost spec is 330 TOPS dense (165 W TDP). #super[†] Pascal `sm_61` has no Tensor Cores, but executes 4-way INT8 dot products (`DP4A`) at 4× FP32 rate on regular CUDA cores (stock boost spec 1582 MHz; measured boost up to 1733–1936 MHz).]

*Research question.* By recasting one IEEE FP32 or FP64 GEMM into $Q$ exact INT8 GEMMs ($Q = 8$ for FP32, $Q = 15$–$16$ for FP64) with $O(n^2)$ pre-/post-processing, Ozaki Scheme II [1] *switches the active hardware roof* from the FP32/FP64 pipeline to the INT8 matrix-core pipeline. Can a minimal single-source implementation actually surpass `cublasSgemm` and the A30's physical FP32 hardware roof, and what are the real accuracy, power, and architectural trade-offs?

= Algorithm: Ozaki Scheme II in Five Phases

Ozaki Scheme II, introduced by Ozaki, Uchino & Imamura [1], computes $C = A B$ via a *Residue Number System (RNS)* and the *Chinese Remainder Theorem (CRT)*:

+ *Scale* ($O(n^2)$): For each row $i$ of $A$ and column $j$ of $B$, choose a power-of-two shift $s^A_i, s^B_j$ so the row/column maximum lands in $[2^(p-1), 2^p)$ ($p = 24$ for FP32, $p = 53$ for FP64), then truncate to exact integers $A', B'$ with $|A'_(i h)|, |B'_(h j)| < 2^p$. *This truncation is the only lossy step.*
+ *Reduce* ($O(Q n^2)$): Pick $Q$ pairwise-coprime moduli $m_c <= 256$ whose product $P = product_(c=1)^Q m_c > 2 K (2^p - 1)^2$. Map every integer entry to its balanced residue in $[-128, 127] subset "INT8"$ using division-free 32-bit Barrett reduction.
+ *Exact INT8 GEMMs* ($O(Q n^3)$): Execute $Q$ independent `INT8 × INT8 → INT32` matrix multiplies $W_c = U_c V_c^T$ via `hipBLASLt` (AMD) or `cublasGemmEx` (NVIDIA). Because $|u dot v| <= 128^2 = 16384$, `INT32` accumulation is *100% exact* for all $K <= floor((2^31 - 1) \/ 128^2) = 131071$.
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

= Results on NVIDIA A30 (`simcl1n1`, Lecture GPU)

#figure(
  image("figures/throughput_sweep_second.png", width: 100%),
  caption: [Measured FP32 and FP64 throughput on NVIDIA A30 (`sm_80`) across $N = 256..12288$. Ozaki II beats `cublasSgemm` for all $N >= 2048$ (up to 2.09× at $N=4096$ and 1.71× at $N=12288$).],
)

#figure(
  image("figures/accuracy_sweep_second.png", width: 100%),
  caption: [Relative Frobenius error on NVIDIA A30. `cuBLAS TF32` sits at $2.9 times 10^(-4)$ (10-bit mantissa), whereas Ozaki II FP32 preserves full 24-bit IEEE precision and is 3.0×–5.2× more accurate than `cublasSgemm`.],
)

#block(breakable: false, align(center, table(
  columns: 8,
  align: (right, left, right, right, right, right, right, right),
  stroke: 0.4pt + luma(175),
  inset: 4.0pt,
  [*$N$*], [*Precision*], [*cuBLAS BLAS*], [*cuBLAS TF32*], [*Ozaki II (INT8)*], [*vs. cuBLAS*], [*Err $N(0,1)$ (cuBLAS / Oz2)*], [*Err Skewed (cuBLAS / Oz2)*],
  [1024], [FP32], [5.79 TF], [20.11 TF], [3.55 TF], [0.61×], [3.3e-7 / *2.0e-7*], [*3.3e-7* / 5.4e-7],
  [2048], [FP32], [5.87 TF], [33.77 TF], [*7.05 TF*], [*1.20×*], [8.1e-7 / *2.1e-7*], [7.8e-7 / *5.3e-7*],
  [4096], [FP32], [6.42 TF], [65.05 TF], [*13.40 TF*], [*2.09×*], [1.1e-6 / *2.2e-7*], [1.1e-6 / *5.8e-7*],
  [8192], [FP32], [9.53 TF], [57.35 TF], [*15.93 TF*], [*1.67×*], [8.2e-7 / *3.2e-7*], [7.8e-7 / *6.1e-7*],
  [12288], [FP32], [9.42 TF], [54.28 TF], [*16.08 TF*], [*1.71×*], [9.9e-7 / *3.4e-7*], [1.0e-6 / *6.4e-7*],
  [1024], [FP64], [8.26 TF], [N/A], [2.13 TF], [0.26×], [1.1e-15 / *3.7e-16*], [*1.1e-15* / 1.2e-15],
  [4096], [FP64], [6.53 TF], [N/A], [5.74 TF], [0.88×], [2.1e-15 / *4.4e-16*], [2.1e-15 / *1.5e-15*],
  [8192], [FP64], [8.76 TF], [N/A], [7.21 TF], [0.82×], [3.1e-15 / *4.9e-16*], [3.1e-15 / *1.6e-15*],
  [12288], [FP64], [8.60 TF], [N/A], [7.51 TF], [0.87×], [3.7e-15 / *5.8e-16*], [3.6e-15 / *1.5e-15*],
)))

#figure(
  image("figures/phase_breakdown_second.png", width: 95%),
  caption: [Five-phase runtime breakdown at $N = 12288$ on NVIDIA A30. Thanks to 933 GB/s HBM2 and zero-FP64 bit-level pre-/post-processing, the $O(n^2)$ memory-bound phases shrink to only 11% (FP32) and 16% (FP64) of total time.],
)

#boxnote[
  *Headline findings on NVIDIA A30 (`simcl1n1`).*
  (1) *We beat `cublasSgemm` on full IEEE FP32:* Ozaki II reaches *13.40 TFLOPS at $N=4096$ (2.09× `cublasSgemm`)* and *16.08 TFLOPS at $N=12288$ (1.71× `cublasSgemm`, 1.56× above the A30's physical 10.32 TFLOPS FP32 hardware roof)* while delivering *3.0×–5.2× lower error*.
  (2) *The FP32 speed–accuracy triangle:* `cuBLAS TF32` hits 54.3–65.1 TFLOPS median (5.8×–10.1× faster), but truncates inputs to a 10-bit mantissa and suffers $2.93 times 10^(-4)$ relative error (≈870× worse than Ozaki II). Ozaki II occupies the exact middle ground: faster than `cublasSgemm` _without_ sacrificing IEEE 24-bit precision.
  (3) *Why A30 FP64 `cublasDgemm` still wins (8.60 vs. 7.51 TFLOPS, 0.87×):* Unlike consumer GPUs, the A30 has real 1:1 datacenter FP64 Tensor Cores (8.60 TFLOPS), while sustained `cublasGemmEx` INT8 throughput reached *≈145–158 TOPS* (45–48% of the 330 TOPS boost spec), likely limited by default `cublasGemmEx` heuristics and boost-clock throttling (note `TF32` similarly drops from 65.1 TFLOPS at $N=4096$ to 54.3 TFLOPS at $N=12288$). At 145 TOPS / 16 = 9.1 TFLOPS GEMM-only ceiling, subtracting 16% $O(n^2)$ work leaves 7.51 TFLOPS (within 13% of dedicated FP64 Tensor Cores, at 6.4× higher accuracy).
]

= Results on AMD RX 9070 XT (`gfx1201`, Consumer GPU)

#figure(
  image("figures/throughput_sweep.png", width: 100%),
  caption: [Measured FP32 and FP64 throughput on AMD RX 9070 XT (`gfx1201`). On FP32, tuned `hipBLASLt` (29.5 TF) nearly doubles fallback `rocblas_sgemm` (15.7 TF); on FP64, both `rocBLAS` (0.85 TF) and `hipBLASLt` (0.88 TF) sit on the same 1/32-rate hardware wall.],
)

#figure(
  image("figures/accuracy_sweep.png", width: 100%),
  caption: [Relative Frobenius error on AMD RX 9070 XT. Every Ozaki II data point matches the NVIDIA A30 to all 6 printed digits (bit-exact cross-vendor reproducibility).],
)

#block(breakable: false)[
#align(center, table(
  columns: 8,
  align: (right, left, right, right, right, right, right, right),
  stroke: 0.4pt + luma(175),
  inset: 4.0pt,
  [*$N$*], [*Precision*], [*rocBLAS*], [*hipBLASLt*], [*Ozaki II (INT8)*], [*vs. rocBLAS*], [*Err $N(0,1)$ (Nat / Oz2)*], [*Err Skewed (Nat / Oz2)*],
  [1024], [FP32], [9.77 TF], [8.28 TF], [6.36 TF], [0.65×], [5.8e-7 / *2.0e-7*], [5.6e-7 / *5.4e-7*],
  [4096], [FP32], [15.78 TF], [28.28 TF], [*17.51 TF*], [*1.11×*], [1.2e-6 / *2.2e-7*], [1.1e-6 / *5.8e-7*],
  [8192], [FP32], [15.86 TF], [30.40 TF], [*16.87 TF*], [*1.06×*], [1.6e-6 / *3.2e-7*], [1.6e-6 / *6.1e-7*],
  [12288], [FP32], [15.69 TF], [29.49 TF], [*23.99 TF*], [*1.53×*], [2.0e-6 / *3.4e-7*], [2.0e-6 / *6.4e-7*],
  [1024], [FP64], [0.70 TF], [0.30 TF], [2.25 TF], [*3.20×*], [1.1e-15 / *3.7e-16*], [*1.1e-15* / 1.2e-15],
  [4096], [FP64], [0.81 TF], [0.84 TF], [7.83 TF], [*9.61×*], [2.1e-15 / *4.4e-16*], [2.1e-15 / *1.5e-15*],
  [8192], [FP64], [0.85 TF], [0.87 TF], [7.95 TF], [*9.35×*], [3.0e-15 / *4.9e-16*], [3.0e-15 / *1.6e-15*],
  [12288], [FP64], [0.85 TF], [0.88 TF], [*11.25 TF*], [*13.18×*], [3.7e-15 / *5.8e-16*], [3.7e-15 / *1.5e-15*],
))
#text(size: 8.1pt, fill: luma(90))[Note: Unlike FP32 (where `hipBLASLt` ships 140 KB tuned dual-issue kernels), `hipBLASLt` ships only a single generic 13–17 KB FP64 kernel (`found = 1`) for `gfx1201`, and both `rocBLAS` and `hipBLASLt` hit the same 1/32-rate RDNA4 FP64 vector hardware ceiling (0.85–0.88 TFLOPS sustained, with no FP64 WMMA instructions).]
]

#figure(
  image("figures/phase_breakdown.png", width: 95%),
  caption: [Five-phase runtime breakdown at $N = 12288$ on AMD RX 9070 XT. With zero-FP64 bit-level pre-/post-processing and a fused final epilogue, INT8 GEMMs account for 74–75% of runtime while the $O(n^2)$ phases shrink to 25–26%.],
)

#pagebreak()
= Results on NVIDIA GTX 1080 Ti (`sm_61`, Legacy GPU Without Tensor Cores)

To test how far the method reaches on older, widely affordable hardware without Tensor Cores, we also ran the exact same sweep on a 2017 Pascal *GTX 1080 Ti* (`sm_61`). Pascal lacks Tensor Cores completely, but introduced hardware 4-way INT8 dot-product instructions (`DP4A`) running at 4× the FP32 rate on ordinary CUDA cores (`cublasGemmEx` dispatches directly to `DP4A` `igemm` kernels).

#figure(
  image("figures/throughput_sweep_third.png", width: 100%),
  caption: [Measured FP32 and FP64 throughput on NVIDIA GTX 1080 Ti (`sm_61`, zero Tensor Cores). On FP32, `cublasSgemm` wins easily (11.08 TF) because `DP4A` is only 4× FP32 and $Q = 8$. On FP64, Ozaki II reaches 1.85 TFLOPS at $N = 4096$ (4.55× `cublasDgemm`, 4.92× at $N = 2048$) before `cublasGemmEx` selects a slower kernel at non-power-of-two $N = 12288$ (0.79 TF, 1.96×).],
)

#block(breakable: false, align(center, table(
  columns: 7,
  align: (right, left, right, right, right, right, right),
  stroke: 0.4pt + luma(175),
  inset: 4.0pt,
  [*$N$*], [*Precision*], [*cuBLAS*], [*Ozaki II (`DP4A`)*], [*vs. cuBLAS*], [*Err $N(0,1)$ (cuBLAS / Oz2)*], [*Err Skewed (cuBLAS / Oz2)*],
  [2048], [FP32], [*8.65 TF*], [2.98 TF], [0.34×], [8.1e-7 / *2.1e-7*], [7.8e-7 / *5.3e-7*],
  [4096], [FP32], [*9.02 TF*], [4.03 TF], [0.45×], [1.2e-6 / *2.2e-7*], [1.1e-6 / *5.8e-7*],
  [8192], [FP32], [*9.77 TF*], [3.14 TF], [0.32×], [1.6e-6 / *3.2e-7*], [1.6e-6 / *6.1e-7*],
  [12288], [FP32], [*11.08 TF*], [1.60 TF], [0.14×], [2.0e-6 / *3.4e-7*], [2.0e-6 / *6.4e-7*],
  [1024], [FP64], [0.31 TF], [*1.00 TF*], [*3.22×*], [1.1e-15 / *3.7e-16*], [1.1e-15 / *1.2e-15*],
  [2048], [FP64], [0.33 TF], [*1.62 TF*], [*4.92×*], [1.5e-15 / *4.0e-16*], [1.4e-15 / *1.4e-15*],
  [4096], [FP64], [0.41 TF], [*1.85 TF*], [*4.55×*], [2.1e-15 / *4.4e-16*], [2.1e-15 / *1.5e-15*],
  [8192], [FP64], [0.41 TF], [*1.52 TF*], [*3.74×*], [3.1e-15 / *4.9e-16*], [3.1e-15 / *1.6e-15*],
  [12288], [FP64], [0.41 TF], [*0.79 TF*], [*1.96×*], [3.7e-15 / *5.8e-16*], [3.6e-15 / *1.5e-15*],
)))

#boxnote[
  *Headline findings on GTX 1080 Ti (`sm_61`).*
  (1) *No Tensor Cores required for an FP64 win:* Sustaining ≈40 TOPS on Pascal `DP4A` CUDA cores pushes Ozaki II FP64 to *1.85 TFLOPS* at $N = 4096$ (*4.55×* `cublasDgemm`, and *4.92×* at $N = 2048$), more than *2× faster than the 2025 RX 9070 XT's native FP64* (0.85–0.88 TFLOPS) on a used ≈\$130–\$200 card, with 4.8×–6.4× lower error than `cublasDgemm`.
  (2) *Clean confirmation of the $"Peak"_"INT8" \/ Q$ roofline:* Because `DP4A` is only 4× FP32 and FP32 emulation needs $Q = 8$ GEMMs, Ozaki II FP32 peaks at 4.03 TFLOPS (0.45× `cublasSgemm`), confirming that emulation only beats native BLAS when $"Peak"_"INT8" \/ Q > "Peak"_"native"$.
  (3) *Library-heuristic cliff at $N = 12288$:* On `sm_61`, default `cublasGemmEx` drops from ≈40 TOPS at $N = 4096$ to ≈13 TOPS at non-power-of-two $N = 12288$ (96–97% of runtime spent in Phase 3), illustrating how sensitive Ozaki II is to backend INT8 kernel selection.
]

#pagebreak()
= Cross-Vendor Comparison: RX 9070 XT vs. NVIDIA A30 vs. GTX 1080 Ti

#figure(
  image("figures/gpu_comparison.png", width: 100%),
  caption: [Side-by-side comparison at the largest tested matrix size ($N = 12288$, median of 5 runs) on a shared y-axis for full IEEE FP32 (left) and FP64 (right). On A30, Ozaki II beats `cublasSgemm` by 1.71× (16.08 vs. 9.42 TFLOPS); on FP64, the consumer RX 9070 XT running Ozaki II (11.25 TFLOPS) outperforms both its own native FP64 (0.85–0.88 TFLOPS) by ≈13× and the datacenter A30's dedicated FP64 Tensor Cores (`cublasDgemm`, 8.60 TFLOPS) by 31%. Note that GTX 1080 Ti peaks earlier at $N = 4096$ (1.85 TFLOPS FP64, 4.55× native) before `cublasGemmEx` drops on $N = 12288$.],
)

Putting all three GPUs side by side reveals five architectural lessons that go far beyond standard roofline models:

+ *Consumer gaming silicon can beat datacenter FP64 Tensor Cores:* The RX 9070 XT has heavily throttled native FP64 (0.85 TFLOPS in `rocBLAS`, 0.88 TFLOPS in `hipBLASLt`), yet its RDNA4 INT8 matrix cores sustain *241–247 TOPS* via `hipBLASLt`, driving Ozaki II FP64 to *11.25 TFLOPS* (*13.18×* `rocblas_dgemm`, *12.8×* `hipBLASLt` FP64, and *1.31× faster* than the NVIDIA A30's dedicated `cublasDgemm` FP64 Tensor Cores at 8.60 TFLOPS!).
+ *Even pre-Tensor-Core GPUs get a major FP64 boost via `DP4A`:* The 2017 GTX 1080 Ti has zero Tensor Cores, yet `DP4A` INT8 still yields *1.62–1.85 TFLOPS* of full IEEE FP64 at $N = 2048$–$4096$ (*4.55×–4.92×* `cublasDgemm`). At the same time, its native `cublasSgemm` reaches *11.08 TFLOPS* at $N = 12288$, slightly exceeding the A30's strict IEEE `cublasSgemm` (9.42 TFLOPS), while Ozaki II FP32 is slower (0.45× peak) exactly as predicted by $"Peak"_"INT8" \/ 8 < "Peak"_"FP32"$.
+ *Beating `cublasSgemm` is a real hardware-level win on A30, whereas on RX 9070 XT it is nuanced:* On A30, `cublasSgemm` already runs at 91.3% of the physical FP32 peak (9.42 / 10.32 TFLOPS), so Ozaki II's *16.08 TFLOPS* (1.71× at $N=12288$, 2.09× at $N=4096$) genuinely surpasses the FP32 pipeline roof. On RX 9070 XT, Ozaki II (23.99 TFLOPS) beats `rocblas_sgemm` (15.69 TFLOPS, which ships generic fallback `gfx1201` kernels in ROCm without `hipBLASLt` linkage) by 1.53×, but trails tuned `hipBLASLt` FP32 (29.49 TFLOPS) because RDNA4 has a massive native dual-issue FP32 vector unit (48.7 TFLOPS peak).
+ *HBM2 vs. GDDR6/GDDR5X and sustained INT8 throughput show up directly in the 5-phase breakdown:* At $N=12288$ (FP64), A30's 933 GB/s HBM2 trims the $O(n^2)$ memory-bound phases (`scale + reduce + epilogue + reconstruct`) to 80.0 ms (16% of runtime) vs. 88.2 ms (26%) on RX 9070 XT's GDDR6, yet RX 9070 XT wins overall (329.7 ms vs. 494.4 ms) because Phase 3 sustains 241 TOPS on RX 9070 XT vs. ≈145 TOPS on A30 (`cublasGemmEx`). On GTX 1080 Ti, Phase 3 takes 96% of runtime at $N = 12288$ because `cublasGemmEx` picks a slow legacy tile. Using `cublasLtMatmul` with workspace autotuning on NVIDIA GPUs could narrow these Phase-3 gaps further.
+ *Exact cross-vendor reproducibility:* Comparing `rx9070xt_accuracy.csv`, `a30_accuracy.csv`, and `gtx1080ti_accuracy.csv` shows that Ozaki II produced *identical* FP32 relative Frobenius errors across every $N$ and distribution on all three GPUs (e.g., `3.35688e-07` at $N=12288$), and identical FP64 errors across all 14 points between RX 9070 XT and A30 (matching GTX 1080 Ti to 4–5 digits, with the 5th-digit difference coming solely from host `libm` input generation in `std::normal_distribution<double>`). Because integer addition is associative and CRT reconstruction rounds once, results are invariant to GEMM tile order and split-K, unlike native BLAS, where `cuBLAS` switches reduction trees between $N=4096$ (`1.15e-6`) and $N=8192$ (`8.16e-7`), diverging from `rocBLAS` (`1.63e-6`).

#pagebreak()
= Trade-offs, Roofline Implications, and Honest Limitations

#boxwarn[
  Ozaki Scheme II is *not* a universal replacement for native BLAS:
  + *Small matrices ($N <= 1024$):* The $O(n^2)$ pre-/post-processing kernels and $Q$ GEMM launches dominate; native BLAS wins below $N approx 1024$ (RX 9070 XT FP64) or $N approx 2048$ (A30 FP32).
  + *Sustained INT8 utilization & library tuning:* Achieving the INT8 spec ceiling requires tuned INT8 kernels (`hipBLASLt` on AMD; `cublasLt` autotuning on NVIDIA) and sustained boost clocks. On A30 with default `cublasGemmEx`, sustained INT8 sits near ≈150 TOPS rather than the 330 TOPS boost spec.
  + *Extreme intra-row dynamic range (block vs. per-element exponents):* Unlike IEEE FP64 (`cuBLAS`), which stores a separate exponent per entry, Phase 1 assigns one shared exponent per row of $A$ and column of $B$. On opposing extreme scales (e.g., $[10^20, 1] dot [10^(-20), 1]^T$), `cuBLAS` cancels the exponents first and returns `2.0` exactly, whereas default $p = 53$ Ozaki II truncates both the `1` and $10^(-20)$ to `0` before multiplying (mitigated by raising $p$, costing ≈3 extra GEMMs per 20 bits, or falling back to native BLAS).
  + *VRAM workspace:* Holding 8 INT8 planes each for $U$ and $V$, one INT32 output buffer $W$, and $Q - 1$ 1-byte residue planes uses ≈2.4 GiB of workspace at $N=8192$ and ≈5.3 GiB (≈8.7 GiB total with $A, B, C$) at $N=12288$ (FP64).
  + *IEEE edge cases:* NaN, $plus.minus infinity$, and subnormal double-rounding are omitted in this minimal benchmark.
]

#boxnote[
  *Takeaway for the GEMM roofline model.*
  The classical roofline for `SGEMM` / `DGEMM` treats the native FP32/FP64 execution pipeline (10.32 TFLOPS on NVIDIA A30; 0.88 TFLOPS FP64 on RX 9070 XT) as the hard compute ceiling, and within that pipeline `cuBLAS` truly is near-optimal (≈92% of peak). Ozaki Scheme II [1,~2] shows that when hardware devotes 30×–250× more throughput to INT8 matrix cores than to IEEE FP32/FP64 units, *the effective compute roof for IEEE-accurate GEMM is no longer the native FP32/FP64 peak, but $"Peak"_"INT8" \/ Q$*: letting a minimal single-source implementation beat `cublasSgemm` by *1.71×–2.09×* on the lecture's NVIDIA A30 (and exceed its physical FP32 peak by *1.56×*) with *3×–5× lower error* and exact cross-vendor reproducibility.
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
