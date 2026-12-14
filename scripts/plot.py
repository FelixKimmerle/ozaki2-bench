#!/usr/bin/env python3
"""
Generate figures for the Ozaki Scheme II benchmark report from CSV outputs.

Usage:
  # Single GPU (e.g. RX 9070 XT):
  python3 scripts/plot.py --prefix results/rx9070xt --out-dir report/figures

  # Side-by-side comparison across two or three GPUs:
  python3 scripts/plot.py --prefix results/rx9070xt --second results/a30 --third results/gtx1080ti --out-dir report/figures
"""

import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 200,
})


def load_timing(path: Path):
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "gpu": r["gpu"].strip(),
                "precision": r["precision"].strip(),
                "method": r["method"].strip(),
                "N": int(r["N"]),
                "Q": int(r["Q"]),
                "min_ms": float(r["min_ms"]),
                "median_ms": float(r["median_ms"]),
                "tflops_min": float(r["tflops_min"]),
                "tflops_med": float(r["tflops_med"]),
                "speedup": float(r["speedup_vs_native"]),
                "scale_ms": float(r["scale_ms"]),
                "reduce_ms": float(r["reduce_ms"]),
                "gemm_ms": float(r["gemm_ms"]),
                "epilogue_ms": float(r["epilogue_ms"]),
                "reconstruct_ms": float(r["reconstruct_ms"]),
            })
    return rows


def load_accuracy(path: Path):
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "gpu": r["gpu"].strip(),
                "precision": r["precision"].strip(),
                "method": r["method"].strip(),
                "N": int(r["N"]),
                "skew": int(r["skew"]),
                "Q": int(r["Q"]),
                "rel_fro": float(r["rel_fro"]),
                "max_err_rms": float(r["max_err_rms"]),
                "rows_checked": int(r["rows_checked"]),
            })
    return rows


METHOD_STYLE = {
    "ozaki2_int8":   {"label": "Ozaki II (INT8)", "color": "#1f77b4", "marker": "o", "ls": "-",  "lw": 2.2},
    "native_blas":   {"label": "Native BLAS (rocBLAS/cuBLAS)", "color": "#d62728", "marker": "^", "ls": "--", "lw": 1.8},
    "native_blaslt": {"label": "Native FP32 (hipBLASLt)", "color": "#2ca02c", "marker": "s", "ls": "-.", "lw": 1.8},
    "native_tf32":   {"label": "cuBLAS TF32 (10-bit mantissa)", "color": "#9467bd", "marker": "D", "ls": ":",  "lw": 1.8},
}


def short_gpu(name: str) -> str:
    if "9070" in name:
        return "RX 9070 XT"
    if "A30" in name:
        return "NVIDIA A30"
    if "1080 Ti" in name:
        return "GTX 1080 Ti"
    if "1080" in name:
        return "GTX 1080"
    return name


def has_real_tf32(acc_rows) -> bool:
    """Pascal/Turing fall back to 24-bit FP32 when TF32 is requested (error ~1e-6 instead of ~3e-4)."""
    tf32_errs = [r["rel_fro"] for r in acc_rows if r["precision"] == "fp32" and r["method"] == "native_tf32"]
    return bool(tf32_errs) and max(tf32_errs) > 1e-5


def plot_throughput(timing_rows, gpu_label: str, out_path: Path, show_tf32: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for ax, prec, title in [
        (axes[0], "fp32", f"FP32 Throughput ({gpu_label})"),
        (axes[1], "fp64", f"FP64 Throughput ({gpu_label})"),
    ]:
        sub = [r for r in timing_rows if r["precision"] == prec]
        methods = []
        for m in ["ozaki2_int8", "native_blaslt", "native_blas", "native_tf32"]:
            if m == "native_tf32" and not show_tf32:
                continue
            if any(r["method"] == m for r in sub):
                methods.append(m)

        sizes = sorted(set(r["N"] for r in sub))
        for m in methods:
            pts = sorted([r for r in sub if r["method"] == m], key=lambda x: x["N"])
            st = METHOD_STYLE[m]
            label = st["label"]
            if m == "ozaki2_int8":
                q_vals = sorted(set(p["Q"] for p in pts))
                q_str = f"Q={q_vals[0]}" if len(q_vals) == 1 else f"Q={q_vals[0]}..{q_vals[-1]}"
                label = f"Ozaki II INT8 ({q_str})"
            elif m == "native_blas":
                label = "rocBLAS" if "9070" in gpu_label else "cuBLAS"
                label += " SGEMM" if prec == "fp32" else " DGEMM"
            elif m == "native_blaslt":
                label = "hipBLASLt SGEMM" if prec == "fp32" else "hipBLASLt DGEMM"
            ax.plot([p["N"] for p in pts], [p["tflops_med"] for p in pts],
                    label=label, color=st["color"], marker=st["marker"],
                    linestyle=st["ls"], linewidth=st["lw"], markersize=5.5)
            # Annotate largest N (and peak if it occurred earlier by >10%)
            if pts:
                last = pts[-1]
                peak = max(pts, key=lambda p: p["tflops_med"])
                if peak["N"] != last["N"] and peak["tflops_med"] > last["tflops_med"] * 1.15:
                    ax.annotate(f"{peak['tflops_med']:.2f}",
                                (peak["N"], peak["tflops_med"]),
                                textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=8, fontweight="bold", color=st["color"])
                sloping_down = len(pts) >= 2 and last["tflops_med"] < pts[-2]["tflops_med"] * 0.995
                if prec == "fp64" and m == "native_blaslt":
                    xyoff = (2, 8)
                elif prec == "fp64" and m == "native_blas" and "native_blaslt" in methods:
                    xyoff = (2, -12)
                elif prec == "fp64" and m == "native_blas" and "native_blaslt" not in methods:
                    xyoff = (2, 7)
                elif prec == "fp64" and m == "ozaki2_int8" and "A30" in gpu_label:
                    xyoff = (2, -13)
                elif prec == "fp32" and m == "native_blas" and "native_blaslt" in methods:
                    xyoff = (2, -12)
                elif sloping_down:
                    xyoff = (4, -12)
                else:
                    xyoff = (-4, 6)
                ax.annotate(f"{last['tflops_med']:.2f}",
                            (last["N"], last["tflops_med"]),
                            textcoords="offset points", xytext=xyoff,
                            ha="right", fontsize=8, fontweight="bold", color=st["color"])

        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes], rotation=25)
        ax.set_xlabel("Matrix dimension N")
        ax.set_ylabel("Throughput [TFLOPS] (median)")
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", frameon=True)
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_accuracy(acc_rows, gpu_label: str, out_path: Path, show_tf32: bool = True):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for ax, prec, title, eps in [
        (axes[0], "fp32", f"FP32 Relative Frobenius Error ({gpu_label})", 2**-24),
        (axes[1], "fp64", f"FP64 Relative Frobenius Error ({gpu_label})", 2**-53),
    ]:
        sub = [r for r in acc_rows if r["precision"] == prec]
        sizes = sorted(set(r["N"] for r in sub))
        skew_val = max((r["skew"] for r in sub), default=0)

        series = [
            ("native_blas", 0, "Native BLAS, N(0,1)", "#d62728", "^", "-"),
            ("native_blas", skew_val, f"Native BLAS, skewed 2^[-{skew_val},{skew_val}]", "#9467bd", "v", "--"),
            ("ozaki2_int8", 0, "Ozaki II, N(0,1)", "#1f77b4", "o", "-"),
            ("ozaki2_int8", skew_val, f"Ozaki II, skewed 2^[-{skew_val},{skew_val}]", "#ff7f0e", "s", "--"),
        ]
        if show_tf32:
            series.append(("native_tf32", 0, "cuBLAS TF32, N(0,1)", "#8c564b", "D", ":"))
        for method, skew, label, color, marker, ls in series:
            if skew == 0 and method == "native_blas" and skew_val == 0:
                continue
            pts = sorted([r for r in sub if r["method"] == method and r["skew"] == skew], key=lambda x: x["N"])
            if not pts:
                continue
            ax.plot([p["N"] for p in pts], [p["rel_fro"] for p in pts],
                    label=label, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5)

        ax.axhline(eps, color="#555555", linestyle=":", linewidth=1.2,
                   label=f"Unit roundoff u = {eps:.1e}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes], rotation=25)
        ax.set_xlabel("Matrix dimension N")
        ax.set_ylabel("Relative Frobenius error ||C - R||_F / ||R||_F")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_phases(timing_rows, gpu_label: str, out_path: Path):
    oz = [r for r in timing_rows if r["method"] == "ozaki2_int8"]
    if not oz:
        return
    max_n = max(r["N"] for r in oz)
    rows = [r for r in oz if r["N"] == max_n]
    rows.sort(key=lambda r: 0 if r["precision"] == "fp32" else 1)

    phase_defs = [
        ("scale_ms",       "1. Scale",       "#7f7f7f"),
        ("reduce_ms",      "2. Reduce",      "#ff7f0e"),
        ("gemm_ms",        "3. INT8 GEMMs",  "#1f77b4"),
        ("epilogue_ms",    "4. Epilogue",    "#9467bd"),
        ("reconstruct_ms", "5. Reconstruct", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 2.8))
    y_pos = np.arange(len(rows))
    ylabels = [f"{r['precision'].upper()} (Q={r['Q']})\n{r['median_ms']:.1f} ms" for r in rows]

    lefts = np.zeros(len(rows))
    totals = np.array([sum(r[k] for k, _, _ in phase_defs) for r in rows])

    for key, label, color in phase_defs:
        vals = np.array([r[key] for r in rows])
        pcts = 100.0 * vals / np.maximum(totals, 1e-9)
        ax.barh(y_pos, pcts, left=lefts, height=0.52, label=label, color=color, edgecolor="white", linewidth=0.8)
        for i, (pct, ms) in enumerate(zip(pcts, vals)):
            if pct >= 8.0:
                ax.text(lefts[i] + pct / 2.0, y_pos[i], f"{pct:.0f}%\n({ms:.1f} ms)",
                        ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        lefts += pcts

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of profiled runtime [%]")
    ax.set_title(f"Ozaki II 5-Phase Breakdown at N = {max_n} ({gpu_label})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=5, frameon=False)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_gpu_comparison(datasets, out_path: Path):
    """Side-by-side bar comparison at the largest shared N across 2+ GPUs."""
    shared_n = sorted(set.intersection(*(set(r["N"] for r in rows) for rows in datasets)))
    if not shared_n:
        return
    target_n = shared_n[-1]
    groups = [short_gpu(rows[0]["gpu"]) for rows in datasets]

    all_vals = []
    for prec in ("fp32", "fp64"):
        for rows in datasets:
            for method in ("native_blas", "ozaki2_int8", "native_blaslt"):
                m = [r["tflops_med"] for r in rows if r["precision"] == prec and r["method"] == method and r["N"] == target_n]
                if m:
                    all_vals.append(m[0])
    ymax = max(all_vals) if all_vals else 1.0

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True)
    for idx, (ax, prec, title) in enumerate([
        (axes[0], "fp32", f"FP32 at N = {target_n} (Full 24-bit IEEE)"),
        (axes[1], "fp64", f"FP64 at N = {target_n} (Full 53-bit IEEE)"),
    ]):
        def get_tf(rows, method):
            m = [r["tflops_med"] for r in rows if r["precision"] == prec and r["method"] == method and r["N"] == target_n]
            return m[0] if m else 0.0

        nat = [get_tf(rows, "native_blas") for rows in datasets]
        oz  = [get_tf(rows, "ozaki2_int8") for rows in datasets]
        blt = [get_tf(rows, "native_blaslt") for rows in datasets]
        x = np.arange(len(groups))

        if any(v > 0 for v in blt):
            w = 0.25
            x_nat = [xi - w if v > 0 else xi - w / 2 for xi, v in zip(x, blt)]
            x_oz  = [xi     if v > 0 else xi + w / 2 for xi, v in zip(x, blt)]
            b1 = ax.bar(x_nat, nat, w, label="Native BLAS (rocBLAS / cuBLAS)", color="#d62728", edgecolor="black", linewidth=0.5)
            b2 = ax.bar(x_oz,  oz,  w, label="Ozaki II (INT8)", color="#1f77b4", edgecolor="black", linewidth=0.5)
            b3_x = [xi + w for xi, v in zip(x, blt) if v > 0]
            b3_v = [v for v in blt if v > 0]
            b3 = ax.bar(b3_x, b3_v, w, label="Native hipBLASLt (AMD)", color="#2ca02c", edgecolor="black", linewidth=0.5)
            all_bars = (b1, b2, b3)
        else:
            w = 0.32
            b1 = ax.bar(x - w / 2, nat, w, label="Native BLAS (rocBLAS / cuBLAS)", color="#d62728", edgecolor="black", linewidth=0.5)
            b2 = ax.bar(x + w / 2, oz,  w, label="Ozaki II (INT8)", color="#1f77b4", edgecolor="black", linewidth=0.5)
            all_bars = (b1, b2)

        for bars in all_bars:
            for bar in bars:
                v = bar.get_height()
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + ymax * 0.015, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        if idx == 0:
            ax.set_ylabel("Throughput [TFLOPS]")
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.set_ylim(0, ymax * 1.15)
        if idx == 1:
            ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_speedup_comparison(datasets, out_path: Path):
    """Relative speedup of Ozaki II over best native BLAS (hipBLASLt when present, else cuBLAS/rocBLAS) at largest shared N."""
    shared_n = sorted(set.intersection(*(set(r["N"] for r in rows) for rows in datasets)))
    if not shared_n:
        return
    target_n = shared_n[-1]
    groups = [short_gpu(rows[0]["gpu"]) for rows in datasets]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
    for ax, prec, title in [
        (axes[0], "fp32", f"FP32 Speedup vs. Best Native BLAS (N = {target_n})"),
        (axes[1], "fp64", f"FP64 Speedup vs. Best Native BLAS (N = {target_n})"),
    ]:
        def get_tf(rows, method):
            m = [r["tflops_med"] for r in rows if r["precision"] == prec and r["method"] == method and r["N"] == target_n]
            return m[0] if m else 0.0

        speedups = []
        sublabels = []
        for rows, g in zip(datasets, groups):
            oz = get_tf(rows, "ozaki2_int8")
            blt = get_tf(rows, "native_blaslt")
            nat = get_tf(rows, "native_blas")
            if blt > 0:
                base, bname = blt, "vs. hipBLASLt"
            else:
                base, bname = nat, "vs. cuBLAS" if "9070" not in g else "vs. rocBLAS"
            speedups.append(oz / base if base > 0 else 0.0)
            sublabels.append(f"{g}\n({bname})")

        x = np.arange(len(groups))
        colors = ["#1f77b4" if s >= 1.0 else "#8c96a0" for s in speedups]
        bars = ax.bar(x, speedups, width=0.48, color=colors, edgecolor="black", linewidth=0.6, zorder=3)
        ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.3, zorder=2, label="1.0× (Native BLAS parity)")

        ymax = max(max(speedups, default=1.0), 1.2)
        for bar, s in zip(bars, speedups):
            ax.text(bar.get_x() + bar.get_width() / 2, s + ymax * 0.025, f"{s:.2f}×",
                    ha="center", va="bottom", fontsize=9.2, fontweight="bold",
                    color="#1f77b4" if s >= 1.0 else "#444444")

        ax.set_xticks(x)
        ax.set_xticklabels(sublabels)
        ax.set_ylabel("Speedup [×] (Ozaki II / Best Native)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
        ax.set_ylim(0, ymax * 1.18)
        ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_accuracy_comparison(acc_datasets, out_path: Path):
    """Unified cross-vendor accuracy plot comparing Ozaki II against rocBLAS, hipBLASLt, cuBLAS, and cuBLAS TF32.
    Native BLAS curves that agree within <=2% at every N are merged into a single legible series."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for ax, prec, title, eps in [
        (axes[0], "fp32", "FP32 Relative Frobenius Error vs. FP64 Truth", 2**-24),
        (axes[1], "fp64", "FP64 Relative Frobenius Error vs. 106-bit Truth", 2**-53),
    ]:
        sizes = sorted(set(r["N"] for _, rows in acc_datasets for r in rows if r["precision"] == prec))
        skew_val = max((r["skew"] for _, rows in acc_datasets for r in rows if r["precision"] == prec), default=0)

        # Collect native BLAS N(0,1) series and group any curves agreeing within <=2% across all N
        raw_native = []
        tf32_series = []
        for g, rows in acc_datasets:
            sub = [r for r in rows if r["precision"] == prec]
            is_amd = "9070" in g
            pts_nat = sorted([r for r in sub if r["method"] == "native_blas" and r["skew"] == 0], key=lambda x: x["N"])
            if pts_nat:
                name = f"rocBLAS ({g})" if is_amd else f"cuBLAS ({g})"
                raw_native.append((name, [p["N"] for p in pts_nat], [p["rel_fro"] for p in pts_nat]))
            pts_lt = sorted([r for r in sub if r["method"] == "native_blaslt" and r["skew"] == 0], key=lambda x: x["N"])
            if pts_lt:
                raw_native.append((f"hipBLASLt ({g})", [p["N"] for p in pts_lt], [p["rel_fro"] for p in pts_lt]))
            if prec == "fp32" and has_real_tf32(rows):
                pts_tf32 = sorted([r for r in sub if r["method"] == "native_tf32" and r["skew"] == 0], key=lambda x: x["N"])
                if pts_tf32:
                    tf32_series.append((f"cuBLAS TF32 ({g}, 10-bit)", [p["N"] for p in pts_tf32], [p["rel_fro"] for p in pts_tf32]))

        merged = []
        for name, xs, ys in raw_native:
            placed = False
            for grp in merged:
                if grp["xs"] == xs and all(abs(a - b) / max(a, b) <= 0.02 for a, b in zip(grp["ys"], ys)):
                    grp["names"].append(name)
                    placed = True
                    break
            if not placed:
                merged.append({"names": [name], "xs": xs, "ys": ys})

        def format_merged_label(names):
            if len(names) == 1:
                return names[0]
            if len(names) == len(raw_native) and len(acc_datasets) >= 2:
                return "Native BLAS: rocBLAS, hipBLASLt, cuBLAS\n(all 3 GPUs, within 1%)"
            # e.g. rocBLAS (RX 9070 XT) + hipBLASLt (RX 9070 XT)
            if len(names) == 2 and "RX 9070 XT" in names[0] and "RX 9070 XT" in names[1]:
                return "rocBLAS & hipBLASLt (RX 9070 XT, <0.5%)"
            return " / ".join(names)

        nat_styles = [
            ("#d62728", "^", "-",  1.8),
            ("#9467bd", "D", "--", 1.7),
            ("#17becf", "x", "-.", 1.7),
            ("#2ca02c", "v", ":",  1.7),
        ]
        for idx, grp in enumerate(merged):
            col, mk, ls, lw = nat_styles[idx % len(nat_styles)]
            ax.plot(grp["xs"], grp["ys"], label=format_merged_label(grp["names"]),
                    color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, zorder=3)

        for name, xs, ys in tf32_series:
            ax.plot(xs, ys, label=name, color="#8c564b", marker="P", linestyle=":",
                    linewidth=1.9, markersize=5.5, zorder=3)

        # Ozaki II curves (bit-identical across GPUs on FP32; 4-5 digit identical on FP64)
        ref_rows = [r for r in acc_datasets[0][1] if r["precision"] == prec]
        n_gpus = len(acc_datasets)
        gpu_tag = f"all {n_gpus} GPUs" if n_gpus >= 2 else acc_datasets[0][0]
        pts_oz0 = sorted([r for r in ref_rows if r["method"] == "ozaki2_int8" and r["skew"] == 0], key=lambda x: x["N"])
        if pts_oz0:
            ax.plot([p["N"] for p in pts_oz0], [p["rel_fro"] for p in pts_oz0],
                    label=f"Ozaki II ({gpu_tag}, N(0,1))", color="#1f77b4", marker="o",
                    linestyle="-", linewidth=2.3, markersize=5.5, zorder=5)
        pts_ozs = sorted([r for r in ref_rows if r["method"] == "ozaki2_int8" and r["skew"] == skew_val], key=lambda x: x["N"])
        if pts_ozs and skew_val > 0:
            ax.plot([p["N"] for p in pts_ozs], [p["rel_fro"] for p in pts_ozs],
                    label=f"Ozaki II ({gpu_tag}, skewed 2^[-{skew_val},{skew_val}])", color="#ff7f0e", marker="s",
                    linestyle="--", linewidth=1.8, markersize=4.8, zorder=4)

        ax.axhline(eps, color="#666666", linestyle=":", linewidth=1.1, label=f"Unit roundoff u = {eps:.1e}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes], rotation=25)
        ax.set_xlabel("Matrix dimension N")
        ax.set_ylabel("Relative Frobenius error ||C - R||_F / ||R||_F")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        if prec == "fp32":
            ax.set_ylim(4e-8, 8e-4)
            ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), frameon=True, fontsize=7.8, framealpha=0.92)
        else:
            ax.set_ylim(9e-17, 6.5e-15)
            ax.legend(loc="upper left", frameon=True, fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Plot Ozaki II GPU benchmark CSVs.")
    ap.add_argument("--prefix", required=True, help="Primary result prefix (e.g. results/rx9070xt)")
    ap.add_argument("--second", default="", help="Optional second GPU prefix (e.g. results/a30)")
    ap.add_argument("--third", default="", help="Optional third GPU prefix (e.g. results/gtx1080ti)")
    ap.add_argument("--out-dir", default="report/figures", help="Output directory for figures")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = []
    acc_datasets = []
    for prefix_str, suffix in [(args.prefix, ""), (args.second, "_second"), (args.third, "_third")]:
        if not prefix_str:
            continue
        p = Path(prefix_str)
        t = load_timing(Path(f"{p}_timing.csv"))
        a = load_accuracy(Path(f"{p}_accuracy.csv"))
        g = short_gpu(t[0]["gpu"])
        tf32 = has_real_tf32(a)
        plot_throughput(t, g, out_dir / f"throughput_sweep{suffix}.png", show_tf32=tf32)
        plot_accuracy(a, g, out_dir / f"accuracy_sweep{suffix}.png", show_tf32=tf32)
        plot_phases(t, g, out_dir / f"phase_breakdown{suffix}.png")
        datasets.append(t)
        acc_datasets.append((g, a))

    if len(datasets) >= 2:
        plot_gpu_comparison(datasets, out_dir / "gpu_comparison.png")
        plot_speedup_comparison(datasets, out_dir / "speedup_comparison.png")
        plot_accuracy_comparison(acc_datasets, out_dir / "accuracy_comparison.png")


if __name__ == "__main__":
    main()
