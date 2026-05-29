# SPDX-License-Identifier: Apache-2.0
"""Nsys + Ncu capture for the fast_infer_moe kernel.

One-command workflow: collects an nsys timeline and an ncu kernel report
for a list of M values, then summarizes both side-by-side.

Each (M, routing) case is wrapped in NVTX ranges so the reports can
attribute kernels and metrics back to the input shape:

    fast_infer_moe/
        M{M}_{routing}_region/
            M{M}_{routing}_iter{i}/
                ...kernels...

Usage::

    # Collect both reports + write summary.txt
    python -m test.kernel.fast_infer_moe.bench_profile \
        --model qwen3_next_80b_tp4 --m-values 1,64,1024 --cuda-graphs \
        --output-dir ./profile_out

    # Skip ncu (hosts without GPU profiling permission)
    python -m test.kernel.fast_infer_moe.bench_profile \
        --model deepseek_v3_tp8 --m-values 1,64,1024 --cuda-graphs \
        --output-dir ./profile_out --skip-ncu

    # Just re-summarize existing reports
    python -m test.kernel.fast_infer_moe.bench_profile \
        --summarize ./profile_out/fast_infer_moe.nsys-rep \
        --ncu-rep   ./profile_out/fast_infer_moe.ncu-rep
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sqlite3
import subprocess
import sys

import torch
import torch.cuda.nvtx as nvtx

from test.test_utils import MODELS, block_shape_for_scheme, make_test_data


# ============================================================
# NVTX-annotated workload
# ============================================================

def run_workload(model_name: str, m_values, routings, warmup: int, iters: int,
                 cuda_graphs: bool, use_torch_op: bool) -> None:
    """Execute a profiling workload with NVTX annotations.

    nsys / ncu wrap this in a subprocess; the NVTX tags let the
    summary parser attribute kernels back to (M, routing).
    """
    m = MODELS[model_name]
    E, N, K, top_k = m["E"], m["N"], m["K"], m["top_k"]
    scheme = m["scheme"]
    activation = m["activation"]
    block_shape = block_shape_for_scheme(scheme)
    bn = block_shape[0] if block_shape else 0
    bk = block_shape[1] if block_shape else 0
    per_act_token = block_shape is not None
    device = torch.device("cuda")

    # Side-effect import: registers torch.ops.fast_infer_moe.fast_infer_moe_forward.
    import fast_infer.ops.fast_fp8_moe  # noqa: F401  -- registers torch op
    from fast_infer.kernels.fast_infer_moe import launch
    from fast_infer.ops.fast_fp8_moe import kernel_configs

    nvtx.range_push("fast_infer_moe")  # top-level domain for ncu --nvtx-include
    for M in m_values:
        for routing in routings:
            tag = f"M{M}_{routing}"
            hidden, w13, w2, w13s, w2s, tids, tw = make_test_data(
                M, E, N, K, top_k, device, routing=routing, scheme=scheme,
            )
            if use_torch_op:
                # Exercise the registered torch op (config lookup happens inside).
                def fn():
                    return torch.ops.fast_infer_moe.fast_infer_moe_forward(
                        hidden, w13, w2, tw, tids, w13s, w2s,
                        E, N, K, -1, activation, bn, bk, per_act_token,
                    )
            else:
                # Direct kernel launch with explicit config (no op-layer indirection).
                cfg = kernel_configs.get_config(M, E, N, K, top_k, block_shape=block_shape)
                smp = kernel_configs.get_sitl_max_pairs(E, N, K, top_k)
                omm = kernel_configs.get_overlap_min_m(E, N, K, top_k)
                kw = dict(
                    config=cfg, sitl_max_pairs=smp, overlap_min_m=omm,
                    activation=activation, block_shape=block_shape,
                    per_act_token=per_act_token,
                )

                def fn():
                    return launch(hidden, w13, w2, tw, tids, w13s, w2s, E, N, K, **kw)

            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()

            if cuda_graphs:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, capture_error_mode="relaxed"):
                    fn()
                torch.cuda.synchronize()
                runner = g.replay
            else:
                runner = fn

            nvtx.range_push(f"{tag}_region")
            for i in range(iters):
                nvtx.range_push(f"{tag}_iter{i}")
                runner()
                torch.cuda.synchronize()
                nvtx.range_pop()
            nvtx.range_pop()
    nvtx.range_pop()


# ============================================================
# nsys parsing
# ============================================================

def _case_sort_key(case: str):
    m = re.match(r"M(\d+)_(.*)", case)
    return (int(m.group(1)), m.group(2)) if m else (10**9, case)


def _sqlite_iter_traces(sqlite_path: str):
    """Return ``{case_tag: [kernel events]}`` for the median-duration iter per case.

    case_tag is e.g. ``"M1_uniform"``; events are ``{name, start_ns, duration_ns, stream}``.
    """
    db = sqlite3.connect(sqlite_path)
    try:
        regs = db.execute(
            "SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE ? ORDER BY start",
            ("M%_iter%",),
        ).fetchall()
        by_case: dict = {}
        for text, s, e in regs:
            base = text.rsplit("_iter", 1)[0]
            by_case.setdefault(base, []).append((s, e))

        result: dict = {}
        for case, iters in by_case.items():
            iters_sorted = sorted(iters, key=lambda x: x[1] - x[0])
            pick_s, pick_e = iters_sorted[len(iters_sorted) // 2]
            rows = db.execute("""
                SELECT s.value, k.start, k.end, k.streamId
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.demangledName = s.id
                WHERE k.start >= ? AND k.start < ?
                ORDER BY k.start
            """, (pick_s, pick_e)).fetchall()
            result[case] = [
                {"name": n, "start_ns": ks, "duration_ns": ke - ks, "stream": st}
                for (n, ks, ke, st) in rows
            ]
        return result
    finally:
        db.close()


def _sqlite_per_case_totals(sqlite_path: str):
    """Return ``{case_tag: {n_iters, wall_us_med, wall_us_min, wall_us_p99}}``."""
    db = sqlite3.connect(sqlite_path)
    try:
        rows = db.execute(
            "SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE ? ORDER BY start",
            ("M%_iter%",),
        ).fetchall()
        by_case: dict = {}
        for text, s, e in rows:
            base = text.rsplit("_iter", 1)[0]
            by_case.setdefault(base, []).append((e - s) / 1000)
        return {
            case: {
                "n_iters": len(durs),
                "wall_us_med": sorted(durs)[len(durs) // 2],
                "wall_us_min": min(durs),
                "wall_us_p99": sorted(durs)[min(int(len(durs) * 0.99), len(durs) - 1)],
            }
            for case, durs in by_case.items()
        }
    finally:
        db.close()


def format_nsys(nsys_rep: str) -> str:
    sqlite_path = nsys_rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(sqlite_path):
        return f"ERROR: {sqlite_path} not found. Run nsys with --export sqlite.\n"
    try:
        from tabulate import tabulate
    except ImportError:
        return "ERROR: install `tabulate` to format nsys reports (pip install tabulate).\n"

    traces = _sqlite_iter_traces(sqlite_path)
    totals = _sqlite_per_case_totals(sqlite_path)

    lines = []
    lines.append("=" * 92)
    lines.append(f"  NSYS SUMMARY  ({os.path.basename(nsys_rep)})")
    lines.append("=" * 92)

    hdr = ["case", "n_iters", "wall_min µs", "wall_med µs", "wall_p99 µs", "kernel_total µs"]
    rows = []
    for case in sorted(traces.keys(), key=_case_sort_key):
        t = totals.get(case, {})
        k_total = sum(ev["duration_ns"] for ev in traces[case]) / 1000
        rows.append([
            case,
            t.get("n_iters", 0),
            f"{t.get('wall_us_min', 0):.1f}",
            f"{t.get('wall_us_med', 0):.1f}",
            f"{t.get('wall_us_p99', 0):.1f}",
            f"{k_total:.1f}",
        ])
    lines.append("")
    lines.append(tabulate(rows, headers=hdr, tablefmt="grid", stralign="right"))

    for case in sorted(traces.keys(), key=_case_sort_key):
        events = traces[case]
        if not events:
            continue
        lines.append("")
        lines.append(f"  Timeline: {case}  (median iter, {len(events)} kernels)")
        t0 = events[0]["start_ns"]
        span = max(e["start_ns"] + e["duration_ns"] for e in events) - t0
        BAR = 50
        t_rows = []
        for ev in events:
            rs = (ev["start_ns"] - t0) / span if span else 0
            re_ = (ev["start_ns"] + ev["duration_ns"] - t0) / span if span else 0
            cs = int(rs * BAR)
            ce = min(max(cs + 1, int(re_ * BAR)), BAR)
            bar = " " * cs + "█" * (ce - cs) + " " * (BAR - ce)
            t_rows.append([ev["name"], f"s{ev['stream']}",
                           f"|{bar}|", f"{ev['duration_ns'] / 1000:.1f} µs"])
        lines.append(tabulate(
            t_rows,
            headers=["kernel", "stream", f"timeline (0->{span/1000:.0f}µs)", "dur"],
            tablefmt="plain", stralign="left",
        ))

    return "\n".join(lines) + "\n"


# ============================================================
# ncu parsing
# ============================================================

_NCU_METRIC_MAP = {
    "Duration (us)":     ("GPU Speed Of Light Throughput", "Duration"),
    "SM throughput %":   ("GPU Speed Of Light Throughput", "Compute (SM) Throughput"),
    "Mem throughput %":  ("GPU Speed Of Light Throughput", "Memory Throughput"),
    "DRAM throughput %": ("GPU Speed Of Light Throughput", "DRAM Throughput"),
    "L1 hit %":          ("Memory Workload Analysis", "L1/TEX Hit Rate"),
    "L2 hit %":          ("Memory Workload Analysis", "L2 Hit Rate"),
    "Occupancy %":       ("Occupancy", "Achieved Occupancy"),
    "IPC":               ("Compute Workload Analysis", "Executed Ipc Active"),
    "Registers/Thread":  ("Launch Statistics", "Registers Per Thread"),
    "DRAM GB/s":         ("Memory Workload Analysis", "Memory Throughput"),
    "Shared Mem (KB)":   ("Launch Statistics", "Static Shared Memory Per Block"),
}


def _parse_ncu_csv(ncu_rep: str):
    cmd = [
        "ncu", "--csv", "--print-summary", "per-kernel",
        "--print-nvtx-rename", "kernel",
        "--import", ncu_rep,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout:
        return []
    reader = csv.DictReader(io.StringIO(r.stdout))
    kernels: dict = {}
    for row in reader:
        kname_full = row.get("Kernel Name", "").strip('"')
        if "/" in kname_full:
            nvtx_ctx, kname = kname_full.rsplit("/", 1)
        else:
            nvtx_ctx, kname = "", kname_full
        key = (nvtx_ctx, kname)
        if key not in kernels:
            kernels[key] = {
                "nvtx": nvtx_ctx, "kernel": kname,
                "block": row.get("Block Size", ""),
                "grid": row.get("Grid Size", ""),
            }
        section = row.get("Section Name", "")
        metric = row.get("Metric Name", "")
        unit = row.get("Metric Unit", "")
        value = row.get("Average", "") or row.get("Metric Value", "")
        try:
            kernels[key][(section, metric)] = (float(value.replace(",", "")), unit)
        except (ValueError, AttributeError):
            kernels[key][(section, metric)] = (value, unit)
    return list(kernels.values())


def _to_gbps(value, unit):
    if unit == "Tbyte/s":
        return value * 1000
    if unit == "Gbyte/s":
        return value
    if unit == "Mbyte/s":
        return value / 1000
    return value


def format_ncu(ncu_rep: str) -> str:
    if not os.path.exists(ncu_rep):
        return f"\nNCU report not found: {ncu_rep}\n"
    try:
        from tabulate import tabulate
    except ImportError:
        return "\nERROR: install `tabulate` to format ncu reports (pip install tabulate).\n"
    kernels = _parse_ncu_csv(ncu_rep)
    if not kernels:
        return f"\nNCU: no data in {ncu_rep} (try --set detailed)\n"

    merged = {}
    for k in kernels:
        nvtx = re.sub(r"_iter\d+", "", k.get("nvtx", ""))
        if nvtx and not nvtx.startswith("M"):
            continue
        key = (nvtx, k["kernel"])
        if key not in merged:
            merged[key] = k.copy()
            merged[key]["nvtx"] = nvtx or "(aggregate)"
    ordered = sorted(merged.values(), key=lambda r: (_case_sort_key(r["nvtx"]), r["kernel"]))

    cols = ["Duration µs", "SM %", "Mem %", "DRAM %",
            "L1 hit %", "L2 hit %", "Occ %", "IPC", "Regs", "DRAM GB/s"]
    col_keys = {
        "Duration µs":   "Duration (us)",
        "SM %":          "SM throughput %",
        "Mem %":         "Mem throughput %",
        "DRAM %":        "DRAM throughput %",
        "L1 hit %":      "L1 hit %",
        "L2 hit %":      "L2 hit %",
        "Occ %":         "Occupancy %",
        "IPC":           "IPC",
        "Regs":          "Registers/Thread",
        "DRAM GB/s":     "DRAM GB/s",
    }
    hdr = ["case", "kernel"] + cols + ["block", "grid"]
    rows = []
    for k in ordered:
        r = [k["nvtx"], k["kernel"][:40]]
        for c in cols:
            sec_metric = _NCU_METRIC_MAP[col_keys[c]]
            entry = k.get(sec_metric)
            if entry is None:
                r.append("-")
                continue
            v, unit = entry if isinstance(entry, tuple) else (entry, "")
            if not isinstance(v, (int, float)):
                r.append("-")
                continue
            if c == "DRAM GB/s":
                v = _to_gbps(v, unit)
            r.append(f"{v:.2f}")
        r += [str(k.get("block", "")), str(k.get("grid", ""))]
        rows.append(r)

    lines = []
    lines.append("")
    lines.append("=" * 92)
    lines.append(f"  NCU SUMMARY  ({os.path.basename(ncu_rep)})")
    lines.append("=" * 92)
    lines.append("  All metrics from ncu --set detailed. Durations are per-invocation under")
    lines.append("  ncu instrumentation (slightly higher than nsys due to counter flushing).")
    lines.append("")
    lines.append(tabulate(rows, headers=hdr, tablefmt="grid", stralign="right"))
    return "\n".join(lines) + "\n"


# ============================================================
# Orchestrator
# ============================================================

def _collect_and_summarize(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    nsys_rep = os.path.join(args.output_dir, "fast_infer_moe.nsys-rep")
    ncu_rep = os.path.join(args.output_dir, "fast_infer_moe.ncu-rep")
    summary = os.path.join(args.output_dir, "summary.txt")

    # Re-invoke this module in --workload mode under the profiler.
    base_cmd = [
        sys.executable, "-m", "test.kernel.fast_infer_moe.bench_profile",
        "--workload",
        "--model", args.model,
        "--m-values", args.m_values,
        "--routing", args.routing,
        "--warmup", str(args.warmup),
        "--output-dir", args.output_dir,  # required but unused in workload mode
    ]
    if args.cuda_graphs:
        base_cmd.append("--cuda-graphs")
    if args.use_torch_op:
        base_cmd.append("--use-torch-op")

    print(f"[1/3] nsys -> {nsys_rep}")
    nsys_cmd = [
        "nsys", "profile",
        "-o", nsys_rep.replace(".nsys-rep", ""),
        "--export", "sqlite",
        "-t", "cuda,nvtx",
        "--cuda-graph-trace=node",
        "-f", "true",
    ] + base_cmd + ["--iters", str(args.iters)]
    r = subprocess.run(nsys_cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"nsys failed: {r.stderr[-500:]}", file=sys.stderr)
        return

    if not args.skip_ncu:
        print(f"[2/3] ncu -> {ncu_rep}")
        ncu_iters = min(args.iters, 3)
        ncu_cmd = [
            "ncu",
            "--set", "detailed",
            "--csv",
            "--kernel-name-base", "demangled",
            "--nvtx", "--nvtx-include", "fast_infer_moe/",
            "--kernel-name", "regex:fast_infer_moe_unified_kernel|_fused_route_quant",
            "-f", "-o", ncu_rep,
        ] + base_cmd + ["--iters", str(ncu_iters)]
        r = subprocess.run(ncu_cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"ncu failed (check profiling perms): {r.stderr[-500:]}", file=sys.stderr)

    print(f"[3/3] writing summary -> {summary}")
    out = format_nsys(nsys_rep)
    if not args.skip_ncu and os.path.exists(ncu_rep):
        out += format_ncu(ncu_rep)
    with open(summary, "w") as f:
        f.write(out)
    print(out)
    print(f"\nartifacts in {args.output_dir}/:")
    for name in sorted(os.listdir(args.output_dir)):
        print(f"  {name}")


# ============================================================
# CLI
# ============================================================

def main() -> None:
    p = argparse.ArgumentParser(
        description="Nsys + Ncu capture for the fast_infer_moe kernel.",
    )
    p.add_argument("--model", choices=list(MODELS.keys()), required=True)
    p.add_argument("--m-values", default="1,64,1024",
                   help="Comma-separated M values")
    p.add_argument("--routing", default="uniform",
                   help="Comma-separated routing types")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20,
                   help="iters for nsys (ncu auto-uses min(iters, 3))")
    p.add_argument("--cuda-graphs", action="store_true",
                   help="Capture+replay each case via CUDA graphs")
    p.add_argument("--output-dir", default=None,
                   help="Output dir for .nsys-rep / .ncu-rep / summary.txt")
    p.add_argument("--skip-ncu", action="store_true",
                   help="Skip ncu (nsys-only report)")
    p.add_argument("--use-torch-op", action="store_true",
                   help="Profile through torch.ops.fast_infer_moe.fast_infer_moe_forward "
                        "(matches the production vLLM call path) instead of direct launch().")
    p.add_argument("--workload", action="store_true",
                   help="Internal: just execute the NVTX-tagged workload "
                        "(invoked by the nsys/ncu subprocess wrapper)")
    p.add_argument("--summarize", metavar="NSYS_REP",
                   help="Skip collection, just summarize an existing .nsys-rep")
    p.add_argument("--ncu-rep", default=None,
                   help="Path to .ncu-rep when using --summarize")
    args = p.parse_args()

    if args.workload:
        run_workload(
            args.model,
            [int(x) for x in args.m_values.split(",")],
            args.routing.split(","),
            args.warmup, args.iters,
            args.cuda_graphs, args.use_torch_op,
        )
        print("DONE")
        return

    if args.summarize:
        out = format_nsys(args.summarize)
        if args.ncu_rep:
            out += format_ncu(args.ncu_rep)
        print(out)
        return

    if args.output_dir is None:
        p.error("--output-dir is required for collection mode "
                "(omit only with --summarize or --workload)")
    _collect_and_summarize(args)


if __name__ == "__main__":
    main()
