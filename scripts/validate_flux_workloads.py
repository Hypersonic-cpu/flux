#!/usr/bin/env python3
"""Run the requested two-GPU Flux functional validation matrix.

The runner intentionally does not enable any profiler or benchmark tuning mode.
It captures each torchrun invocation in memory, reports the useful result lines,
and continues to independent cases after a failure.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from shlex import join as shell_join
from typing import Iterable, Sequence


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TORCHRUN = ["torchrun", "--standalone", "--nproc_per_node=2"]
M_DENSE = [8, 1024, 4096, 8192, 16384]
M_MOE_RS = [64, 8192, 32768, 65536, 131072]
S_MOE = [1, 128, 512, 1024, 2048]


@dataclass(frozen=True)
class Case:
    family: str
    model: str
    shape: str
    args: tuple[str, ...]


def dense_ag_cases() -> Iterable[Case]:
    shapes = [
        ("Seed-OSS-36B TP input projection", 12288, 5120),
        ("Seed-OSS-36B Dense MLP gate+up", 55296, 5120),
        ("Qwen3-30B-A3B", 5120, 2048),
        ("Qwen3-235B-A22B", 9216, 4096),
        ("DeepSeek-V4-Flash", 8192, 4096),
        ("DeepSeek-V4-Flash shared-expert gate+up", 4096, 4096),
    ]
    for model, n, k in shapes:
        for m in M_DENSE:
            yield Case(
                "A TP Dense AllGather+GEMM",
                model,
                f"M={m}, N={n}, K={k}, dtype=bfloat16, ring1d",
                (
                    "test/python/ag_gemm/test_ag_kernel.py",
                    str(m),
                    str(n),
                    str(k),
                    "--dtype",
                    "bfloat16",
                    "--ring_mode",
                    "ring1d",
                    "--warmup",
                    "5",
                    "--iters",
                    "10",
                ),
            )


def dense_rs_cases() -> Iterable[Case]:
    shapes = [
        ("Seed-OSS-36B TP output projection", 5120, 10240),
        ("Seed-OSS-36B Dense MLP down", 5120, 27648),
        ("Qwen3-30B-A3B", 2048, 4096),
        ("Qwen3-235B-A22B", 4096, 8192),
        ("DeepSeek-V4-Flash", 4096, 8192),
        ("DeepSeek-V4-Flash shared-expert down", 4096, 2048),
    ]
    for model, n, k in shapes:
        for m in M_DENSE:
            yield Case(
                "B TP Dense GEMM+ReduceScatter",
                model,
                f"M={m}, N={n}, K={k}, dtype=bfloat16, ring1d",
                (
                    "test/python/gemm_rs/test_gemm_rs.py",
                    str(m),
                    str(n),
                    str(k),
                    "--dtype",
                    "bfloat16",
                    "--ring_mode",
                    "ring1d",
                    "--use_1d_ring",
                    "--warmup",
                    "5",
                    "--iters",
                    "10",
                ),
            )


def moe_ag_cases() -> Iterable[Case]:
    shapes = [
        ("Qwen3-30B-A3B", 2048, 768, 8, 128),
        ("Qwen3-235B-A22B", 4096, 1536, 8, 128),
        ("DeepSeek-V4-Flash", 4096, 2048, 6, 256),
    ]
    for model, h, ffn, topk, g in shapes:
        for s in S_MOE:
            yield Case(
                "C MoE AllGather+Scatter+GroupedGEMM",
                model,
                f"B=8, S={s}, H={h}, ffn_hidden_size={ffn}, topk={topk}, G={g}, E=2, dtype=bfloat16",
                (
                    "test/python/moe_ag_scatter/test_moe_ag.py",
                    "--B",
                    "8",
                    "--S",
                    str(s),
                    "--H",
                    str(h),
                    "--ffn_hidden_size",
                    str(ffn),
                    "--topk",
                    str(topk),
                    "--G",
                    str(g),
                    "-E",
                    "2",
                    "--dtype",
                    "bfloat16",
                    "--ring_mode",
                    "ring1d",
                    "--warmup_iters",
                    "5",
                    "--iters",
                    "10",
                ),
            )


def moe_rs_cases() -> Iterable[Case]:
    shapes = [
        ("Qwen3-30B-A3B", 2048, 768, 128, 8),
        ("Qwen3-235B-A22B", 4096, 1536, 128, 8),
        ("DeepSeek-V4-Flash", 4096, 2048, 256, 6),
    ]
    for model, n, k, g, topk in shapes:
        for m in M_MOE_RS:
            yield Case(
                "D MoE Gather+ReduceScatter",
                model,
                f"M={m}, N={n}, K={k}, G={g}, topk={topk}, E=2, T=1, dtype=bfloat16",
                (
                    "test/python/moe_gather_rs/test_moe_gather_rs.py",
                    "-M",
                    str(m),
                    "-N",
                    str(n),
                    "-K",
                    str(k),
                    "-G",
                    str(g),
                    "-E",
                    "2",
                    "-T",
                    "1",
                    "--topk",
                    str(topk),
                    "--dtype",
                    "bfloat16",
                    "--warmup_iters",
                    "5",
                    "--iters",
                    "10",
                ),
            )


def smoke_cases() -> list[Case]:
    return [
        next(dense_ag_cases()),
        next(dense_rs_cases()),
        next(moe_ag_cases()),
        next(moe_rs_cases()),
    ]


def full_cases() -> list[Case]:
    return [
        *dense_ag_cases(),
        *dense_rs_cases(),
        *moe_ag_cases(),
        *moe_rs_cases(),
    ]


def meaningful_lines(output: str) -> list[str]:
    keys = (
        "flux check passed",
        "flux and torch matches",
        "flux vs torch bitwise check passed",
        "flux vs torch bitwise check failed",
        "flux check failed",
        "flux and torch not matches",
        "not bitwise match",
        "bitwise match",
        "all close",
        "flux  #",
        "flux #",
        "WARNING",
        "Warning",
        "warning",
        "Traceback",
        "RuntimeError",
        "AssertionError",
        "ValueError",
        "CUDA error",
        "NCCL error",
        "ChildFailedError",
        "ERROR",
        "FATAL",
    )
    lines: list[str] = []
    seen: set[str] = set()
    for raw in output.splitlines():
        line = raw.strip()
        if line and any(key in line for key in keys) and line not in seen:
            seen.add(line)
            lines.append(line)
    return lines


def first_error(output: str) -> str:
    error_keys = (
        "Traceback",
        "RuntimeError",
        "AssertionError",
        "ValueError",
        "CUDA error",
        "NCCL error",
        "ChildFailedError",
        "ERROR",
        "FATAL",
        "failed",
        "FAIL",
    )
    lines = output.splitlines()
    for index, raw in enumerate(lines):
        if any(key in raw for key in error_keys):
            context = [x.strip() for x in lines[max(0, index - 1) : index + 3] if x.strip()]
            return " | ".join(context)
    tail = [x.strip() for x in lines[-3:] if x.strip()]
    return " | ".join(tail) if tail else "no output"


def kill_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)


def run_case(case: Case, timeout_seconds: int) -> bool:
    command = TORCHRUN + list(case.args)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "6,7"
    env["OMP_NUM_THREADS"] = "1"
    print(f"\nCASE {case.family} | {case.model} | {case.shape}", flush=True)
    print(f"COMMAND {shell_join(command)}", flush=True)
    start = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        output_bytes, _ = process.communicate(timeout=timeout_seconds)
        return_code = process.returncode
    except subprocess.TimeoutExpired:
        kill_process_group(process)
        output_bytes, _ = process.communicate()
        return_code = 124
        output_bytes += b"\nVALIDATION TIMEOUT after %d seconds\n" % timeout_seconds
    output = output_bytes.decode("utf-8", errors="replace")
    elapsed = time.monotonic() - start
    lines = meaningful_lines(output)
    has_correctness = any(
        marker in output
        for marker in (
            "flux check passed",
            "flux and torch matches",
            "flux vs torch bitwise check passed",
        )
    )
    passed = return_code == 0 and has_correctness
    status = "PASS" if passed else "FAIL"
    print(f"RESULT {status} | rc={return_code} | elapsed={elapsed:.1f}s", flush=True)
    for line in lines:
        print(f"DETAIL {line}", flush=True)
    if not passed:
        print(f"FIRST_ERROR {first_error(output)}", flush=True)
    return passed


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "full", "all"), nargs="?", default="all")
    parser.add_argument("--timeout", type=int, default=900, help="per-case timeout in seconds")
    args = parser.parse_args(argv)

    if args.stage == "smoke":
        cases = smoke_cases()
    elif args.stage == "full":
        cases = full_cases()
    else:
        cases = [*smoke_cases(), *full_cases()]

    print(f"VALIDATION_ROOT {ROOT}", flush=True)
    print("CUDA_VISIBLE_DEVICES=6,7", flush=True)
    print("torchrun --standalone --nproc_per_node=2", flush=True)
    print(f"CASES {len(cases)}", flush=True)
    passed = 0
    for case in cases:
        if run_case(case, args.timeout):
            passed += 1
    failed = len(cases) - passed
    print(f"SUMMARY passed={passed} failed={failed} total={len(cases)}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
