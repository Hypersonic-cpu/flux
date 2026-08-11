#!/usr/bin/env python3
"""Validate and four-pass profile the Flux workload matrix on 8xH100.

Each case first runs its short correctness command.  Passing cases are then
handed to metric_collection's four-pass NSYS/DCGM profiler.  Results are
classified as PASS, PROFILING_OVERFLOW, PROFILING_OTHERERR, or WORKLOAD_FAIL.
Independent cases continue after failures unless --exit-on-fail is supplied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from shlex import join as shell_join
from typing import Iterable, Sequence


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU_IDS = "0,1,2,3,4,5,6,7"
NPROC = 8
VENV_TORCHRUN = Path.home() / ".venvs/flux/bin/torchrun"
TORCHRUN_BIN = os.environ.get("TORCHRUN", str(VENV_TORCHRUN) if VENV_TORCHRUN.is_file() else "torchrun")
TORCHRUN = [TORCHRUN_BIN, "--standalone", f"--nproc_per_node={NPROC}"]
METRIC_ROOT = Path(os.environ.get("METRIC_DIR", str(Path.home() / "Repos/metric_collection")))
PROFILER = METRIC_ROOT / "scripts/profile_flux_4pass.sh"
PROFILE_ITERS_TOKEN = "__PROFILE_ITERS__"
STATUSES = {"PASS", "PROFILING_OVERFLOW", "PROFILING_OTHERERR", "WORKLOAD_FAIL"}
PROFILE_RC = {
    0: "PASS",
    20: "PROFILING_OVERFLOW",
    21: "PROFILING_OTHERERR",
    22: "WORKLOAD_FAIL",
}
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
                f"M={m}, N={n}, K={k}, G={g}, topk={topk}, E=2, T=4, dtype=bfloat16",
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
                    "4",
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
    dense_ag = min(dense_ag_cases(), key=lambda c: int(c.args[1]) * int(c.args[2]) * int(c.args[3]))
    dense_rs = min(dense_rs_cases(), key=lambda c: int(c.args[1]) * int(c.args[2]) * int(c.args[3]))

    def option(case: Case, flag: str) -> int:
        index = case.args.index(flag)
        return int(case.args[index + 1])

    moe_ag = min(
        moe_ag_cases(),
        key=lambda c: option(c, "--B")
        * option(c, "--S")
        * option(c, "--H")
        * option(c, "--ffn_hidden_size")
        * option(c, "--topk"),
    )
    moe_rs = min(
        moe_rs_cases(),
        key=lambda c: option(c, "-M") * option(c, "-N") * option(c, "-K") * option(c, "--topk"),
    )
    return [
        dense_ag,
        dense_rs,
        moe_ag,
        moe_rs,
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


def run_validation(case: Case, timeout_seconds: int, log_path: Path) -> bool:
    command = TORCHRUN + list(case.args)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": GPU_IDS,
            "OMP_NUM_THREADS": "1",
            "NVSHMEM_BOOTSTRAP": "UID",
            "NVSHMEM_DISABLE_CUDA_VMM": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "CUDA_MODULE_LOADING": "LAZY",
            "BYTED_TORCH_BYTECCL": "O0",
            "NCCL_IB_TIMEOUT": "23",
            "NCCL_IB_GID_INDEX": "3",
            "NVSHMEM_IB_GID_INDEX": "3",
            "NVSHMEM_HCA_LIST": "mlx5_bond_0:1",
        }
    )
    print(f"VALIDATE_COMMAND {shell_join(command)}", flush=True)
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
    except KeyboardInterrupt:
        kill_process_group(process)
        process.communicate()
        raise
    output = output_bytes.decode("utf-8", errors="replace")
    log_path.write_text(output, encoding="utf-8")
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
    status = "PASS" if passed else "WORKLOAD_FAIL"
    print(f"VALIDATION {status} | rc={return_code} | elapsed={elapsed:.1f}s", flush=True)
    for line in lines:
        print(f"DETAIL {line}", flush=True)
    if not passed:
        print(f"FIRST_ERROR {first_error(output)}", flush=True)
    return passed


def profiling_command(case: Case) -> list[str]:
    args = list(case.args)
    try:
        index = args.index("--iters")
    except ValueError as exc:
        raise ValueError(f"case has no --iters argument: {case}") from exc
    if index + 1 >= len(args):
        raise ValueError(f"case has no value after --iters: {case}")
    args[index + 1] = PROFILE_ITERS_TOKEN
    return TORCHRUN + args


def case_slug(index: int, case: Case) -> str:
    model = re.sub(r"[^A-Za-z0-9]+", "-", case.model).strip("-").lower()[:42]
    digest = hashlib.sha1(repr(case.args).encode()).hexdigest()[:8]
    family = case.family.split()[0].lower()
    return f"{index:03d}-{family}-{model}-{digest}"


def read_profile_status(case_dir: Path, return_code: int) -> tuple[str, dict[str, object]]:
    status_file = case_dir / "profile_status.json"
    payload: dict[str, object] = {}
    if status_file.is_file():
        try:
            payload = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
    status = str(payload.get("status", ""))
    if status not in STATUSES:
        status = PROFILE_RC.get(return_code, "PROFILING_OTHERERR")
    return status, payload


@dataclass
class ProfileHandle:
    case_dir: Path
    process: subprocess.Popen[bytes]
    reader: threading.Thread
    started: float
    deadline: float


def _drain_profile_output(process: subprocess.Popen[bytes], log_path: Path) -> None:
    assert process.stdout is not None
    with log_path.open("wb") as handle:
        for line in iter(process.stdout.readline, b""):
            handle.write(line)
            handle.flush()
            text = line.decode("utf-8", errors="replace").strip()
            if text.startswith(("GPU_RESOURCE_RELEASED", "FINAL_STATUS")):
                print(text, flush=True)


def start_profile_case(case: Case, case_dir: Path, timeout_seconds: int, tag: str) -> ProfileHandle:
    workload = profiling_command(case)
    command = [str(PROFILER), "--", *workload]
    env = os.environ.copy()
    env.update(
        {
            "FLUX_DIR": ROOT,
            "METRIC_DIR": str(METRIC_ROOT),
            "GPU_LIST": GPU_IDS,
            "NPROC": str(NPROC),
            "NSYS_PASS2_GPUS": "0",
            "NSYS_PASS3_GPUS": GPU_IDS,
            "DCGM_GPUS": GPU_IDS,
            "START_POSTPROCESS": "0",
            "RUN_ROOT": str(case_dir),
            "TAG": tag,
        }
    )
    print(f"PROFILE_COMMAND {shell_join(command)}", flush=True)
    start = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=METRIC_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    reader = threading.Thread(
        target=_drain_profile_output,
        args=(process, case_dir / "profile_driver.log"),
        name=f"profile-log-{tag}",
        daemon=True,
    )
    reader.start()
    return ProfileHandle(case_dir, process, reader, start, start + timeout_seconds)


def wait_for_gpu_release(handle: ProfileHandle) -> bool:
    marker = handle.case_dir / "gpu_resource_released"
    while True:
        if marker.is_file():
            return True
        if handle.process.poll() is not None:
            return False
        if time.monotonic() >= handle.deadline:
            kill_process_group(handle.process)
            handle.process.wait()
            handle.reader.join()
            return False
        time.sleep(0.2)


def finish_profile_case(handle: ProfileHandle) -> tuple[str, int, float, dict[str, object]]:
    remaining = max(0.0, handle.deadline - time.monotonic())
    try:
        return_code = handle.process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        kill_process_group(handle.process)
        handle.process.wait()
        return_code = 124
        with (handle.case_dir / "profile_driver.log").open("ab") as log:
            log.write(b"\nPROFILING TIMEOUT while joining diagnostics\n")
    handle.reader.join()
    elapsed = time.monotonic() - handle.started
    status, payload = read_profile_status(handle.case_dir, return_code)
    print(f"PROFILE_RESULT {status} | rc={return_code} | elapsed={elapsed:.1f}s", flush=True)
    if status != "PASS":
        output = (handle.case_dir / "profile_driver.log").read_text(encoding="utf-8", errors="replace")
        print(f"PROFILE_ERROR {first_error(output)}", flush=True)
    return status, return_code, elapsed, payload


def write_summaries(output_root: Path, records: list[dict[str, object]]) -> None:
    json_path = output_root / "summary.json"
    csv_path = output_root / "summary.csv"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = [
        "index",
        "status",
        "family",
        "model",
        "shape",
        "case_dir",
        "profile_rc",
        "elapsed_s",
        "pass1_rc",
        "pass2_rc",
        "pass3_rc",
        "pass4_rc",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("stage", choices=("smoke", "full", "all"), nargs="?", default="full")
    parser.add_argument("--timeout", type=int, default=900, help="correctness preflight timeout per case")
    parser.add_argument("--profile-timeout", type=int, default=1800, help="four-pass timeout per case")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--exit-on-fail", action="store_true")
    parser.add_argument("--list", action="store_true", help="list selected cases without using GPUs")
    args = parser.parse_args(argv)

    if args.stage == "smoke":
        cases = smoke_cases()
    else:
        # "all" is retained as a compatibility alias.  It intentionally does
        # not prepend smoke_cases(), which would profile four cases twice.
        cases = full_cases()

    if args.list:
        for index, case in enumerate(cases, 1):
            print(f"{index:03d} {case.family} | {case.model} | {case.shape}")
            print(f"    {shell_join(profiling_command(case))}")
        print(f"CASES {len(cases)}")
        return 0

    if not PROFILER.is_file() or not os.access(PROFILER, os.X_OK):
        parser.error(f"profiler is missing or not executable: {PROFILER}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_root = args.output_root or METRIC_ROOT / "runs" / f"flux_matrix_8xh100__{stamp}"
    output_root.mkdir(parents=True, exist_ok=False)

    print(f"VALIDATION_ROOT {ROOT}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES={GPU_IDS}", flush=True)
    print(f"torchrun --standalone --nproc_per_node={NPROC}", flush=True)
    print(f"CASES {len(cases)}", flush=True)
    print(f"OUTPUT_ROOT {output_root}", flush=True)
    records: list[dict[str, object]] = []
    pending: list[tuple[ProfileHandle, dict[str, object]]] = []

    def apply_result(
        record: dict[str, object],
        result: tuple[str, int, float, dict[str, object]],
    ) -> str:
        status, profile_rc, elapsed, payload = result
        record["status"] = status
        record["profile_rc"] = profile_rc
        record["elapsed_s"] = round(elapsed, 3)
        for pass_no in range(1, 5):
            record[f"pass{pass_no}_rc"] = payload.get(f"pass{pass_no}_rc", "")
        write_summaries(output_root, records)
        print(
            f"RESULT {status} | case={record['index']}/{len(cases)} | output={record['case_dir']}",
            flush=True,
        )
        return status

    try:
        for index, case in enumerate(cases, 1):
            stop_for_failure = False
            for handle, record in list(pending):
                if handle.process.poll() is not None:
                    status = apply_result(record, finish_profile_case(handle))
                    pending.remove((handle, record))
                    stop_for_failure |= args.exit_on_fail and status != "PASS"
            if stop_for_failure:
                print("STOP --exit-on-fail", flush=True)
                break

            slug = case_slug(index, case)
            case_dir = output_root / slug
            case_dir.mkdir()
            record: dict[str, object] = {
                "index": index,
                "status": "WORKLOAD_FAIL",
                "family": case.family,
                "model": case.model,
                "shape": case.shape,
                "case_dir": str(case_dir),
                "profile_rc": "",
                "elapsed_s": 0.0,
                "pass1_rc": "",
                "pass2_rc": "",
                "pass3_rc": "",
                "pass4_rc": "",
            }
            records.append(record)
            print(f"\nCASE {index}/{len(cases)} {case.family} | {case.model} | {case.shape}", flush=True)

            validation_ok = run_validation(case, args.timeout, case_dir / "validation.log")
            if not validation_ok:
                write_summaries(output_root, records)
                print(f"RESULT WORKLOAD_FAIL | case={index}/{len(cases)} | output={case_dir}", flush=True)
                if args.exit_on_fail:
                    print("STOP --exit-on-fail", flush=True)
                    break
                continue

            handle = start_profile_case(case, case_dir, args.profile_timeout, slug)
            pending.append((handle, record))
            released = wait_for_gpu_release(handle)
            if released and not args.exit_on_fail:
                record["status"] = "DIAGNOSTIC_PENDING"
                write_summaries(output_root, records)
                print(f"SCHEDULER_HANDOFF case={index}/{len(cases)} output={case_dir}", flush=True)
                continue

            status = apply_result(record, finish_profile_case(handle))
            pending.remove((handle, record))
            if args.exit_on_fail and status != "PASS":
                print("STOP --exit-on-fail", flush=True)
                break

        print(f"JOINING_RESULTS pending={len(pending)}", flush=True)
        for handle, record in list(pending):
            apply_result(record, finish_profile_case(handle))
            pending.remove((handle, record))
    except KeyboardInterrupt:
        for handle, _ in pending:
            if handle.process.poll() is None:
                kill_process_group(handle.process)
        for handle, _ in pending:
            handle.process.wait()
            handle.reader.join()
        raise

    counts = {status: sum(r["status"] == status for r in records) for status in sorted(STATUSES)}
    print("SUMMARY " + " ".join(f"{status}={counts[status]}" for status in sorted(counts)), flush=True)
    print(f"SUMMARY_CSV {output_root / 'summary.csv'}", flush=True)
    return 0 if records and all(r["status"] == "PASS" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
