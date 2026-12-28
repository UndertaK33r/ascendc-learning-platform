"""Ascend 910B Software Simulator Python helper.

Provides `compile_and_run_cpp()` for compiling and executing Ascend C style
C++17 operator kernels against `ascendc_sim.h`, automatically separating
human-readable stdout/stderr and parsing structured `@@NPU_TRACE@@` JSON.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence, Union

TRACE_PREFIX = "@@NPU_TRACE@@"
DEFAULT_INCLUDE_DIR = "/opt/ascend_sim/include"


def _resolve_include_dir(include_dir: Union[str, os.PathLike[str], None]) -> str:
    if include_dir:
        p = Path(include_dir)
        if p.exists():
            return str(p)
    fallback = Path(__file__).resolve().parent.parent / "include"
    if fallback.exists():
        return str(fallback)
    return str(include_dir or DEFAULT_INCLUDE_DIR)


def parse_trace(raw_stdout: str) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]]]:
    """Split `@@NPU_TRACE@@{...}` lines from stdout and parse JSON traces.

    Returns `(clean_stdout, last_trace, all_traces)`.
    """
    clean_lines: list[str] = []
    traces: list[dict[str, Any]] = []
    for line in raw_stdout.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith(TRACE_PREFIX):
            payload = stripped[len(TRACE_PREFIX):].strip()
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    traces.append(parsed)
                    continue
            except json.JSONDecodeError:
                pass
        clean_lines.append(line)
    clean_stdout = "".join(clean_lines)
    last_trace = traces[-1] if traces else None
    return clean_stdout, last_trace, traces


def emit_trace(trace: dict[str, Any] | None) -> None:
    """Emit a parsed trace dict back to stdout using the @@NPU_TRACE@@ protocol."""
    if trace is not None:
        print(f"{TRACE_PREFIX}{json.dumps(trace, ensure_ascii=False, separators=(',', ':'))}", flush=True)


def check_trace_all_green(trace: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Verify all 4 hardware check flags in a simulator trace are True."""
    if not trace:
        return False, ["Missing @@NPU_TRACE@@ output"]
    checks = trace.get("checks", {})
    reasons: list[str] = []
    for key in ("memory_ok", "align_ok", "sync_ok", "crosscore_ok"):
        if not checks.get(key, False):
            reasons.append(f"{key}=False")
    if trace.get("hazards"):
        reasons.extend(str(h) for h in trace["hazards"])
    if trace.get("warnings") and reasons:
        reasons.extend(str(w) for w in trace["warnings"])
    return len(reasons) == 0, reasons


def compile_and_run_cpp(
    cpp_files: Union[str, os.PathLike[str], Iterable[Union[str, os.PathLike[str]]]],
    include_dir: str = DEFAULT_INCLUDE_DIR,
    timeout: int = 15,
    extra_flags: Sequence[str] | None = None,
    args: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compile one or more C++17 source files with g++ and run the resulting binary.

    Args:
        cpp_files: Path or iterable of paths to C++ source files.
        include_dir: Directory containing `ascendc_sim.h` (defaults to `/opt/ascend_sim/include`).
        timeout: Maximum execution time in seconds for compile and run.
        extra_flags: Optional extra compiler flags passed to `g++`.
        args: Optional command-line arguments passed to the compiled binary.

    Returns:
        Dictionary containing:
            - ok (bool): True if compile succeeded and process exited with code 0.
            - compile_ok (bool): True if `g++` succeeded.
            - returncode (int): Exit code of compiler (if compile failed) or binary.
            - stdout (str): Human-readable stdout with `@@NPU_TRACE@@` lines removed.
            - raw_stdout (str): Unmodified stdout from the binary.
            - stderr (str): Stderr from compilation (if failed) or execution.
            - compile_stderr (str): Raw compiler stderr (including any warnings).
            - timed_out (bool): True if compile or run timed out.
            - trace (dict | None): Parsed dict of the last `@@NPU_TRACE@@` JSON line.
            - traces (list[dict]): All parsed `@@NPU_TRACE@@` JSON dicts.
            - duration_ms (int): Total wall-clock time in milliseconds.
    """
    t0 = time.monotonic()
    if isinstance(cpp_files, (str, os.PathLike)):
        file_list = [str(cpp_files)]
    else:
        file_list = [str(p) for p in cpp_files]

    if not file_list:
        return {
            "ok": False,
            "compile_ok": False,
            "returncode": -1,
            "stdout": "",
            "raw_stdout": "",
            "stderr": "No C++ source files provided",
            "compile_stderr": "No C++ source files provided",
            "timed_out": False,
            "trace": None,
            "traces": [],
            "duration_ms": 0,
        }

    inc = _resolve_include_dir(include_dir)

    with tempfile.TemporaryDirectory(prefix="ascend_sim_") as tmpdir:
        bin_path = os.path.join(tmpdir, "kernel_sim")
        cmd = [
            "g++",
            "-std=c++17",
            "-O2",
            "-pthread",
            f"-I{inc}",
        ]
        if extra_flags:
            cmd.extend(extra_flags)
        cmd.extend(file_list)
        cmd.extend(["-o", bin_path])

        try:
            comp = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(timeout, 15),
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "compile_ok": False,
                "returncode": -1,
                "stdout": "",
                "raw_stdout": "",
                "stderr": f"Compilation timed out after {timeout}s",
                "compile_stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
                "timed_out": True,
                "trace": None,
                "traces": [],
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
        except FileNotFoundError:
            return {
                "ok": False,
                "compile_ok": False,
                "returncode": -1,
                "stdout": "",
                "raw_stdout": "",
                "stderr": "g++ compiler not found in PATH",
                "compile_stderr": "g++ compiler not found in PATH",
                "timed_out": False,
                "trace": None,
                "traces": [],
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }

        if comp.returncode != 0:
            return {
                "ok": False,
                "compile_ok": False,
                "returncode": comp.returncode,
                "stdout": comp.stdout,
                "raw_stdout": comp.stdout,
                "stderr": comp.stderr,
                "compile_stderr": comp.stderr,
                "timed_out": False,
                "trace": None,
                "traces": [],
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }

        run_cmd = [bin_path]
        if args:
            run_cmd.extend(args)

        try:
            run = subprocess.run(
                run_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raw_out = exc.stdout if isinstance(exc.stdout, str) else ""
            raw_err = exc.stderr if isinstance(exc.stderr, str) else ""
            clean_out, trace, traces = parse_trace(raw_out)
            return {
                "ok": False,
                "compile_ok": True,
                "returncode": -1,
                "stdout": clean_out,
                "raw_stdout": raw_out,
                "stderr": raw_err + f"\nExecution timed out after {timeout}s",
                "compile_stderr": comp.stderr,
                "timed_out": True,
                "trace": trace,
                "traces": traces,
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }

        clean_out, trace, traces = parse_trace(run.stdout)
        return {
            "ok": run.returncode == 0,
            "compile_ok": True,
            "returncode": run.returncode,
            "stdout": clean_out,
            "raw_stdout": run.stdout,
            "stderr": run.stderr,
            "compile_stderr": comp.stderr,
            "timed_out": False,
            "trace": trace,
            "traces": traces,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }


def compile_and_run_source(
    source_code: str,
    filename: str = "kernel.cpp",
    include_dir: str = DEFAULT_INCLUDE_DIR,
    timeout: int = 15,
    extra_flags: Sequence[str] | None = None,
    args: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convenience helper: write C++17 source string to a temp file, compile and run it."""
    with tempfile.TemporaryDirectory(prefix="ascend_sim_src_") as tmpdir:
        src_path = os.path.join(tmpdir, filename)
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(source_code)
        return compile_and_run_cpp(
            src_path,
            include_dir=include_dir,
            timeout=timeout,
            extra_flags=extra_flags,
            args=args,
        )
