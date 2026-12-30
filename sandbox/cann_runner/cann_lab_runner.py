#!/usr/bin/env python3
"""Official CANN 8.5.0 Ascend 910B1 dual-engine runner for the Learning Platform Lab.

Modes:
  cann_cpu  Compile with g++ + official tikicpulib::Ascend910B1 (libpem_davinci + npuchk)
  cann_sim  Split single-file source into kernel.cpp + main.cpp, compile with official
            bisheng/ccec via ascendc.cmake (RUN_MODE=sim, SOC_VERSION=Ascend910B1), then
            execute under `msprof op simulator` and emit structured @@NPU_TRACE@@ JSON.

Protocol (matching sandbox.go parseLabOutput + extractNPUTrace):
  - Print compiler stdout/stderr.
  - On compile success, print exact marker line `@@COMPILE_OK@@`.
  - Print clean program stdout (filtering noisy msprof/PEM banners in cann_sim).
  - Print final line `@@NPU_TRACE@@<json>` when execution ran.
  - Exit with compile returncode (if compile failed) or simulated binary returncode.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TRACE_PREFIX = "@@NPU_TRACE@@"
COMPILE_OK_MARKER = "@@COMPILE_OK@@"
DEFAULT_CANN_HOME = "/usr/local/Ascend/cann"
DEFAULT_SOC = "Ascend910B1"

# True Ascend 910B (DAV_2201) SRAM capacities in bytes
CAP_L1 = 512 * 1024
CAP_L0A = 64 * 1024
CAP_L0B = 64 * 1024
CAP_L0C = 128 * 1024  # Fixed: 910B L0C is 128 KiB (not 256 KiB)
CAP_UB = 192 * 1024


def load_cann_env(cann_home: str, soc: str) -> dict[str, str]:
    """Source /usr/local/Ascend/set_env.sh and return enriched environment dict."""
    env = os.environ.copy()
    set_env = "/usr/local/Ascend/set_env.sh"
    if not os.path.exists(set_env):
        set_env = os.path.join(cann_home, "set_env.sh")

    if os.path.exists(set_env):
        cmd = f'source "{set_env}" >/dev/null 2>&1 && env -0'
        proc = subprocess.run(["bash", "-lc", cmd], capture_output=True)
        if proc.returncode == 0 and proc.stdout:
            for item in proc.stdout.split(b"\0"):
                if b"=" in item:
                    k, v = item.split(b"=", 1)
                    env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")

    home = env.get("ASCEND_HOME_PATH") or cann_home
    env["ASCEND_HOME_PATH"] = home
    cmake_prefix = f"{home}/tools/tikicpulib/lib/cmake"
    if env.get("CMAKE_PREFIX_PATH"):
        env["CMAKE_PREFIX_PATH"] = f"{cmake_prefix}:{env['CMAKE_PREFIX_PATH']}"
    else:
        env["CMAKE_PREFIX_PATH"] = cmake_prefix

    sim_lib_a = f"{home}/aarch64-linux/simulator/{soc}/lib"
    sim_lib_b = f"{home}/tools/simulator/{soc}/lib"
    tik_lib = f"{home}/tools/tikicpulib/lib"
    core_lib_a = f"{home}/aarch64-linux/lib64"
    core_lib_b = f"{home}/lib64"
    extra_ld = [sim_lib_a, sim_lib_b, tik_lib, core_lib_a, core_lib_b]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        extra_ld.append(existing_ld)
    env["LD_LIBRARY_PATH"] = ":".join(extra_ld)
    return env


def split_host_and_kernel(source: str) -> tuple[str, str]:
    """Split a single-file dual-mode Ascend C source into (kernel_cpp, main_cpp).

    Convention: host driver code is enclosed in:
        #ifndef ASCENDC_KERNEL_ONLY
        ...
        #endif
    Nested #if/#ifdef/#ifndef/#endif directives inside the host block are handled properly.
    """
    lines = source.splitlines(keepends=True)
    if_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b")
    endif_re = re.compile(r"^\s*#\s*endif\b")
    host_start_re = re.compile(r"^\s*#\s*ifndef\s+ASCENDC_KERNEL_ONLY\b")

    kernel_lines: list[str] = []
    host_lines: list[str] = []
    in_host = False
    depth = 0
    found_block = False

    for line in lines:
        if not in_host:
            if host_start_re.match(line):
                in_host = True
                found_block = True
                depth = 1
                continue
            kernel_lines.append(line)
        else:
            if if_re.match(line):
                depth += 1
                host_lines.append(line)
            elif endif_re.match(line):
                depth -= 1
                if depth == 0:
                    in_host = False
                    continue
                host_lines.append(line)
            else:
                host_lines.append(line)

    if not found_block or not "".join(host_lines).strip():
        raise ValueError(
            "cann_sim 模式需要将 Host main() 放在 #ifndef ASCENDC_KERNEL_ONLY ... #endif 代码块中，"
            "以便自动分离 kernel.cpp（设备侧 bisheng 编译）与 main.cpp（Host 侧 aclrt 启动）。"
        )

    return "".join(kernel_lines), "".join(host_lines)


def canonical_pipe(raw: str) -> str | None:
    s = (raw or "").upper()
    if "MTE2" in s:
        return "MTE2"
    if "MTE1" in s:
        return "MTE1"
    if "CUBE" in s or s == "M" or "MMAD" in s:
        return "CUBE"
    if "FIX" in s:
        return "FIXPIPE"
    if "VEC" in s or s == "V":
        return "VECTOR"
    if "MTE3" in s:
        return "MTE3"
    return None


def make_base_trace(arch: str, ok: bool, warnings: list[str], hazards: list[str]) -> dict[str, Any]:
    return {
        "arch": arch,
        "memory": {
            "L1": {"used": 0, "cap": CAP_L1},
            "L0A": {"used": 0, "cap": CAP_L0A},
            "L0B": {"used": 0, "cap": CAP_L0B},
            "L0C": {"used": 0, "cap": CAP_L0C},
            "UB": {"used": 0, "cap": CAP_UB},
            "buffers": [],
        },
        "checks": {
            "memory_ok": ok,
            "align_ok": ok,
            "sync_ok": ok,
            "crosscore_ok": ok,
        },
        "warnings": warnings,
        "hazards": hazards,
        "cycles": {
            "total": 0,
            "mte2": 0,
            "mte1": 0,
            "cube": 0,
            "fixpipe": 0,
            "vector": 0,
            "mte3": 0,
        },
        "events": [],
    }


def emit_trace(trace: dict[str, Any]) -> None:
    print(TRACE_PREFIX + json.dumps(trace, ensure_ascii=False, separators=(",", ":")), flush=True)


def soc_to_npu_arch(soc: str) -> str:
    s = (soc or "").lower()
    if "910b" in s or "2201" in s or "a2" in s:
        return "dav-2201"
    if "910c" in s or "a3" in s:
        return "dav-2201"
    if "310p" in s:
        return "dav-200"
    if "310b" in s:
        return "dav-300"
    return "dav-2201"


def unwrap_kernel_only_guard(source: str) -> str:
    """If a user wraps main() with #ifndef ASCENDC_KERNEL_ONLY ... #endif, remove only the guard lines."""
    lines = source.splitlines(keepends=True)
    if_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b")
    endif_re = re.compile(r"^\s*#\s*endif\b")
    host_start_re = re.compile(r"^\s*#\s*ifndef\s+ASCENDC_KERNEL_ONLY\b")
    out: list[str] = []
    in_host = False
    depth = 0
    for line in lines:
        if not in_host:
            if host_start_re.match(line):
                in_host = True
                depth = 1
                continue
            out.append(line)
        else:
            if if_re.match(line):
                depth += 1
                out.append(line)
            elif endif_re.match(line):
                depth -= 1
                if depth == 0:
                    in_host = False
                    continue
                out.append(line)
            else:
                out.append(line)
    return "".join(out)


def filter_cmake_build_output(raw: str) -> str:
    """Strip noisy CMake configure/progress lines so real compiler errors stay visible."""
    keep: list[str] = []
    skip_manual_vars = False
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("CMake Warning:"):
            skip_manual_vars = True
            continue
        if skip_manual_vars:
            if s.startswith(("Manually-specified", "DYNAMIC_MODE", "INCLUDE_DIR", "BUILD_MODE", "ASCEND_PYTHON_EXECUTABLE")):
                continue
            skip_manual_vars = False
        if s.startswith(("-- ", "Consolidate compiler", "Install the project", "-- Install configuration", "-- Installing:", "recompile:")):
            continue
        if re.match(r"^\[\s*\d+%\]\s+(Creating directories|No (download|update|patch|install) step|Performing (configure|build|install) step|Completed |Built target )", s):
            continue
        if s.startswith("/usr/local/Ascend/") and "ld.lld" in s:
            continue
        keep.append(line)
    return ("\n".join(keep).strip() + "\n") if keep else raw


def run_cann_cpu(src_path: Path, env: dict[str, str], soc: str) -> int:
    source = src_path.read_text(encoding="utf-8")
    if "<<<" in source and "ASCENDC_CPU_DEBUG" not in source and "ICPU_RUN_KF" not in source:
        print(
            "[HINT] 检测到原生 <<<>>> 直调写法（官方 .asc 风格），请切换到「官方 camodel」运行；"
            "若需使用 CPU 孪生，请配合 #ifdef ASCENDC_CPU_DEBUG 与 ICPU_RUN_KF。",
            flush=True,
        )
        return 1

    work_dir = Path("/tmp/cann_cpu_src")
    build_dir = Path("/tmp/cann_cpu_build")
    shutil.rmtree(work_dir, ignore_errors=True)
    shutil.rmtree(build_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src_path, work_dir / "lab.cpp")
    cmake_lists = f"""cmake_minimum_required(VERSION 3.16)
project(cann_lab_cpu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(tikicpulib REQUIRED)
add_executable(lab_cpu lab.cpp)
target_link_libraries(lab_cpu PRIVATE tikicpulib::{soc})
"""
    (work_dir / "CMakeLists.txt").write_text(cmake_lists, encoding="utf-8")

    cfg = subprocess.run(
        ["cmake", "-S", str(work_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Debug"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if cfg.returncode != 0:
        print(cfg.stdout, end="", flush=True)
        return cfg.returncode

    bld = subprocess.run(
        ["cmake", "--build", str(build_dir), f"-j{os.cpu_count() or 2}"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(cfg.stdout + bld.stdout, end="", flush=True)
    if bld.returncode != 0:
        return bld.returncode

    print(COMPILE_OK_MARKER, flush=True)

    run = subprocess.run(
        [str(build_dir / "lab_cpu")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out = run.stdout or ""
    err = run.stderr or ""
    if out:
        print(out, end="" if out.endswith("\n") else "\n", flush=True)
    if err:
        print(err, file=sys.stderr, end="" if err.endswith("\n") else "\n", flush=True)

    warnings: list[str] = []
    hazards: list[str] = []
    combined = out + "\n" + err
    for line in combined.splitlines():
        s = line.strip()
        if not s:
            continue
        if "[ERROR]" in s or "core dump" in s.lower() or "out of bound" in s.lower() or "misalign" in s.lower():
            hazards.append(s[:220])
        elif "[WARN]" in s or "[WARNING]" in s:
            warnings.append(s[:220])

    ok = run.returncode == 0 and len(hazards) == 0
    trace = make_base_trace(
        arch=f"{soc} (CANN 8.5.0 tikicpulib CPU 孪生)",
        ok=ok,
        warnings=warnings[:12],
        hazards=hazards[:12],
    )
    if run.returncode != 0 and not hazards:
        trace["checks"]["memory_ok"] = False
        trace["hazards"].append(f"CPU twin-debug exited with code {run.returncode}")
    emit_trace(trace)
    return run.returncode


def filter_msprof_output(raw: str) -> tuple[list[str], dict[str, str]]:
    """Extract clean user stdout lines and core duration summary from msprof op simulator output."""
    noise_prefixes = (
        "[WARNING] msprof is running as root",
        ">>>>",
        "====",
        "[DRVSTUB_LOG]",
        "[INFO] Model Start Time:",
        "[INFO] Model Stop Time:",
        "[INFO] <ProfInit>",
        "[INFO] Model stopped successfully",
        "[INFO] Total tick:",
        "Model RUN TIME:",
        "[INFO] AicWrapper attach",
        "[INFO] Chip 0",
        "[INFO] chip 0 die 0",
        ">> Start ModelParsim",
        "[INFO] Config file",
        "[FuncCache]:",
        "[TmSim]:",
        "idx_lsb:",
    )
    noise_substrings = (
        "Can't find valid libdcmi.so",
        "Extract ",
        "Kernel missed debug_line",
        "Code call stack is empty",
        "Lack of code info of files",
        "Profiling running finished",
        "Start parse dump file",
        "Profiling results saved in",
        "Profiling data parse finished",
        "Op profiling finish",
        "Core operator results run in simulator",
        "core_name",
        "PEM MODEL",
    )
    user_lines: list[str] = []
    meta: dict[str, str] = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("[INFO] Total tick:"):
            m = re.search(r"(\d+)", s)
            if m:
                meta["total_tick"] = m.group(1)
            continue
        if s.startswith("Model RUN TIME:"):
            meta["model_run_time"] = s.split(":", 1)[1].strip()
            continue
        if re.match(r"^core\d+\.(veccore|cubecore)\d+\s+[\d.]+\s+[\d.]+", s):
            meta["core_summary"] = s
            continue
        if any(s.startswith(p) for p in noise_prefixes):
            continue
        if any(sub in s for sub in noise_substrings):
            continue
        # Skip timestamped msprof framework logs like "2026-12-30 07:15:37 [INFO] ..."
        if re.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[(INFO|WARN|ERROR)\]", s):
            if "[ERROR]" in s:
                user_lines.append(s)
            continue
        user_lines.append(line)
    return user_lines, meta


def parse_msprof_trace(msprof_dir: Path, soc: str, run_rc: int, meta: dict[str, str]) -> tuple[dict[str, Any], list[str]]:
    """Convert real msprof op simulator output into platform @@NPU_TRACE@@ JSON + hotspot lines."""
    opprof_dirs = sorted(glob.glob(str(msprof_dir / "OPPROF_*")))
    warnings: list[str] = []
    hazards: list[str] = []
    pipe_cycles: dict[str, int] = {
        "MTE2": 0,
        "MTE1": 0,
        "CUBE": 0,
        "FIXPIPE": 0,
        "VECTOR": 0,
        "MTE3": 0,
    }
    hotspots: list[str] = []
    cycles_per_us_samples: list[float] = []

    if opprof_dirs:
        sim_dir = Path(opprof_dirs[-1]) / "simulator"
        csv_files = sorted(sim_dir.glob("core*/core*_instr_exe.csv"))
        rows_for_hotspot: list[tuple[int, str, str, str]] = []
        for cf in csv_files:
            try:
                with cf.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        pipe = canonical_pipe(row.get("pipe", ""))
                        try:
                            cyc = int(float(row.get("cycles", "0") or 0))
                        except ValueError:
                            cyc = 0
                        try:
                            rt_us = float(row.get("running_time(us)", "0") or 0)
                        except ValueError:
                            rt_us = 0.0
                        if cyc > 0 and rt_us > 0.01:
                            cycles_per_us_samples.append(cyc / rt_us)
                        if pipe and cyc > 0:
                            pipe_cycles[pipe] += cyc
                            instr = row.get("instr", "").strip()
                            cnt = row.get("call_count", "").strip()
                            rows_for_hotspot.append((cyc, pipe, instr, cnt))
            except OSError:
                continue

        rows_for_hotspot.sort(reverse=True)
        for cyc, pipe, instr, cnt in rows_for_hotspot[:5]:
            hotspots.append(f"  - {instr:<16s} [{pipe:<7s}] {cyc:>6d} cycles (calls={cnt})")

        cycles_per_us = (
            sum(cycles_per_us_samples) / len(cycles_per_us_samples)
            if cycles_per_us_samples
            else 1850.0
        )

        raw_events: list[dict[str, Any]] = []
        trace_path = sim_dir / "trace.json"
        if trace_path.exists():
            try:
                data = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
                evs = data.get("traceEvents", data) if isinstance(data, dict) else data
                hw_evs = []
                for ev in evs:
                    if not isinstance(ev, dict) or ev.get("ph") != "X":
                        continue
                    pipe = canonical_pipe(str(ev.get("tid", "")))
                    if not pipe:
                        continue
                    ts = float(ev.get("ts", 0.0) or 0.0)
                    dur = float(ev.get("dur", 0.0) or 0.0)
                    if dur <= 0:
                        continue
                    hw_evs.append((ts, dur, pipe, ev))

                if hw_evs:
                    min_ts = min(x[0] for x in hw_evs)
                    hw_evs.sort(key=lambda x: x[0])
                    for ts, dur, pipe, ev in hw_evs[:160]:
                        start_cyc = max(0, int(round((ts - min_ts) * cycles_per_us)))
                        dur_cyc = max(1, int(round(dur * cycles_per_us)))
                        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                        core_id = str(ev.get("pid", ""))
                        detail_raw = str(args.get("detail", "") or "")
                        detail = f"{core_id} {detail_raw}".strip()[:180]
                        raw_events.append({
                            "pipe": pipe,
                            "op": str(ev.get("name", pipe)),
                            "start": start_cyc,
                            "dur": dur_cyc,
                            "bytes": 0,
                            "detail": detail,
                        })
            except Exception as exc:
                warnings.append(f"解析 msprof trace.json 警告: {exc}")

        max_ev_end = max((e["start"] + e["dur"] for e in raw_events), default=0)
        total_tick = int(meta["total_tick"]) if meta.get("total_tick", "").isdigit() else 0
        total_cycles = max(max_ev_end, max(pipe_cycles.values(), default=0), total_tick)
    else:
        raw_events = []
        total_cycles = 0
        warnings.append("未找到 msprof OPPROF 输出目录")

    ok = run_rc == 0
    if not ok:
        hazards.append(f"camodel simulation exited with code {run_rc}")

    trace = make_base_trace(
        arch=f"{soc} (CANN 8.5.0 bisheng + camodel + msprof)",
        ok=ok,
        warnings=warnings,
        hazards=hazards,
    )
    trace["cycles"] = {
        "total": total_cycles,
        "mte2": pipe_cycles["MTE2"],
        "mte1": pipe_cycles["MTE1"],
        "cube": pipe_cycles["CUBE"],
        "fixpipe": pipe_cycles["FIXPIPE"],
        "vector": pipe_cycles["VECTOR"],
        "mte3": pipe_cycles["MTE3"],
    }
    trace["events"] = raw_events
    return trace, hotspots


def emit_msprof_results(msprof_dir: Path, soc: str, run_stdout: str, run_rc: int) -> int:
    user_lines, meta = filter_msprof_output(run_stdout or "")
    trace, hotspots = parse_msprof_trace(msprof_dir, soc, run_rc, meta)

    for line in user_lines:
        print(line, flush=True)
    if meta.get("core_summary") or meta.get("total_tick") or meta.get("model_run_time"):
        print("\n=== msprof op simulator 摘要 ===", flush=True)
        if meta.get("core_summary"):
            print(f"Core 耗时(duration / running us): {meta['core_summary']}", flush=True)
        if meta.get("total_tick"):
            print(f"Total tick: {meta['total_tick']}", flush=True)
        if meta.get("model_run_time"):
            print(f"camodel 仿真墙钟耗时: {meta['model_run_time']}", flush=True)
    if hotspots:
        print("Top 5 热点指令（来自 core*_instr_exe.csv）:", flush=True)
        for h in hotspots:
            print(h, flush=True)

    emit_trace(trace)
    return run_rc


def run_cann_sim_asc(source: str, env: dict[str, str], soc: str) -> int:
    """Compile verbatim official single-file .asc (supports <<<>>>, __vector__/__cube__/__mix__)."""
    asc_src = unwrap_kernel_only_guard(source)
    work_dir = Path("/tmp/cann_sim_src")
    build_dir = Path("/tmp/cann_sim_build")
    run_dir = Path("/tmp/cann_sim_run")
    msprof_dir = Path("/tmp/msprof_out")
    for d in (work_dir, build_dir, run_dir, msprof_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    asc_path = work_dir / "lab.asc"
    obj_path = build_dir / "lab.o"
    bin_path = build_dir / "lab_sim"
    asc_path.write_text(asc_src, encoding="utf-8")

    cann_home = env.get("ASCEND_HOME_PATH", DEFAULT_CANN_HOME)
    sim_lib = f"{cann_home}/aarch64-linux/simulator/{soc}/lib"
    if not os.path.isdir(sim_lib):
        sim_lib = f"{cann_home}/tools/simulator/{soc}/lib"
    lib64 = f"{cann_home}/lib64"
    npu_arch = soc_to_npu_arch(soc)

    comp_cmd = [
        "bisheng",
        "-c",
        str(asc_path),
        f"--npu-arch={npu_arch}",
        "-O2",
        f"-I{cann_home}/include",
        "-o",
        str(obj_path),
    ]
    comp = subprocess.run(comp_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if comp.returncode != 0:
        print(comp.stdout, end="", flush=True)
        return comp.returncode
    if comp.stdout.strip():
        print(comp.stdout, end="" if comp.stdout.endswith("\n") else "\n", flush=True)

    link_libs = [
        "-lruntime_camodel",
        "-lnpu_drv",
        "-lascendcl",
    ]
    if os.path.exists(f"{lib64}/libascendc_runtime.a") or os.path.exists(f"{lib64}/libascendc_runtime.so"):
        link_libs.append("-lascendc_runtime")
    link_libs.extend([
        "-ltiling_api",
        "-lregister",
        "-lplatform",
        "-lerror_manager",
        "-lprofapi",
        "-lge_common_base",
        "-lascendalog",
        "-lmmpa",
        "-ldl",
        "-lascend_dump",
        "-lc_sec",
        "-pthread",
    ])
    link_cmd = [
        "g++",
        str(obj_path),
        "-o",
        str(bin_path),
        f"-L{sim_lib}",
        f"-L{lib64}",
        "-Wl,--no-as-needed",
        *link_libs,
    ]
    lnk = subprocess.run(link_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if lnk.returncode != 0:
        print(lnk.stdout, end="", flush=True)
        return lnk.returncode
    if lnk.stdout.strip():
        print(lnk.stdout, end="" if lnk.stdout.endswith("\n") else "\n", flush=True)

    print(COMPILE_OK_MARKER, flush=True)

    run = subprocess.run(
        [
            "msprof",
            "op",
            "simulator",
            f"--application={bin_path}",
            f"--soc-version={soc}",
            "--aic-metrics=PipeUtilization,ResourceConflictRatio",
            "--core-id=0",
            f"--output={msprof_dir}",
        ],
        cwd=str(run_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=45,
    )
    return emit_msprof_results(msprof_dir, soc, run.stdout or "", run.returncode)


def run_cann_sim(src_path: Path, env: dict[str, str], soc: str) -> int:
    source = src_path.read_text(encoding="utf-8")
    # Default route: official single-file .asc (supports <<<>>>, __vector__/__cube__/__mix__).
    # Only use the split ascendc.cmake route when legacy dual-mode ACLRT_LAUNCH_KERNEL headers are present.
    if "aclrtlaunch_" not in source:
        return run_cann_sim_asc(source, env, soc)

    try:
        kernel_cpp, main_cpp = split_host_and_kernel(source)
    except ValueError as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1

    work_dir = Path("/tmp/cann_sim_src")
    build_dir = Path("/tmp/cann_sim_build")
    run_dir = Path("/tmp/cann_sim_run")
    msprof_dir = Path("/tmp/msprof_out")
    for d in (work_dir, build_dir, run_dir, msprof_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    (work_dir / "kernel.cpp").write_text(kernel_cpp, encoding="utf-8")
    (work_dir / "main.cpp").write_text(main_cpp, encoding="utf-8")

    cann_home = env.get("ASCEND_HOME_PATH", DEFAULT_CANN_HOME)
    cmake_lists = f"""cmake_minimum_required(VERSION 3.16)
project(cann_lab_sim LANGUAGES CXX)

set(RUN_MODE "sim" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION "{soc}" CACHE STRING "system on chip type")
set(ASCEND_CANN_PACKAGE_PATH "{cann_home}" CACHE PATH "ASCEND CANN package path")

if(EXISTS ${{ASCEND_CANN_PACKAGE_PATH}}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
    include(${{ASCEND_CANN_PACKAGE_PATH}}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
else()
    include(${{ASCEND_CANN_PACKAGE_PATH}}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
endif()

ascendc_library(ascendc_kernels_sim STATIC
    kernel.cpp
)

add_executable(lab_sim
    main.cpp
)

target_link_libraries(lab_sim PRIVATE
    ascendc_kernels_sim
)
"""
    (work_dir / "CMakeLists.txt").write_text(cmake_lists, encoding="utf-8")

    cfg = subprocess.run(
        [
            "cmake",
            "-S",
            str(work_dir),
            "-B",
            str(build_dir),
            "-DRUN_MODE=sim",
            f"-DSOC_VERSION={soc}",
            f"-DASCEND_CANN_PACKAGE_PATH={cann_home}",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if cfg.returncode != 0:
        print(filter_cmake_build_output(cfg.stdout), end="", flush=True)
        return cfg.returncode

    bld = subprocess.run(
        ["cmake", "--build", str(build_dir), f"-j{os.cpu_count() or 2}"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if bld.returncode != 0:
        print(filter_cmake_build_output(bld.stdout), end="", flush=True)
        return bld.returncode

    print(COMPILE_OK_MARKER, flush=True)

    run = subprocess.run(
        [
            "msprof",
            "op",
            "simulator",
            f"--application={build_dir / 'lab_sim'}",
            f"--soc-version={soc}",
            "--aic-metrics=PipeUtilization,ResourceConflictRatio",
            "--core-id=0",
            f"--output={msprof_dir}",
        ],
        cwd=str(run_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=45,
    )
    return emit_msprof_results(msprof_dir, soc, run.stdout or "", run.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Official CANN 8.5.0 dual-engine lab runner")
    parser.add_argument("--mode", choices=["cann_cpu", "cann_sim"], required=True)
    parser.add_argument("--src", required=True)
    parser.add_argument("--soc", default=DEFAULT_SOC)
    parser.add_argument("--cann-home", default=DEFAULT_CANN_HOME)
    args = parser.parse_args()

    src_path = Path(args.src)
    if not src_path.is_file():
        print(f"[ERROR] Source file not found: {src_path}", file=sys.stderr)
        return 1

    env = load_cann_env(args.cann_home, args.soc)
    if args.mode == "cann_cpu":
        return run_cann_cpu(src_path, env, args.soc)
    return run_cann_sim(src_path, env, args.soc)


if __name__ == "__main__":
    sys.exit(main())
