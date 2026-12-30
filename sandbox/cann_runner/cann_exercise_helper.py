#!/usr/bin/env python3
"""Shared official CANN 8.5.0 grading helper for Ascend C course exercises.

Runs student's `kernel.cpp` through BOTH:
  1. Official `tikicpulib::Ascend910B1` (g++ + libpem_davinci + npuchk) multi-case tests
  2. Official `bisheng`/`ccec` (RUN_MODE=sim, SOC_VERSION=Ascend910B1) + `msprof op simulator --core-id=0`
     emitting real DaVinci hardware `@@NPU_TRACE@@` JSON.

Rejects deprecated fake `ascendc_sim.h` / `AscendSim::` immediately.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cann_lab_runner as runner  # noqa: E402


def _cmake_escape(path: str) -> str:
    return path.replace("\\", "/")


def run_official_exercise(
    kernel_cpp_path: str | os.PathLike[str],
    cpu_main_cpp: str,
    sim_main_cpp: str,
    extra_kernel_files: Mapping[str, str] | None = None,
    soc: str = "Ascend910B1",
    sim_timeout_sec: int = 45,
) -> int:
    kpath = Path(kernel_cpp_path)
    if not kpath.is_file():
        print(f"[FAIL] 找不到提交文件 {kpath}", flush=True)
        return 1

    student_src = kpath.read_text(encoding="utf-8", errors="replace")
    if "ascendc_sim.h" in student_src or "AscendSim::" in student_src:
        print(
            "[FAIL] 官方 API 校验 | 检测到旧版 ascendc_sim.h 假 API（可能是此前保存的旧代码），请点击编辑器「恢复初始骨架」切换为官方 CANN 8.5.0 kernel_operator.h 模板",
            flush=True,
        )
        return 1

    env = runner.load_cann_env(runner.DEFAULT_CANN_HOME, soc)
    cann_home = env.get("ASCEND_HOME_PATH", runner.DEFAULT_CANN_HOME)
    extra = dict(extra_kernel_files or {})

    # ------------------------------------------------------------------
    # Stage 1: Official tikicpulib::Ascend910B1 CPU twin multi-case test
    # ------------------------------------------------------------------
    cpu_src_dir = Path("/tmp/ex_cpu_src")
    cpu_bld_dir = Path("/tmp/ex_cpu_build")
    for d in (cpu_src_dir, cpu_bld_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    (cpu_src_dir / "kernel.cpp").write_text(student_src, encoding="utf-8")
    (cpu_src_dir / "cpu_main.cpp").write_text(cpu_main_cpp, encoding="utf-8")
    extra_cpu_sources = []
    for fname, content in extra.items():
        (cpu_src_dir / fname).write_text(content, encoding="utf-8")
        if fname.endswith(".cpp"):
            extra_cpu_sources.append(fname)

    # Note: in CPU mode, avoid linking two files that both define Cube/Vec macros if an extra
    # file is a separate AIC kernel (e.g. cube_mm.cpp with ASCENDC_CUBE_ONLY). Build it as a
    # separate OBJECT library when extra_cpu_sources is non-empty!
    if extra_cpu_sources:
        extra_cmake = []
        extra_objs = []
        for idx, fname in enumerate(extra_cpu_sources):
            tname = f"extra_kern_{idx}"
            extra_cmake.append(
                f"add_library({tname} OBJECT {fname})\n"
                f"target_link_libraries({tname} PRIVATE tikicpulib::{soc})"
            )
            extra_objs.append(f"$<TARGET_OBJECTS:{tname}>")
        cpu_cmake = (
            f"cmake_minimum_required(VERSION 3.16)\n"
            f"project(ex_cpu LANGUAGES CXX)\n"
            f"set(CMAKE_CXX_STANDARD 17)\n"
            f"find_package(tikicpulib REQUIRED)\n"
            + "\n".join(extra_cmake)
            + f"\nadd_executable(ex_cpu kernel.cpp cpu_main.cpp {' '.join(extra_objs)})\n"
            f"target_link_libraries(ex_cpu PRIVATE tikicpulib::{soc})\n"
        )
    else:
        cpu_cmake = (
            f"cmake_minimum_required(VERSION 3.16)\n"
            f"project(ex_cpu LANGUAGES CXX)\n"
            f"set(CMAKE_CXX_STANDARD 17)\n"
            f"find_package(tikicpulib REQUIRED)\n"
            f"add_executable(ex_cpu kernel.cpp cpu_main.cpp)\n"
            f"target_link_libraries(ex_cpu PRIVATE tikicpulib::{soc})\n"
        )
    (cpu_src_dir / "CMakeLists.txt").write_text(cpu_cmake, encoding="utf-8")

    cfg = subprocess.run(
        ["cmake", "-S", str(cpu_src_dir), "-B", str(cpu_bld_dir), "-DCMAKE_BUILD_TYPE=Debug"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if cfg.returncode != 0:
        print("[FAIL] tikicpulib CMake 配置失败 | " + cfg.stdout.strip().replace("\n", " ")[:400], flush=True)
        print(cfg.stdout, file=sys.stderr, flush=True)
        return 1

    bld = subprocess.run(
        ["cmake", "--build", str(cpu_bld_dir), f"-j{os.cpu_count() or 2}"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if bld.returncode != 0:
        print("[FAIL] tikicpulib 编译失败 | 请检查官方 Ascend C 语法与 API 签名（详见 stderr）", flush=True)
        print(bld.stdout, file=sys.stderr, flush=True)
        return 1

    cpu_run = subprocess.run(
        [str(cpu_bld_dir / "ex_cpu")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    for line in (cpu_run.stdout or "").splitlines():
        if line.strip().startswith(("[PASS]", "[FAIL]")):
            print(line.strip(), flush=True)
    if cpu_run.stderr:
        print(cpu_run.stderr, file=sys.stderr, end="", flush=True)
    if cpu_run.returncode != 0:
        # Ensure at least one [FAIL] line if binary crashed silently
        if "[FAIL]" not in (cpu_run.stdout or ""):
            print(f"[FAIL] tikicpulib 多用例运行异常 | exit_code={cpu_run.returncode}", flush=True)
        return 1

    # ------------------------------------------------------------------
    # Stage 2: Official bisheng + Ascend910B1 camodel + msprof simulator
    # ------------------------------------------------------------------
    sim_src_dir = Path("/tmp/ex_sim_src")
    sim_bld_dir = Path("/tmp/ex_sim_build")
    sim_run_dir = Path("/tmp/ex_sim_run")
    msprof_dir = Path("/tmp/ex_msprof_out")
    for d in (sim_src_dir, sim_bld_dir, sim_run_dir, msprof_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    (sim_src_dir / "kernel.cpp").write_text(student_src, encoding="utf-8")
    (sim_src_dir / "main.cpp").write_text(sim_main_cpp, encoding="utf-8")
    extra_sim_libs = []
    extra_sim_cmake = []
    for idx, (fname, content) in enumerate(extra.items()):
        (sim_src_dir / fname).write_text(content, encoding="utf-8")
        if fname.endswith(".cpp"):
            lname = f"ex_extra_sim_{idx}"
            extra_sim_cmake.append(f"ascendc_library({lname} STATIC {fname})")
            extra_sim_libs.append(lname)

    extra_block = "\n".join(extra_sim_cmake)
    link_libs = " ".join(["ex_kernels_sim"] + extra_sim_libs)
    sim_cmake = f"""cmake_minimum_required(VERSION 3.16)
project(ex_sim LANGUAGES CXX)

set(RUN_MODE "sim" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION "{soc}" CACHE STRING "system on chip type")
set(ASCEND_CANN_PACKAGE_PATH "{_cmake_escape(cann_home)}" CACHE PATH "ASCEND CANN package path")

if(EXISTS ${{ASCEND_CANN_PACKAGE_PATH}}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
    include(${{ASCEND_CANN_PACKAGE_PATH}}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
else()
    include(${{ASCEND_CANN_PACKAGE_PATH}}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
endif()

ascendc_library(ex_kernels_sim STATIC kernel.cpp)
{extra_block}

add_executable(ex_sim main.cpp)
target_link_libraries(ex_sim PRIVATE {link_libs})
"""
    (sim_src_dir / "CMakeLists.txt").write_text(sim_cmake, encoding="utf-8")

    scfg = subprocess.run(
        [
            "cmake",
            "-S",
            str(sim_src_dir),
            "-B",
            str(sim_bld_dir),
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
    if scfg.returncode != 0:
        print("[FAIL] bisheng CMake 配置失败 | 详见 stderr", flush=True)
        print(scfg.stdout, file=sys.stderr, flush=True)
        return 1

    sbld = subprocess.run(
        ["cmake", "--build", str(sim_bld_dir), f"-j{os.cpu_count() or 2}"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if sbld.returncode != 0:
        print("[FAIL] bisheng 设备侧编译失败 | 主机 g++ 通过但真机编译器报错（详见 stderr）", flush=True)
        print(sbld.stdout, file=sys.stderr, flush=True)
        return 1

    try:
        srun = subprocess.run(
            [
                "msprof",
                "op",
                "simulator",
                f"--application={sim_bld_dir / 'ex_sim'}",
                f"--soc-version={soc}",
                "--aic-metrics=PipeUtilization,ResourceConflictRatio",
                "--core-id=0",
                f"--output={msprof_dir}",
            ],
            cwd=str(sim_run_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=sim_timeout_sec,
        )
    except subprocess.TimeoutExpired:
        print(f"[FAIL] camodel 仿真超时 | 超过 {sim_timeout_sec}s 未完成", flush=True)
        return 1

    user_lines, meta = runner.filter_msprof_output(srun.stdout or "")
    trace, hotspots = runner.parse_msprof_trace(msprof_dir, soc, srun.returncode, meta)

    if srun.returncode != 0:
        print(f"[FAIL] bisheng + {soc} camodel 仿真对拍 | exit_code={srun.returncode}", flush=True)
        for line in user_lines:
            print(line, file=sys.stderr, flush=True)
        runner.emit_trace(trace)
        return 1

    cyc_tot = trace.get("cycles", {}).get("total", 0)
    print(f"[PASS] bisheng 设备侧编译 + {soc} camodel 仿真对拍 (total_cycles={cyc_tot}, events={len(trace.get('events', []))})", flush=True)
    if hotspots:
        print("Top 5 热点指令（msprof core0_instr_exe.csv）:", flush=True)
        for h in hotspots:
            print(h, flush=True)
    runner.emit_trace(trace)
    return 0


def run_asc_exercise(
    kernel_asc_path: str | os.PathLike[str],
    harness_asc_code: str,
    extra_headers: Mapping[str, str] | None = None,
    soc: str = "Ascend910B1",
    sim_timeout_sec: int = 45,
) -> int:
    """Grade a single-file official .asc exercise directly via bisheng + camodel + msprof."""
    kpath = Path(kernel_asc_path)
    if not kpath.is_file():
        print(f"[FAIL] 找不到提交文件 {kpath}", flush=True)
        return 1

    student_src = kpath.read_text(encoding="utf-8", errors="replace")
    if "ascendc_sim.h" in student_src or "AscendSim::" in student_src:
        print(
            "[FAIL] 官方 API 校验 | 检测到旧版 ascendc_sim.h 假 API，请点击编辑器「恢复初始骨架」切换为官方 CANN 8.5.0 .asc 模板",
            flush=True,
        )
        return 1

    env = runner.load_cann_env(runner.DEFAULT_CANN_HOME, soc)
    cann_home = env.get("ASCEND_HOME_PATH", runner.DEFAULT_CANN_HOME)
    npu_arch = runner.soc_to_npu_arch(soc)

    src_dir = Path("/tmp/ex_asc_src")
    bld_dir = Path("/tmp/ex_asc_build")
    run_dir = Path("/tmp/ex_asc_run")
    msprof_dir = Path("/tmp/ex_asc_msprof")
    for d in (src_dir, bld_dir, run_dir, msprof_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    (src_dir / "kernel.asc").write_text(student_src, encoding="utf-8")
    for fname, content in (extra_headers or {}).items():
        (src_dir / fname).write_text(content, encoding="utf-8")

    driver_src = (
        '#include "acl/acl.h"\n'
        '#include "kernel_operator.h"\n'
        '#include "kernel.asc"\n\n'
        + harness_asc_code
    )
    driver_path = src_dir / "driver.asc"
    obj_path = bld_dir / "driver.o"
    bin_path = bld_dir / "ex_asc"
    driver_path.write_text(driver_src, encoding="utf-8")

    comp_cmd = [
        "bisheng",
        "-c",
        str(driver_path),
        f"--npu-arch={npu_arch}",
        "-O2",
        f"-I{cann_home}/include",
        f"-I{src_dir}",
        "-o",
        str(obj_path),
    ]
    comp = subprocess.run(comp_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if comp.returncode != 0:
        print("[FAIL] bisheng 设备侧编译失败 | 请检查官方 Ascend C 语法与 TODO 补全（详见 stderr）", flush=True)
        print(comp.stdout, file=sys.stderr, flush=True)
        return 1

    sim_lib = f"{cann_home}/aarch64-linux/simulator/{soc}/lib"
    if not os.path.isdir(sim_lib):
        sim_lib = f"{cann_home}/tools/simulator/{soc}/lib"
    lib64 = f"{cann_home}/lib64"

    link_libs = ["-lruntime_camodel", "-lnpu_drv", "-lascendcl"]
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
        print("[FAIL] bisheng / g++ 链接失败 | 详见 stderr", flush=True)
        print(lnk.stdout, file=sys.stderr, flush=True)
        return 1

    try:
        srun = subprocess.run(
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
            timeout=sim_timeout_sec,
        )
    except subprocess.TimeoutExpired:
        print(f"[FAIL] camodel 仿真超时 | 超过 {sim_timeout_sec}s 未完成（请检查同步配对或循环终止条件）", flush=True)
        return 1

    user_lines, meta = runner.filter_msprof_output(srun.stdout or "")
    trace, hotspots = runner.parse_msprof_trace(msprof_dir, soc, srun.returncode, meta)

    has_fail_line = False
    for line in user_lines:
        s = line.strip()
        if s.startswith("[FAIL]"):
            has_fail_line = True
        if s.startswith(("[PASS]", "[FAIL]")) or "Dump" in s or "Block (" in s or "[DBG]" in s or "[HINT]" in s:
            print(s, flush=True)

    if srun.returncode != 0 or has_fail_line:
        if not has_fail_line:
            print(f"[FAIL] bisheng + {soc} camodel 仿真验证 | exit_code={srun.returncode}", flush=True)
        for line in user_lines:
            s = line.strip()
            if s and not s.startswith(("[PASS]", "[FAIL]")):
                print(s, file=sys.stderr, flush=True)
        runner.emit_trace(trace)
        return 1

    cyc_tot = trace.get("cycles", {}).get("total", 0)
    print(f"[PASS] bisheng 设备侧编译 + {soc} camodel 仿真验证 (total_cycles={cyc_tot}, events={len(trace.get('events', []))})", flush=True)
    if hotspots:
        print("Top 5 热点指令（msprof core0_instr_exe.csv）:", flush=True)
        for h in hotspots:
            print(h, flush=True)
    runner.emit_trace(trace)
    return 0
