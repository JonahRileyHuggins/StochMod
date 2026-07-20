"""Compile generated model C sources into a shared library."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from stochmod.codegen import CHUNK_MARKER, SHARD_BLOCK_CLOSE, SHARD_BLOCK_OPEN
from stochmod.log import get_logger, timed_phase

logger = get_logger("compiler")

# BNGsim-inspired thresholds: flat generated C compiles superlinearly at -O1/-O2.
BIG_SOURCE_BYTES = 1_000_000
HUGE_SOURCE_BYTES = 8_000_000
MEDIUM_REACTION_THRESHOLD = 500
LARGE_REACTION_THRESHOLD = 2000
DEFAULT_SHARD_UNIT_BLOCKS = 8
DEFAULT_COMPILE_JOBS = max(1, min(os.cpu_count() or 1, 8))

_compile_counter = 0


class CompileError(RuntimeError):
    pass


def _temp_library_path(cache_dir: Path, final: Path) -> Path:
    """Process-unique temp path in the same directory as ``final`` (for os.replace)."""
    global _compile_counter
    _compile_counter += 1
    token = f"{os.getpid()}_{_compile_counter}_{time.time_ns()}"
    return cache_dir / f"{final.stem}.{token}{final.suffix}"


def _cleanup_temp_library(tmp: Path) -> None:
    """Remove a temp shared library and MSVC sidecar artifacts if present."""
    for path in (
        tmp,
        tmp.with_suffix(".lib"),
        tmp.with_suffix(".exp"),
        tmp.with_suffix(".obj"),
        tmp.with_name(tmp.stem + ".obj"),
    ):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _publish_library(tmp: Path, final: Path) -> Path:
    """Atomically install ``tmp`` as ``final`` via os.replace."""
    if not tmp.exists():
        raise CompileError(f"Expected temporary library was not created: {tmp}")
    os.replace(tmp, final)
    # MSVC may leave import lib / exp next to the temp DLL name.
    for sidecar in (tmp.with_suffix(".lib"), tmp.with_suffix(".exp")):
        try:
            sidecar.unlink(missing_ok=True)
        except OSError:
            pass
    return final


def resolve_compile_opt_flag(
    n_reactions: int,
    source_size: int,
    *,
    is_msvc: bool = False,
    chunked: bool = False,
) -> str:
    """Pick compiler optimization based on model size.

    Chunked sources compile at -O2 regardless of size — chunking removes the
    flat giant-function compile cliff that the size tiers target.

    Override with STOCHMOD_COMPILE_OPT: 0-2, or "high"/"medium"/"low"/"none".
    """
    high = "/O2" if is_msvc else "-O2"
    medium = "/O1" if is_msvc else "-O1"
    low = "/Od" if is_msvc else "-O0"

    override = os.environ.get("STOCHMOD_COMPILE_OPT")
    if override is not None:
        token = override.strip().lower()
        if token in {"high", "o2", "2"}:
            return high
        if token in {"medium", "low", "o1", "1"}:
            return medium
        if token in {"none", "o0", "0"}:
            return low
        if token.isdigit():
            level = min(int(token), 2)
            if is_msvc:
                return "/Od" if level == 0 else ("/O1" if level == 1 else "/O2")
            return f"-O{level}"
        logger.warning(
            "Ignoring invalid STOCHMOD_COMPILE_OPT=%r; using size-based default",
            override,
        )

    if chunked:
        return high
    if source_size > HUGE_SOURCE_BYTES or n_reactions >= LARGE_REACTION_THRESHOLD:
        return low
    if source_size > BIG_SOURCE_BYTES or n_reactions >= MEDIUM_REACTION_THRESHOLD:
        return medium
    return high


def _resolve_compile_jobs(n_units: int) -> int:
    raw = os.environ.get("STOCHMOD_COMPILE_JOBS", "").strip()
    if raw:
        try:
            jobs = int(raw)
        except ValueError:
            logger.warning(
                "Ignoring invalid STOCHMOD_COMPILE_JOBS=%r; using default %d",
                raw,
                DEFAULT_COMPILE_JOBS,
            )
            jobs = DEFAULT_COMPILE_JOBS
    else:
        jobs = DEFAULT_COMPILE_JOBS
    return max(1, min(jobs, max(1, n_units)))


def _find_unix_compiler() -> list[str]:
    for candidate in ("cc", "gcc", "clang"):
        if shutil.which(candidate):
            return [candidate]
    raise CompileError("No C compiler found (need cc, gcc, or clang)")


def _compiler_name(compiler: list[str]) -> str:
    return Path(compiler[0]).stem.lower()


def _find_vcvars64() -> Path:
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.exists():
        raise CompileError("vswhere.exe not found; install Visual Studio Build Tools")

    result = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    install_path = result.stdout.strip()
    if not install_path:
        raise CompileError("Visual Studio C++ x64 tools not found")

    vcvars = Path(install_path) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.exists():
        raise CompileError(f"vcvars64.bat not found at {vcvars}")
    return vcvars


def split_sharded_source(c_source: str) -> tuple[str, list[str]] | None:
    """Split a chunked source into driver + shard translation units."""
    lines = c_source.split("\n")
    try:
        first = lines.index(SHARD_BLOCK_OPEN)
    except ValueError:
        return None

    preamble = "\n".join(lines[:first])
    driver_lines = list(lines[:first])
    blocks: list[list[str]] = []
    current: list[str] | None = None

    for line in lines[first:]:
        if line == SHARD_BLOCK_OPEN:
            current = []
            continue
        if line == SHARD_BLOCK_CLOSE:
            if current is not None:
                blocks.append(current)
                current = None
            continue
        if current is not None:
            current.append(line)
        else:
            driver_lines.append(line)

    if not blocks:
        return None

    driver_src = "\n".join(driver_lines)
    units: list[str] = []
    for start in range(0, len(blocks), DEFAULT_SHARD_UNIT_BLOCKS):
        group = blocks[start : start + DEFAULT_SHARD_UNIT_BLOCKS]
        body = "\n".join("\n".join(block) for block in group)
        units.append(f"{preamble}\n\n{body}\n")
    return driver_src, units


def _compile_one_object(
    compiler: list[str],
    opt_flag: str,
    work_dir: Path,
    c_name: str,
    o_name: str,
    include_dir: Path,
) -> None:
    cmd = [
        *compiler,
        opt_flag,
        "-fPIC",
        "-c",
        "-o",
        o_name,
        c_name,
        f"-I{include_dir}",
    ]
    logger.debug("Compiling object: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise CompileError(
            f"Shard compilation failed ({c_name}):\n{result.stderr or result.stdout}"
        )


def _compile_sharded_unix(
    cache_dir: Path,
    c_source: str,
    out: Path,
    opt_flag: str,
    compiler: list[str],
) -> None:
    split = split_sharded_source(c_source)
    if split is None:
        raise CompileError("Expected chunked source for sharded compilation")

    driver_src, units = split
    jobs = _resolve_compile_jobs(len(units))
    logger.info(
        "Sharded compile: %d unit(s), %d parallel job(s), opt=%s",
        len(units),
        jobs,
        opt_flag,
    )

    work_dir = Path(tempfile.mkdtemp(prefix="stochmod_shard_", dir=cache_dir))
    try:
        shutil.copy2(cache_dir / "model_api.h", work_dir / "model_api.h")
        names: list[tuple[str, str]] = []
        (work_dir / "driver.c").write_text(driver_src, encoding="utf-8")
        names.append(("driver.c", "driver.o"))
        for index, unit_src in enumerate(units):
            c_name = f"unit_{index:04d}.c"
            o_name = f"unit_{index:04d}.o"
            (work_dir / c_name).write_text(unit_src, encoding="utf-8")
            names.append((c_name, o_name))

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = [
                executor.submit(
                    _compile_one_object,
                    compiler,
                    opt_flag,
                    work_dir,
                    c_name,
                    o_name,
                    work_dir,
                )
                for c_name, o_name in names
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()

        linked = f"linked{out.suffix}"
        link_cmd = [
            *compiler,
            "-shared",
            "-fPIC",
            "-o",
            linked,
            *[o_name for _, o_name in names],
        ]
        logger.debug("Linking sharded library: %s", " ".join(link_cmd))
        result = subprocess.run(link_cmd, cwd=work_dir, capture_output=True, text=True)
        if result.returncode != 0:
            raise CompileError(result.stderr or result.stdout)
        os.replace(work_dir / linked, out)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _compile_with_msvc(cache_dir: Path, src: Path, out: Path, opt_flag: str) -> None:
    vcvars = _find_vcvars64()
    batch = cache_dir / "_build_model.bat"
    batch.write_text(
        "\n".join(
            [
                "@echo off",
                f'call "{vcvars}"',
                (
                    f'cl /nologo /LD {opt_flag} /EHsc /Fe:"{out.name}" '
                    f'"{src.name}" /I"{cache_dir}"'
                ),
            ]
        ),
        encoding="utf-8",
    )
    logger.debug("MSVC compile batch: %s", batch)
    result = subprocess.run(["cmd", "/c", str(batch)], cwd=cache_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise CompileError(
            "Model library compilation failed:\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


def _compile_serial_unix(
    cache_dir: Path,
    src: Path,
    out: Path,
    opt_flag: str,
    compiler: list[str],
) -> None:
    cmd = [*compiler, "-shared", "-fPIC", opt_flag, "-o", str(out), str(src), f"-I{cache_dir}"]
    logger.info("Serial compile: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=cache_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise CompileError(result.stderr or result.stdout)


def compile_model_library(cache_dir: Path, n_reactions: int = 0) -> Path:
    src = cache_dir / "generated_model.c"
    if not src.exists():
        raise CompileError(f"Missing generated source: {src}")

    c_source = src.read_text(encoding="utf-8")
    source_size = len(c_source.encode("utf-8"))
    chunked = CHUNK_MARKER in c_source[:512]

    if sys.platform == "win32":
        final = cache_dir / "libmodel.dll"
        is_msvc = True
    elif sys.platform == "darwin":
        final = cache_dir / "libmodel.dylib"
        is_msvc = False
    else:
        final = cache_dir / "libmodel.so"
        is_msvc = False

    opt_flag = resolve_compile_opt_flag(
        n_reactions,
        source_size,
        is_msvc=is_msvc,
        chunked=chunked,
    )
    logger.info(
        "Compiling model library (%d bytes, %d reactions, chunked=%s, opt=%s)",
        source_size,
        n_reactions,
        chunked,
        opt_flag,
    )

    tmp = _temp_library_path(cache_dir, final)
    try:
        if is_msvc:
            with timed_phase("C compilation (MSVC serial)", logger=logger):
                _compile_with_msvc(cache_dir, src, tmp, opt_flag)
        else:
            compiler = _find_unix_compiler()
            compiler_name = _compiler_name(compiler)
            sharded = (
                split_sharded_source(c_source)
                if chunked and compiler_name != "cl"
                else None
            )
            with timed_phase("C compilation", logger=logger):
                if sharded is not None and len(sharded[1]) > 1:
                    _compile_sharded_unix(cache_dir, c_source, tmp, opt_flag, compiler)
                else:
                    _compile_serial_unix(cache_dir, src, tmp, opt_flag, compiler)
        out = _publish_library(tmp, final)
    except Exception:
        _cleanup_temp_library(tmp)
        raise

    if not out.exists():
        raise CompileError(f"Expected output library was not created: {out}")
    logger.info("Compiled model library: %s (%d bytes)", out, out.stat().st_size)
    return out
