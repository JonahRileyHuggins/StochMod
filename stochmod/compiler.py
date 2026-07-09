"""Compile generated model C sources into a shared library."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# BNGsim-inspired thresholds: flat generated C compiles superlinearly at -O1/-O2.
BIG_SOURCE_BYTES = 1_000_000
HUGE_SOURCE_BYTES = 8_000_000
MEDIUM_REACTION_THRESHOLD = 500
LARGE_REACTION_THRESHOLD = 2000

class CompileError(RuntimeError):
    pass


def resolve_compile_opt_flag(
    n_reactions: int,
    source_size: int,
    *,
    is_msvc: bool = False,
) -> str:
    """Pick compiler optimization based on model size.

    Mirrors BNGsim's size tiers (see bngsim._codegen._resolve_opt_flag) but caps
    at -O2 — never -O3. Reaction-count thresholds provide an early downgrade for
    models like SPARCED (~3k reactions) before source bytes are written.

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

    if source_size > HUGE_SOURCE_BYTES or n_reactions >= LARGE_REACTION_THRESHOLD:
        return low
    if source_size > BIG_SOURCE_BYTES or n_reactions >= MEDIUM_REACTION_THRESHOLD:
        return medium
    return high


def _find_unix_compiler() -> list[str]:
    for candidate in ("cc", "gcc", "clang"):
        if shutil.which(candidate):
            return [candidate]
    raise CompileError("No C compiler found (need cc, gcc, or clang)")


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
    result = subprocess.run(["cmd", "/c", str(batch)], cwd=cache_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise CompileError(
            "Model library compilation failed:\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


def compile_model_library(cache_dir: Path, n_reactions: int = 0) -> Path:
    src = cache_dir / "generated_model.c"
    if not src.exists():
        raise CompileError(f"Missing generated source: {src}")

    source_size = src.stat().st_size
    if sys.platform == "win32":
        out = cache_dir / "libmodel.dll"
        opt_flag = resolve_compile_opt_flag(n_reactions, source_size, is_msvc=True)
        _compile_with_msvc(cache_dir, src, out, opt_flag)
    elif sys.platform == "darwin":
        out = cache_dir / "libmodel.dylib"
        compiler = _find_unix_compiler()
        opt_flag = resolve_compile_opt_flag(n_reactions, source_size, is_msvc=False)
        cmd = [*compiler, "-shared", "-fPIC", opt_flag, "-o", str(out), str(src), f"-I{cache_dir}"]
        result = subprocess.run(cmd, cwd=cache_dir, capture_output=True, text=True)
        if result.returncode != 0:
            raise CompileError(result.stderr or result.stdout)
    else:
        out = cache_dir / "libmodel.so"
        compiler = _find_unix_compiler()
        opt_flag = resolve_compile_opt_flag(n_reactions, source_size, is_msvc=False)
        cmd = [*compiler, "-shared", "-fPIC", opt_flag, "-o", str(out), str(src), f"-I{cache_dir}"]
        result = subprocess.run(cmd, cwd=cache_dir, capture_output=True, text=True)
        if result.returncode != 0:
            raise CompileError(result.stderr or result.stdout)

    if not out.exists():
        raise CompileError(f"Expected output library was not created: {out}")
    return out
