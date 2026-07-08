"""Compile generated model C sources into a shared library."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


class CompileError(RuntimeError):
    pass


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


def _compile_with_msvc(cache_dir: Path, src: Path, out: Path) -> None:
    vcvars = _find_vcvars64()
    batch = cache_dir / "_build_model.bat"
    batch.write_text(
        "\n".join(
            [
                "@echo off",
                f'call "{vcvars}"',
                f'cl /nologo /LD /O2 /EHsc /Fe:"{out.name}" "{src.name}" /I"{cache_dir}"',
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


def compile_model_library(cache_dir: Path) -> Path:
    src = cache_dir / "generated_model.c"
    if not src.exists():
        raise CompileError(f"Missing generated source: {src}")

    if sys.platform == "win32":
        out = cache_dir / "libmodel.dll"
        _compile_with_msvc(cache_dir, src, out)
    elif sys.platform == "darwin":
        out = cache_dir / "libmodel.dylib"
        compiler = _find_unix_compiler()
        cmd = [*compiler, "-shared", "-fPIC", "-O2", "-o", str(out), str(src), f"-I{cache_dir}"]
        result = subprocess.run(cmd, cwd=cache_dir, capture_output=True, text=True)
        if result.returncode != 0:
            raise CompileError(result.stderr or result.stdout)
    else:
        out = cache_dir / "libmodel.so"
        compiler = _find_unix_compiler()
        cmd = [*compiler, "-shared", "-fPIC", "-O2", "-o", str(out), str(src), f"-I{cache_dir}"]
        result = subprocess.run(cmd, cwd=cache_dir, capture_output=True, text=True)
        if result.returncode != 0:
            raise CompileError(result.stderr or result.stdout)

    if not out.exists():
        raise CompileError(f"Expected output library was not created: {out}")
    return out
