"""Tests for model-library compiler optimization selection."""

from stochmod.compiler import (
    BIG_SOURCE_BYTES,
    HUGE_SOURCE_BYTES,
    LARGE_REACTION_THRESHOLD,
    MEDIUM_REACTION_THRESHOLD,
    resolve_compile_opt_flag,
)


def test_small_model_uses_o2():
    assert resolve_compile_opt_flag(10, 10_000, is_msvc=False) == "-O2"
    assert resolve_compile_opt_flag(10, 10_000, is_msvc=True) == "/O2"


def test_medium_model_by_reaction_count():
    assert (
        resolve_compile_opt_flag(MEDIUM_REACTION_THRESHOLD, 10_000, is_msvc=False)
        == "-O1"
    )


def test_large_model_by_reaction_count():
    assert (
        resolve_compile_opt_flag(LARGE_REACTION_THRESHOLD, 10_000, is_msvc=False)
        == "-O0"
    )
    assert (
        resolve_compile_opt_flag(LARGE_REACTION_THRESHOLD, 10_000, is_msvc=True)
        == "/Od"
    )


def test_medium_model_by_source_size():
    assert (
        resolve_compile_opt_flag(10, BIG_SOURCE_BYTES + 1, is_msvc=False) == "-O1"
    )


def test_large_model_by_source_size():
    assert (
        resolve_compile_opt_flag(10, HUGE_SOURCE_BYTES + 1, is_msvc=False) == "-O0"
    )


def test_never_uses_o3():
    flag = resolve_compile_opt_flag(1, 1, is_msvc=False)
    assert flag in {"-O0", "-O1", "-O2"}
