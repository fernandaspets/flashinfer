"""The deterministic MoE top-k sum plans one program on every tensor-parallel rank.

Tensor-parallel ranks race a declaration under one shared key that includes
the planned program keys of its candidates. Each rank plans on its own CUDA
ordinal, so a program key that held the ordinal gave every rank a different
race key, and sharded tuning stopped with "tuning races differ across ranks".

Compile planning runs in spawned offline compiler workers, the same process
shape the compile pool uses, so the host test needs no GPU.
"""

from __future__ import annotations

import multiprocessing
import os

import pytest

PRODUCT_NAME = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"


def _planned_programs(ordinal: int, connection) -> None:
    try:
        import torch

        from b12x._lib import compile_pool
        from b12x._lib.compile_pool import CompileJob, describe_compilation

        activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
        compile_pool._initialize_worker(
            ordinal,
            (12, 0),
            f"00000000-0000-0000-0000-00000000000{ordinal}",
            PRODUCT_NAME,
            188,
            101376,
            102400,
            activity,
        )
        programs = []
        for ids_dtype in (torch.int32, torch.int64):
            job = CompileJob.create(
                "b12x.moe.fused_moe._impl:_get_compact_topk_sum_launcher",
                k=5120,
                num_topk=6,
                num_experts=384,
                ids_dtype=ids_dtype,
                use_pdl=True,
                device=torch.device("cuda", ordinal),
            )
            programs.extend(
                (program.dialect, program.key)
                for program in describe_compilation(job).programs
            )
        connection.send(("ok", sorted(programs)))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def _plan_on_rank(ordinal: int, cache_dir) -> list[tuple[str, str]]:
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    environment = {
        "CUDA_VISIBLE_DEVICES": "",
        "B12X_COMPILE_CACHE_DIR": str(cache_dir / "compile"),
        "TRITON_CACHE_DIR": str(cache_dir / "triton"),
    }
    previous = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    try:
        process = context.Process(target=_planned_programs, args=(ordinal, child))
        process.start()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    child.close()
    try:
        status, result = parent.recv()
    finally:
        process.join(timeout=600)
    if status != "ok":
        raise AssertionError(f"offline top-k sum planning failed: {result}")
    return result


def test_compact_topk_sum_program_keys_match_across_ranks(tmp_path) -> None:
    pytest.importorskip("cutlass")
    planned = [_plan_on_rank(ordinal, tmp_path) for ordinal in (0, 3)]
    assert len(planned[0]) == 2
    assert planned[0] == planned[1]
