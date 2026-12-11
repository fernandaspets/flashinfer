"""Metadata-only preparation and retained native unquantized projections."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.dsmem import sm120_dsmem_context_key
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled, sm120_decode_pdl_default
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import plan_from_handle, require_prepared

from ._tuning import TUNING, GemvConfig, GemvQuery


def _is_aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def query_from_call(x, weight, *, bias=None, out=None, output_dtype=None):
    """Capture geometry, numerical types and layout eligibility without GPU work."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("projection requires source[M,K] and weight[N,K]")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("projection operands must share a device")
    dtype = x.dtype if output_dtype is None else output_dtype
    if out is not None:
        if output_dtype is not None and out.dtype != output_dtype:
            raise ValueError("output_dtype disagrees with caller-owned output")
        dtype = out.dtype
    query = GemvQuery(
        source_dtype=str(x.dtype).removeprefix("torch."),
        weight_dtype=str(weight.dtype).removeprefix("torch."),
        max_rows=int(x.shape[0]),
        in_features=int(x.shape[1]),
        out_features=int(weight.shape[0]),
        source_contiguous=x.is_contiguous(),
        source_aligned=_is_aligned(x),
        weight_contiguous=weight.is_contiguous(),
        weight_aligned=_is_aligned(weight),
        output_dtype=str(dtype).removeprefix("torch."),
        output_contiguous=out is None or out.is_contiguous(),
        output_aligned=out is None or _is_aligned(out),
        bias_dtype=None if bias is None else str(bias.dtype).removeprefix("torch."),
    )
    TUNING.validate_query(query, None)
    return query


def _bf16_gemv_pdl_key(query_payload, config_payload, ordinal):
    del config_payload
    max_rows = (
        query_payload.get("max_rows") if isinstance(query_payload, dict) else None
    )
    default_dsmem = isinstance(max_rows, int) and max_rows <= 16
    return (
        sm120_consumer_pdl_enabled(
            ordinal,
            env_var="B12X_BF16_GEMV_PDL",
            default=sm120_decode_pdl_default(ordinal),
        ),
        sm120_dsmem_context_key(
            ordinal, env_var="B12X_TC_GEMV_DSMEM_SPLIT", default=default_dsmem
        ),
    )


@program_cache(scope="preparation", context_key=_bf16_gemv_pdl_key)
def compile_gemv(query_payload, config_payload, ordinal):
    """Compile only the selected kernel and retain its runtime launcher."""
    query = GemvQuery(**dict(query_payload))
    config = GemvConfig(**dict(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    if config.backend == "torch":
        return {}
    if config.backend == "prefill":
        from ._prefill import compile_prefill

        launcher = compile_prefill(
            ordinal,
            query.max_rows,
            query.out_features,
            query.in_features,
            query.output_dtype,
            prefill_tile=config.prefill_tile,
        )
    elif config.backend == "tc":
        from ._tensor_core import compile_tc_projection

        launcher = compile_tc_projection(
            ordinal,
            query.max_rows,
            config.split_k,
            query.out_features,
            query.in_features,
            query.output_dtype,
            query.bias_dtype,
        )
    else:
        from ._kernel import compile_projection

        launcher = compile_projection(
            ordinal,
            config.backend,
            config.rows_per_tile,
            query.out_features,
            query.in_features,
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
            query.bias_dtype,
            config.block_threads,
        )
    return {"gemv": launcher}


def _torch_projection(x, weight, out, bias):
    if out.dtype == torch.float32:
        torch.mm(x, weight.T, out_dtype=torch.float32, out=out)
    elif bias is None:
        torch.mm(x, weight.T, out=out)
    else:
        torch.addmm(bias, x, weight.T, out=out)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


@dataclass(frozen=True)
class _GemvExecutionState:
    query: GemvQuery
    device: torch.device
    launcher: object
    tc_split_k: int = 1
    required_workspace: int = 0

    def run(self, x, weight, *, out=None, bias=None, workspace=None):
        from ._kernel import _validate

        query = self.query
        if x.device != self.device or weight.device != self.device:
            raise ValueError("projection operands differ from the prepared device")
        if (
            x.ndim != 2
            or x.shape[1] != query.in_features
            or x.shape[0] > query.max_rows
        ):
            raise ValueError("projection source exceeds its declared geometry")
        if tuple(weight.shape) != (query.out_features, query.in_features):
            raise ValueError("projection weight geometry differs from preparation")
        if (
            str(x.dtype).removeprefix("torch.") != query.source_dtype
            or str(weight.dtype).removeprefix("torch.") != query.weight_dtype
        ):
            raise ValueError("projection operand dtypes differ from preparation")
        if (
            None if bias is None else str(bias.dtype).removeprefix("torch.")
        ) != query.bias_dtype:
            raise ValueError("projection bias differs from preparation")
        if out is None:
            out = torch.empty(
                (x.shape[0], query.out_features),
                dtype=getattr(torch, query.output_dtype),
                device=self.device,
            )
        if str(out.dtype).removeprefix("torch.") != query.output_dtype:
            raise ValueError("projection output dtype differs from preparation")
        for name, tensor in (("source", x), ("weight", weight), ("output", out)):
            if getattr(query, f"{name}_contiguous") and not tensor.is_contiguous():
                raise ValueError(f"projection {name} must retain contiguous layout")
            if getattr(query, f"{name}_aligned") and not _is_aligned(tensor):
                raise ValueError(f"projection {name} must retain 16-byte alignment")
        if workspace is not None:
            if (
                workspace.dtype != torch.uint8
                or workspace.device != self.device
                or not workspace.is_contiguous()
            ):
                raise ValueError(
                    "projection workspace must be contiguous uint8 storage on the prepared device"
                )
            if self.required_workspace:
                if workspace.numel() < self.required_workspace:
                    raise ValueError(
                        f"projection workspace requires at least {self.required_workspace} bytes, "
                        f"got {workspace.numel()}"
                    )
                if not _is_aligned(workspace):
                    raise ValueError("projection workspace must be 16-byte aligned")
                if _tensors_overlap(workspace, out):
                    raise ValueError("projection workspace must not overlap output")
        _validate(x, weight, out, bias)
        if x.shape[0]:
            if self.required_workspace:
                # Callers wired through ScratchArena pass a disjoint workspace;
                # callers without a workspace allocate stream-local temporary
                # storage so concurrent streams never alias split-K buffers.
                scratch = (
                    workspace
                    if workspace is not None
                    else torch.empty(
                        self.required_workspace,
                        dtype=torch.uint8,
                        device=self.device,
                    )
                )
                self.launcher(x, weight, out, bias, scratch=scratch, flags=None)
            else:
                self.launcher(x, weight, out, bias)
        return out


def plan(query: GemvQuery, *, invocation=FrozenMapping(), override=None) -> Plan:
    if not isinstance(query, GemvQuery):
        raise TypeError("projection plan requires GemvQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("projection invocation semantics belong in GemvQuery")
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, device):
        if config.backend == "torch":
            return ()
        return (
            CompileJob.create(
                "b12x.gemm.bf16_gemv._preparation:compile_gemv",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        TUNING.validate_config(query, config, device)
        if config.backend == "tc" and config.split_k > 1:
            from b12x._lib.scratch import scratch_buffer_spec
            from ._tensor_core import tc_gemv_auto_dsmem, tc_splitk_workspace_bytes

            if tc_gemv_auto_dsmem(
                device.ordinal,
                query.max_rows,
                config.split_k,
                query.out_features,
                query.in_features,
            ):
                return MemoryRequirements()
            total = tc_splitk_workspace_bytes(
                query.max_rows, query.out_features, config.split_k
            )
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        "bf16_gemv.tc_splitk",
                        nbytes=total,
                        device=torch.device("cuda", device.ordinal),
                    ),
                ),
            )
        return MemoryRequirements()

    def materialize(selection, device):
        if selection.config.backend == "torch":
            return _GemvExecutionState(
                query, torch.device("cuda", device.ordinal), _torch_projection
            )
        programs = compile_gemv(
            compile_query,
            TUNING.encode_config(selection.config),
            device.ordinal,
        )
        load_programs(programs)
        resolved = torch.device("cuda", device.ordinal)
        tc_split_k = 1
        required_workspace = 0
        if (
            selection.config.backend == "tc"
            and selection.config.split_k > 1
            and not getattr(programs["gemv"], "use_dsmem", False)
        ):
            from ._tensor_core import tc_splitk_workspace_bytes

            tc_split_k = int(selection.config.split_k)
            required_workspace = tc_splitk_workspace_bytes(
                query.max_rows, query.out_features, tc_split_k
            )
        return attach_programs(
            _GemvExecutionState(
                query,
                resolved,
                programs["gemv"],
                tc_split_k=tc_split_k,
                required_workspace=required_workspace,
            ),
            programs,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=True,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
    )


@torch.library.custom_op("b12x::bf16_gemv_small_n", mutates_args=())
def bf16_gemv_small_n(
    x: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias)


@bf16_gemv_small_n.register_fake
def _bf16_gemv_small_n_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op("b12x::bf16_gemv_small_n_out", mutates_args=("out",))
def bf16_gemv_small_n_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias
    )


@bf16_gemv_small_n_out.register_fake
def _bf16_gemv_small_n_out_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_workspace", mutates_args=("workspace",)
)
def bf16_gemv_small_n_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    state = require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device)
    if output_dtype is not None and output_dtype != getattr(
        torch, state.query.output_dtype
    ):
        raise ValueError("output_dtype differs from preparation")
    return state.run(x, weight, bias=bias, workspace=workspace)


@bf16_gemv_small_n_workspace.register_fake
def _bf16_gemv_small_n_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=x.dtype if output_dtype is None else output_dtype,
    )


@torch.library.custom_op(
    "b12x::bf16_gemv_small_n_out_workspace", mutates_args=("out", "workspace")
)
def bf16_gemv_small_n_out_workspace(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    require_prepared(plan_from_handle(plan_handle), "gemm.bf16_gemv", x.device).run(
        x, weight, out=out, bias=bias, workspace=workspace
    )


@bf16_gemv_small_n_out_workspace.register_fake
def _bf16_gemv_small_n_out_workspace_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    bias: torch.Tensor | None = None,
) -> None:
    return None
