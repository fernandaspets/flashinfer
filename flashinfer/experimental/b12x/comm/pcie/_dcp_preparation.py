"""Declarative preparation for native PCIe DCP A2A channels.

The declaration captures launch metadata only.  IPC slabs and process groups remain
owned by the already-created channel; selected launchers are retained by the
materialized state and no runtime path consults a compiler cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch

from b12x._lib.compile_pool import CompileJob
from b12x._lib.compile_plan import load_programs
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FixedMemoryRequirements,
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    PreparedCall,
)

from ._tuning import PAIRWISE_THREADS, PAIRWISE_BLOCKS, PcieConfig, PcieQuery, TUNING


_DCP_SURFACES = frozenset(
    {
        "DcpAllToAll.lse_reduce_scatter",
        "DcpAllToAll.all_gather_heads",
        "DcpAllToAll.all_gather_varlen",
        "DcpAllToAll.all_gather_pair",
        "DcpAllToAll.all_gather_pair_kimi_topk",
        "DcpAllToAll.kimi_topk16",
        "DcpAllToAllPool.lse_reduce_scatter",
        "DcpAllToAllPool.all_gather_heads",
        "DcpAllToAllPool.all_gather_pair",
        "DcpAllToAllPool.all_gather_pair_kimi_topk",
        "DcpAllToAllPool.kimi_topk16",
        "kimi_topk16",
    }
)


def _dtype_name(dtype: torch.dtype) -> str:
    return {torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype]


def _runtime(runtime):
    if runtime is None or not hasattr(runtime, "world_size"):
        raise TypeError("DCP preparation requires a live native DCP channel")
    return runtime


def _call_value(call: Mapping[str, object], name: str):
    try:
        return call[name]
    except KeyError:
        raise ValueError(f"DCP preparation call metadata misses {name!r}") from None


def query_from_runtime(runtime, *, surface, call) -> PcieQuery:
    """Extract immutable exact-shape/native-launch metadata from a DCP owner."""
    if surface not in _DCP_SURFACES:
        raise ValueError(f"unsupported DCP preparation surface {surface!r}")
    call = dict(call)
    if surface == "kimi_topk16":
        logits = _call_value(call, "router_logits")
        return PcieQuery(
            surface=surface,
            world_size=1,
            rank=0,
            topology="local",
            call=FrozenMapping({"threads": int(call.get("threads", 256))}),
            setup=FrozenMapping(
                {"device_index": logits.device.index, "max_rows": int(logits.shape[0])}
            ),
        )
    runtime = _runtime(runtime)
    setup = FrozenMapping(
        {
            "device_index": runtime.device.index,
            "max_batch_size": int(runtime.max_batch_size),
            "total_heads": int(runtime.total_heads),
            "head_dim": int(runtime.head_dim),
            "query_head_dim": int(runtime.query_head_dim),
            "slot_bytes": int(runtime._slot_bytes),
            "exchange_chunks": getattr(runtime, "_exchange_chunks", 0),
            "exchange_offset": getattr(runtime, "_exchange_offset", 0),
            "exchange_counter_offset": getattr(runtime, "_exchange_counter_offset", 0),
            "signal_words": len(runtime._signal_ptrs),
            "threads_override": int(runtime._threads_override),
            "blocks_override": int(runtime._block_limit_override),
        }
    )
    if surface.endswith(".all_gather_varlen"):
        from ._gather_preparation import validate_varlen_buffers

        output, counts = call["out"], call["counts"]
        validate_varlen_buffers(runtime, output, counts)
        return PcieQuery(
            surface=surface,
            world_size=runtime.world_size,
            rank=runtime.rank,
            topology="pcie_ipc",
            setup=setup,
            call=FrozenMapping(
                {"capacity": output.shape[1], "bank_bytes": call["bank_bytes"]}
            ),
        )
    requested_threads = int(call.get("threads", 256))
    requested_blocks = int(call.get("block_limit", 16))
    effective_threads, effective_blocks = runtime._resolve_launch_config(
        threads=requested_threads,
        block_limit=requested_blocks,
        max_threads=1024
        if surface.endswith("all_gather_heads") and runtime.world_size == 2
        else 512,
    )
    metadata = {"threads": effective_threads, "block_limit": effective_blocks}
    if surface.endswith("lse_reduce_scatter"):
        value = _call_value(call, "partial_output")
        lse = _call_value(call, "partial_lse")
        metadata.update(
            dtype=_dtype_name(value.dtype),
            shape=tuple(value.shape),
            stride=tuple(value.stride()),
            lse_shape=tuple(lse.shape),
            lse_stride=tuple(lse.stride()),
            natural_log=bool(call.get("is_lse_base_on_e", True)),
        )
    elif surface.endswith("all_gather_heads"):
        value = _call_value(call, "local_input")
        out = call.get("out")
        overlaps = (
            out is not None
            and value.data_ptr() < out.data_ptr() + out.nbytes
            and out.data_ptr() < value.data_ptr() + value.nbytes
        )
        gather_transport = call.get("gather_transport", "barrier")
        has_gate = bool(call.get("has_gate", call.get("gate") is not None))
        rank_major_out = bool(call.get("rank_major_out", False))
        if has_gate and gather_transport not in ("barrier", "word_exchange"):
            raise ValueError(
                "gated all_gather_heads requires barrier or word_exchange transport"
            )
        if rank_major_out and gather_transport != "barrier":
            raise ValueError(
                "rank_major_out all_gather_heads requires barrier transport"
            )
        metadata.update(
            dtype=str(value.dtype),
            shape=tuple(value.shape),
            stride=tuple(value.stride()),
            gather_transport=gather_transport,
            disjoint_output=not overlaps,
            word_aligned=value.data_ptr() % 4 == 0
            and (out is None or out.data_ptr() % 4 == 0),
            pack_aligned=value.data_ptr() % 16 == 0
            and (out is None or out.data_ptr() % 16 == 0),
        )
        if has_gate:
            metadata["has_gate"] = True
        if rank_major_out:
            metadata["rank_major_out"] = True
        if gather_transport != "word_exchange":
            from ._dcp_a2a_cute import _gather_pull_enabled

            metadata["gather_pull"] = (
                bool(call["gather_pull"])
                if call.get("gather_pull") is not None
                else _gather_pull_enabled(int(runtime.world_size))
            )
        if "submode" in call:
            metadata["submode"] = call["submode"]
        if "active_blocks" in call:
            metadata["active_blocks"] = int(call["active_blocks"])
    elif surface.endswith("all_gather_pair"):
        from .pcie_dcp_a2a import _pair_outputs_disjoint

        first, second = (
            _call_value(call, "local_first"),
            _call_value(call, "local_second"),
        )
        metadata.update(
            first_dtype=str(first.dtype),
            second_dtype=str(second.dtype),
            first_shape=tuple(first.shape),
            second_shape=tuple(second.shape),
            row_blocks=call.get("row_blocks", 1),
            load_batch=call.get("load_batch", 1),
            disjoint_output=_pair_outputs_disjoint(
                first, second, call.get("out_first"), call.get("out_second")
            ),
        )
    elif surface.endswith("all_gather_pair_kimi_topk"):
        if (down := call.get("local_down")) is not None and down.shape[0] != 1:
            from .pcie_dcp_a2a import _check_four_row_route

            _check_four_row_route(
                runtime,
                down,
                call["local_router"],
                call["correction_bias"],
                call.get("out_down"),
                call.get("out_logits"),
                call.get("topk_weights"),
                call.get("topk_ids"),
            )
            threads, _ = runtime._resolve_launch_config(threads=512, block_limit=1)
            metadata.update(
                rows=int(down.shape[0]), route_transport="separate", threads=threads
            )
        else:
            metadata["threads"] = 512
        metadata["row_blocks"] = call.get("row_blocks", 1)
        metadata["load_batch"] = call.get("load_batch", 1)
    elif surface.endswith("kimi_topk16"):
        metadata["threads"] = int(call.get("threads", 256))
    if surface.endswith(("lse_reduce_scatter", "all_gather_heads")):
        out = call.get("out")
        heads = (
            runtime.heads_per_rank
            if surface.endswith("lse_reduce_scatter")
            else runtime.total_heads
        )
        shape = (value.shape[0], heads, value.shape[-1])
        metadata.update(
            out_shape=tuple(out.shape) if out is not None else shape,
            out_stride=tuple(out.stride())
            if out is not None
            else (heads * shape[-1], shape[-1], 1),
        )
    return PcieQuery(
        surface=surface,
        world_size=int(runtime.world_size),
        rank=int(runtime.rank),
        topology="pcie_ipc",
        call=FrozenMapping(metadata),
        setup=setup,
    )


def _compile_dcp_surface_context_key(query_payload, ordinal):
    payload = dict(query_payload)
    surface = payload.get("surface", "")
    if isinstance(surface, str) and surface.endswith("all_gather_heads"):
        call = dict(payload.get("call", ()))
        if call.get("gather_transport") != "word_exchange":
            from . import _dcp_a2a_cute as cute

            resolved_pull = (
                bool(call["gather_pull"])
                if "gather_pull" in call
                else bool(cute._gather_pull_enabled(int(payload["world_size"])))
            )
            return (
                resolved_pull,
                int(cute._GATHER_PULL_MIN_BYTES if resolved_pull else 0),
            )
    return ()


@program_cache(scope="preparation", context_key=_compile_dcp_surface_context_key)
def compile_dcp_surface(query_payload, ordinal):
    """Compile every eager/graph native variant represented by a declaration."""
    from . import _dcp_a2a_cute as cute
    from ._tuning import _validate_query

    query = PcieQuery(**dict(query_payload))
    _validate_query(query, None, check_storage=False)
    call = query.call
    surface = query.surface
    with torch.cuda.device(ordinal):
        if surface == "kimi_topk16" or surface.endswith("kimi_topk16"):
            return {False: cute._get_compiled_kimi_topk16(int(call["threads"]))}
        if surface.endswith("lse_reduce_scatter"):
            pairwise = call.get("payload_schedule") == "pairwise"
            hier_dcp8 = (
                query.world_size in (4, 8)
                and not pairwise
                and int(query.setup["head_dim"]) == 512
            )
            return {
                slot: cute._get_compiled_lse_reduce_scatter(
                    query.world_size,
                    query.rank,
                    call["dtype"],
                    int(call["threads"]),
                    slot,
                    pairwise,
                    hier_dcp8,
                )
                for slot in (False, True)
            }
        if surface.endswith("all_gather_heads"):
            has_gate = bool(call.get("has_gate", False))
            rank_major_out = bool(call.get("rank_major_out", False))
            if call.get("gather_transport") == "word_exchange":
                from ._word_exchange import compile_word_exchange

                element_bytes = 1 if call["dtype"] == "torch.float8_e4m3fn" else 2
                row_words = call["shape"][1] * call["shape"][2] * element_bytes // 4
                program = compile_word_exchange(
                    query.rank,
                    query.world_size,
                    row_words,
                    int(call["threads"]),
                    int(call["block_limit"]),
                    int(query.setup["exchange_chunks"]),
                    has_gate=has_gate,
                )
                return {False: program, True: program}
            return {
                slot: cute._get_compiled_all_gather_heads(
                    query.world_size,
                    query.rank,
                    int(call["threads"]),
                    slot,
                    has_gate=has_gate,
                    rank_major_out=rank_major_out,
                    gather_pull=call.get("gather_pull"),
                )
                for slot in (False, True)
            }
        if surface.endswith("all_gather_pair_kimi_topk"):
            if (rows := int(call.get("rows", 1))) > 1:
                from ._kimi_route_cute import compile_four_row_route

                return {
                    slot: compile_four_row_route(
                        query.rank,
                        slot,
                        call["route_transport"] == "row",
                        call["threads"],
                        rows=rows,
                        world_size=query.world_size,
                    )
                    for slot in (False, True)
                }
            return {
                slot: cute._get_compiled_all_gather_pair(
                    query.world_size, query.rank, 512, slot, True
                )
                for slot in (False, True)
            }
        if surface.endswith("all_gather_pair"):
            return {
                slot: cute._get_compiled_all_gather_pair(
                    query.world_size,
                    query.rank,
                    int(call["threads"]),
                    slot,
                    False,
                    int(call.get("row_blocks", 1)),
                    int(call.get("load_batch", 1)),
                )
                for slot in (False, True)
            }
    raise ValueError(f"unsupported DCP preparation surface {surface!r}")


@dataclass(frozen=True)
class _DcpExecutionState:
    query: PcieQuery
    runtime: object
    launchers: Mapping[bool, object]

    def require_runtime(self, runtime):
        if runtime is not self.runtime:
            raise ValueError("DCP plan belongs to a different channel owner")
        if (runtime.rank, runtime.world_size) != (
            self.query.rank,
            self.query.world_size,
        ):
            raise ValueError("DCP runtime identity differs from preparation")

    def launcher(self, device_slot_selection: bool):
        try:
            return self.launchers[bool(device_slot_selection)]
        except KeyError:
            raise RuntimeError(
                "DCP plan lacks its required eager/graph launcher"
            ) from None

    def run(self, **call):
        """Run a bound call without reentering preparation or compiler caches."""
        surface = self.query.surface
        if surface.endswith("lse_reduce_scatter"):
            return self.runtime._lse_reduce_scatter_on_device(
                call["partial_output"],
                call["partial_lse"],
                call.get("out"),
                state=self,
                is_lse_base_on_e=call.get("is_lse_base_on_e", True),
                threads=call.get("threads", self.query.call["threads"]),
                block_limit=call.get("block_limit", self.query.call["block_limit"]),
            )
        if surface.endswith("all_gather_heads"):
            gate_kwargs = {"gate": call["gate"]} if call.get("gate") is not None else {}
            return self.runtime._all_gather_heads_on_device(
                call["local_input"],
                call.get("out"),
                state=self,
                threads=call.get("threads", self.query.call["threads"]),
                block_limit=call.get("block_limit", self.query.call["block_limit"]),
                **gate_kwargs,
            )
        if surface.endswith("all_gather_pair_kimi_topk"):
            return self.runtime._all_gather_pair_kimi_topk_on_device(
                call["local_down"],
                call["local_router"],
                call["correction_bias"],
                call.get("out_down"),
                call.get("topk_weights"),
                call.get("topk_ids"),
                out_logits=call.get("out_logits"),
                state=self,
            )
        if surface.endswith("all_gather_pair"):
            return self.runtime._all_gather_pair_on_device(
                call["local_first"],
                call["local_second"],
                call.get("out_first"),
                call.get("out_second"),
                state=self,
                threads=call.get("threads", 512),
            )
        if surface == "kimi_topk16":
            from ._dcp_a2a_cute import kimi_topk16

            logits, bias = call["router_logits"], call["correction_bias"]
            weights = call.get("output_weights")
            ids = call.get("output_ids")
            if weights is None or ids is None:
                raise ValueError("Kimi preparation requires caller-owned outputs")
            kimi_topk16(
                router_logits_ptr=logits.data_ptr(),
                correction_bias_ptr=bias.data_ptr(),
                output_weights_ptr=weights.data_ptr(),
                output_ids_ptr=ids.data_ptr(),
                rows=int(logits.shape[0]),
                threads=call.get("threads", 256),
                launcher=self.launcher(False),
            )
            return weights, ids
        if surface.endswith("kimi_topk16"):
            return self.runtime._kimi_topk16_on_device(
                call["router_logits"],
                call["correction_bias"],
                call.get("output_weights"),
                call.get("output_ids"),
                state=self,
                threads=call.get("threads", 256),
            )
        raise ValueError(f"unsupported DCP execution surface {surface!r}")


def plan(
    query: PcieQuery,
    *,
    runtime=None,
    invocation=FrozenMapping(),
    override: PcieConfig | None = None,
) -> Plan:
    """Declare one fixed DCP collective or local Kimi top-k execution."""
    if not isinstance(query, PcieQuery):
        raise TypeError("query must be PcieQuery")
    if query.surface not in _DCP_SURFACES:
        raise ValueError(f"unsupported DCP preparation surface {query.surface!r}")
    if query.surface == "kimi_topk16":
        if runtime is not None:
            runtime = _runtime(runtime)
    else:
        runtime = _runtime(runtime)
        if (runtime.rank, runtime.world_size) != (query.rank, query.world_size):
            raise ValueError("DCP query does not match its runtime owner")
    if invocation:
        raise ValueError("DCP invocation semantics belong in PcieQuery")

    from ._gather_preparation import GATHER_MODES, plan as gather_plan

    if (
        query.surface.endswith(".all_gather_heads")
        and query.call.get("gather_transport") in GATHER_MODES
    ):
        return gather_plan(
            query, runtime=runtime, invocation=invocation, override=override
        )

    if query.surface.endswith(".all_gather_varlen"):
        from ._gather_preparation import varlen_plan

        return varlen_plan(
            query, runtime=runtime, invocation=invocation, override=override
        )

    def materialize(selection, device):
        launchers = load_programs(
            compile_dcp_surface(TUNING.encode_query(query), device.ordinal)
        )
        if query.call.get("payload_schedule") == "pairwise":
            from ._launch_geometry import validate_cluster_residency

            for launcher in launchers.values():
                validate_cluster_residency(
                    launcher,
                    PAIRWISE_BLOCKS,
                    PAIRWISE_THREADS,
                    PAIRWISE_BLOCKS,
                    device=runtime.device,
                )
        return _DcpExecutionState(query, runtime, MappingProxyType(dict(launchers)))

    owned = getattr(runtime, "_owned_buffers", ())
    resident = (
        sum(buffer.nbytes for buffer in owned)
        if owned
        else int(getattr(runtime, "_slot_bytes", 0)) * 2
    )
    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(invocation),
        override=override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.comm.pcie._dcp_preparation:compile_dcp_surface",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=FixedMemoryRequirements(
            MemoryRequirements(
                persistent=(
                    ()
                    if query.surface == "kimi_topk16"
                    else (
                        PersistentMemory(
                            ("pcie-dcp-runtime", id(runtime)), resident, resident
                        ),
                    )
                )
            )
        ),
        _materialize=materialize,
        _device=getattr(runtime, "device", None),
    )


def prepare_call(state: _DcpExecutionState, **call):
    """Bind caller-owned DCP tensors and prime the retained native launcher."""
    if not isinstance(state, _DcpExecutionState):
        raise TypeError("DCP callback requires its materialized state")
    surface = state.query.surface
    if surface.endswith("all_gather_pair_kimi_topk"):
        output = (call.get("out_down"), call.get("topk_weights"), call.get("topk_ids"))
    elif surface.endswith("all_gather_pair"):
        output = (call.get("out_first"), call.get("out_second"))
    elif surface.endswith("kimi_topk16"):
        output = (call.get("output_weights"), call.get("output_ids"))
    else:
        output = call.get("out")
    return PreparedCall(run=lambda: state.run(**call), output=output)


__all__ = ["query_from_runtime", "plan", "prepare_call"]
