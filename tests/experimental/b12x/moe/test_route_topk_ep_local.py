"""CPU contract/validation tests and CUDA parity/graph-replay tests for fused EP-local route_topk."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.moe import fused_moe
from b12x.moe._shared import routing
from b12x.moe.fused_moe import _preparation, _token_outer
from b12x.moe.fused_moe._preparation import (
    RouteTopKInvocation,
    _RouteTopKState,
    compile_route_topk,
    plan_route_topk,
)
from b12x.moe.fused_moe._tuning import (
    ROUTE_TUNING,
    MoeRouteQuery,
    route_contract_for_query,
)
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.session import _declaration_key

_CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)


@dataclass(frozen=True)
class _TensorMetadata:
    shape: tuple[int, ...]
    dtype: torch.dtype
    strides: tuple[int, ...]
    device: torch.device = torch.device("cuda", 0)
    is_cuda: bool = True

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def stride(self, axis: int) -> int:
        return self.strides[axis]


class _CompiledLauncher:
    def __init__(self) -> None:
        self.calls = []

    def __getitem__(self, grid):
        def run(*args, stream=None):
            self.calls.append((grid, args, stream))

        return run


def _ref_filter_local_ep_routes(
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    total_experts: int,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0 <= rank < world_size:
        return (
            torch.full_like(ids, -1, dtype=torch.int32),
            torch.zeros_like(weights),
        )
    if layout == "interleaved":
        owned = (ids >= 0) & ((ids % world_size) == rank)
        mapped = torch.div(ids, world_size, rounding_mode="trunc")
    else:
        per_rank = total_experts // world_size
        lo = rank * per_rank
        hi = lo + per_rank
        owned = (ids >= lo) & (ids < hi)
        mapped = ids - lo
    return (
        torch.where(owned, mapped, -1).to(torch.int32),
        weights.masked_fill(~owned, 0.0),
    )


def _sample_query(**overrides) -> MoeRouteQuery:
    base = dict(
        num_tokens=64,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        renormalize=True,
        has_correction_bias=True,
        has_image_correction_bias=False,
        has_image_mask=False,
        routed_scaling_factor=1.0,
        logits_row_stride=384,
        topk_row_stride=6,
        ids_row_stride=6,
        weights_row_stride=6,
    )
    base.update(overrides)
    return MoeRouteQuery(**base)


def _sample_cuda_route_meta(
    num_tokens: int = 7, num_experts: int = 384, top_k: int = 6
):
    logits = _TensorMetadata(
        (num_tokens, num_experts), torch.bfloat16, (num_experts, 1)
    )
    selected = _TensorMetadata((num_tokens, top_k), torch.float32, (top_k, 1))
    ids = _TensorMetadata((num_tokens, top_k), torch.int32, (top_k, 1))
    weights = _TensorMetadata((num_tokens, top_k), torch.float32, (top_k, 1))
    return logits, selected, ids, weights


def test_route_tuning_contract_v23_invariance_and_v24_ep_local():
    q_default = _sample_query()
    c_default = route_contract_for_query(q_default)
    assert c_default is ROUTE_TUNING
    assert c_default.query_schema_version == 23
    encoded = c_default.encode_query(q_default)
    assert "ep_world_size" not in encoded
    assert "ep_layout" not in encoded
    assert set(encoded.keys()) == c_default.query_fields
    c_default.validate_query(q_default, None)

    for layout in ("interleaved", "contiguous"):
        q_single = _sample_query(ep_world_size=1, ep_layout=layout)
        assert route_contract_for_query(q_single).encode_query(q_single) == encoded

    for layout in ("interleaved", "contiguous"):
        q_ep = _sample_query(ep_world_size=4, ep_layout=layout)
        c_ep = route_contract_for_query(q_ep)
        assert c_ep is not ROUTE_TUNING
        assert c_ep.query_schema_version == 24
        assert len(c_ep.source_fingerprint) == 64
        assert replace(c_ep).source_fingerprint == c_ep.source_fingerprint
        encoded_ep = c_ep.encode_query(q_ep)
        assert encoded_ep["ep_world_size"] == 4
        assert encoded_ep["ep_layout"] == layout
        assert set(encoded_ep.keys()) == c_ep.query_fields
        c_ep.validate_query(q_ep, None)


def test_route_topk_invocation_and_plan_contract_selection():
    inv_default = RouteTopKInvocation(
        num_tokens=32,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        ep_world_size=1,
        ep_layout="contiguous",
    )
    q_default = inv_default.query()
    assert q_default.ep_world_size == 1
    assert q_default.ep_layout == "interleaved"
    plan_default = plan_route_topk(inv_default)
    assert plan_default.contract is ROUTE_TUNING
    assert plan_default.contract.query_schema_version == 23

    inv_ep = RouteTopKInvocation(
        num_tokens=32,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        ep_world_size=4,
        ep_layout="contiguous",
    )
    plan_ep = plan_route_topk(inv_ep)
    assert plan_ep.contract is not ROUTE_TUNING
    assert plan_ep.contract.query_schema_version == 24
    assert plan_ep.query.ep_world_size == 4
    assert plan_ep.query.ep_layout == "contiguous"


def test_route_topk_invocation_preserves_invalid_layout_when_single_rank(monkeypatch):
    stub_kernel = SimpleNamespace(warmup=lambda *args, **kwargs: "compiled")
    monkeypatch.setattr(routing, "_route_topk_kernel", stub_kernel)
    monkeypatch.setattr(_preparation, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    inv_valid = RouteTopKInvocation(
        num_tokens=32,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        ep_world_size=1,
        ep_layout="interleaved",
    )
    inv_bad = RouteTopKInvocation(
        num_tokens=32,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        ep_world_size=1,
        ep_layout="striped",
    )
    q_bad = inv_bad.query()
    assert q_bad.ep_layout == "striped"
    encoded = q_bad.to_dict()
    assert encoded["ep_world_size"] == 1
    assert encoded["ep_layout"] == "striped"
    assert _declaration_key(plan_route_topk(inv_bad)) != _declaration_key(
        plan_route_topk(inv_valid)
    )
    contract = route_contract_for_query(q_bad)
    with pytest.raises(ValueError, match="ep_layout"):
        contract.validate_query(q_bad, None)
    with pytest.raises(ValueError, match="ep_layout"):
        compile_route_topk(contract.encode_query(q_bad), 0)


@pytest.mark.parametrize("bad_world_size", [0, -2, True, False, None, "4", 1.0, 1.5])
def test_non_int_ep_world_size_reaches_value_error_validation(
    monkeypatch, bad_world_size
):
    stub_kernel = SimpleNamespace(warmup=lambda *args, **kwargs: "compiled")
    monkeypatch.setattr(routing, "_route_topk_kernel", stub_kernel)
    monkeypatch.setattr(_preparation, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    inv_valid = RouteTopKInvocation(
        num_tokens=32,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        ep_world_size=1,
        ep_layout="interleaved",
    )
    inv = RouteTopKInvocation(
        num_tokens=32,
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
        ep_world_size=bad_world_size,
        ep_layout="contiguous",
    )
    q_inv = inv.query()
    assert q_inv.ep_world_size == bad_world_size
    assert type(q_inv.ep_world_size) is type(bad_world_size)
    assert q_inv.ep_layout == "contiguous"
    encoded = q_inv.to_dict()
    assert "ep_world_size" in encoded
    assert encoded["ep_world_size"] == bad_world_size
    assert type(encoded["ep_world_size"]) is type(bad_world_size)
    assert encoded["ep_layout"] == "contiguous"
    assert _declaration_key(plan_route_topk(inv)) != _declaration_key(
        plan_route_topk(inv_valid)
    )
    contract = route_contract_for_query(q_inv)
    assert contract is ROUTE_TUNING
    with pytest.raises(ValueError, match="ep_world_size"):
        contract.validate_query(q_inv, None)
    with pytest.raises(ValueError, match="ep_world_size"):
        compile_route_topk(contract.encode_query(q_inv), 0)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"ep_world_size": 0}, "ep_world_size"),
        ({"ep_world_size": -2}, "ep_world_size"),
        ({"ep_world_size": True}, "ep_world_size"),
        ({"ep_world_size": None}, "ep_world_size"),
        ({"ep_world_size": "4"}, "ep_world_size"),
        ({"ep_world_size": 5}, "ep_world_size"),
        ({"ep_world_size": 1, "ep_layout": "striped"}, "ep_layout"),
        ({"ep_world_size": 4, "ep_layout": "striped"}, "ep_layout"),
    ],
)
def test_route_query_validation_rejects_invalid_ep_parameters(kwargs, match):
    query = _sample_query(**kwargs)
    with pytest.raises(ValueError, match=match):
        route_contract_for_query(query).validate_query(query, None)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"ep_world_size": 0}, "ep_world_size"),
        ({"ep_world_size": -2}, "ep_world_size"),
        ({"ep_world_size": True}, "ep_world_size"),
        ({"ep_world_size": None}, "ep_world_size"),
        ({"ep_world_size": "4"}, "ep_world_size"),
        ({"ep_world_size": 5}, "ep_world_size"),
        ({"ep_world_size": 1, "ep_layout": "striped"}, "ep_layout"),
        ({"ep_world_size": 4, "ep_layout": "striped"}, "ep_layout"),
        ({"ep_world_size": 4, "ep_rank": None}, "ep_rank must be int32"),
        (
            {
                "ep_world_size": 4,
                "ep_rank": _TensorMetadata((2,), torch.int32, (1,)),
            },
            "ep_rank must be int32",
        ),
        (
            {
                "ep_world_size": 4,
                "ep_rank": _TensorMetadata((), torch.int32, ()),
            },
            "ep_rank must be int32",
        ),
        (
            {
                "ep_world_size": 4,
                "ep_rank": _TensorMetadata((1,), torch.int64, (1,)),
            },
            "ep_rank must be int32",
        ),
        (
            {
                "ep_world_size": 4,
                "ep_rank": _TensorMetadata(
                    (1,), torch.int32, (1,), device=torch.device("cuda", 1)
                ),
            },
            "ep_rank must be int32",
        ),
        (
            {
                "ep_world_size": 1,
                "ep_rank": _TensorMetadata((1,), torch.int32, (1,)),
            },
            "ep_rank must be None",
        ),
    ],
)
def test_route_topk_direct_validation_rejects_invalid_ep_arguments(kwargs, match):
    logits, selected, ids, weights = _sample_cuda_route_meta()
    with pytest.raises(ValueError, match=match):
        routing.route_topk(logits, selected, ids, weights, renormalize=True, **kwargs)


@pytest.mark.parametrize("ep_layout", ["interleaved", "contiguous"])
@pytest.mark.parametrize("score_func", ["softmax", "sqrtsoftplus", "sigmoid"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("sm_version", [90, 120])
def test_prepared_route_ep_local_uses_complete_positional_abi(
    monkeypatch, ep_layout, score_func, with_bias, sm_version
):
    monkeypatch.setattr(routing, "get_sm_version", lambda _dev: sm_version)
    logits = _TensorMetadata((7, 384), torch.bfloat16, (400, 1))
    selected = _TensorMetadata((7, 6), torch.float32, (9, 1))
    ids = _TensorMetadata((7, 6), torch.int32, (8, 1))
    weights = _TensorMetadata((7, 6), torch.float32, (10, 1))
    bias = _TensorMetadata((384,), torch.float32, (1,)) if with_bias else None
    image_bias = _TensorMetadata((384,), torch.float32, (1,)) if with_bias else None
    mask = _TensorMetadata((7,), torch.bool, (1,)) if with_bias else None
    ep_rank = _TensorMetadata((1,), torch.int32, (1,))
    launcher = _CompiledLauncher()
    routing.route_topk(
        logits,
        selected,
        ids,
        weights,
        renormalize=True,
        score_func=score_func,
        correction_bias=bias,
        image_correction_bias=image_bias,
        image_mask=mask,
        routed_scaling_factor=1.5,
        ep_world_size=4,
        ep_layout=ep_layout,
        ep_rank=ep_rank,
        _launcher=launcher,
    )
    expected_args = (
        logits,
        selected,
        ids,
        weights,
        bias,
        image_bias,
        mask,
        400,
        9,
        8,
        10,
        int(with_bias),
        int(with_bias),
        int(with_bias),
        1.5,
        384,
        None,
        ep_rank,
        512,
        6,
        8,
        True,
        score_func,
        with_bias,
        with_bias,
        False,
        4,
        ep_layout == "contiguous",
        sm_version >= 120,
    )
    assert len(expected_args) == len(routing._route_topk_ep_local_kernel.arg_names)
    assert launcher.calls == [((7, 1, 1), expected_args, None)]


@pytest.mark.parametrize("ep_layout", ["interleaved", "contiguous"])
@pytest.mark.parametrize("sm_version", [90, 120])
def test_unprepared_route_ep_local_preserves_jit_arguments(
    monkeypatch, ep_layout, sm_version
):
    calls = []

    class JitLauncher:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((grid, args, kwargs))

    monkeypatch.setattr(routing, "_route_topk_ep_local_kernel", JitLauncher())
    monkeypatch.setattr(routing, "get_sm_version", lambda _dev: sm_version)
    logits = _TensorMetadata((4, 128), torch.float32, (128, 1))
    selected = _TensorMetadata((4, 2), torch.float32, (2, 1))
    ids = _TensorMetadata((4, 2), torch.int32, (2, 1))
    weights = _TensorMetadata((4, 2), torch.float32, (2, 1))
    ep_rank = _TensorMetadata((1,), torch.int32, (1,))
    routing.route_topk(
        logits,
        selected,
        ids,
        weights,
        renormalize=False,
        ep_world_size=4,
        ep_layout=ep_layout,
        ep_rank=ep_rank,
    )
    grid, args, options = calls[0]
    assert grid == (4,)
    assert len(args) == 18
    assert args[:4] == (logits, selected, ids, weights)
    assert args[17] is ep_rank
    assert options == {
        "BLOCK_E": 128,
        "TOP_K": 2,
        "TOPK_BLOCK": 2,
        "RENORMALIZE": False,
        "SCORE_FUNC": "softmax",
        "HAS_CORRECTION_BIAS": False,
        "HAS_IMAGE_BIAS": False,
        "HAS_VALID_TOKENS": False,
        "EP_WORLD_SIZE": 4,
        "EP_CONTIGUOUS": ep_layout == "contiguous",
        "USE_PDL": sm_version >= 120,
        "num_warps": 4,
    }


def test_compile_route_topk_ep_local_warmup_abi(monkeypatch):
    warmup_calls = []
    arg_names = list(routing._route_topk_ep_local_kernel.arg_names)
    stub_kernel = SimpleNamespace(
        warmup=lambda *args, **kwargs: warmup_calls.append((args, kwargs)) or "compiled"
    )
    monkeypatch.setattr(routing, "_route_topk_ep_local_kernel", stub_kernel)
    monkeypatch.setattr(_preparation, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    query = _sample_query(num_tokens=17, ep_world_size=4, ep_layout="contiguous")
    payload = route_contract_for_query(query).encode_query(query)
    fn = getattr(compile_route_topk, "__wrapped__", compile_route_topk)
    assert fn(payload, 0) == "compiled"
    assert len(warmup_calls) == 1
    pos_args, kwargs = warmup_calls[0]
    assert len(pos_args) == 18
    assert pos_args[17] is torch.int32
    assert kwargs["grid"] == (17,)
    assert kwargs["num_warps"] == 4
    constexpr_keys = set(kwargs) - {"grid", "num_warps"}
    assert set(arg_names[18:]) == constexpr_keys
    assert kwargs["EP_WORLD_SIZE"] == 4
    assert kwargs["EP_CONTIGUOUS"] is True
    assert kwargs["USE_PDL"] is True


def test_compile_route_topk_default_warmup_abi(monkeypatch):
    warmup_calls = []
    arg_names = list(routing._route_topk_kernel.arg_names)
    stub_kernel = SimpleNamespace(
        warmup=lambda *args, **kwargs: warmup_calls.append((args, kwargs)) or "compiled"
    )
    monkeypatch.setattr(routing, "_route_topk_kernel", stub_kernel)
    monkeypatch.setattr(
        "b12x.moe._shared.routing_cute.supports_cute_route_topk",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(_preparation, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    query = _sample_query(num_tokens=17, ep_world_size=1, ep_layout="interleaved")
    payload = route_contract_for_query(query).encode_query(query)
    fn = getattr(compile_route_topk, "__wrapped__", compile_route_topk)
    assert fn(payload, 0) == "compiled"
    assert len(warmup_calls) == 1
    pos_args, kwargs = warmup_calls[0]
    assert len(pos_args) == 17
    assert kwargs["grid"] == (17,)
    assert kwargs["num_warps"] == 4
    constexpr_keys = set(kwargs) - {"grid", "num_warps"}
    assert set(arg_names[17:]) == constexpr_keys
    assert "EP_WORLD_SIZE" not in kwargs
    assert "EP_CONTIGUOUS" not in kwargs
    assert kwargs["USE_PDL"] is True


def test_token_outer_compile_programs_uses_v23_encoded_route_query(monkeypatch):
    route_payloads = []
    stub_kernel = SimpleNamespace(warmup=lambda *args, **kwargs: "k")
    for attr in ("_quantize", "_clear", "_pack", "_tasks", "_gemm", "_sum"):
        monkeypatch.setattr(_token_outer, attr, stub_kernel)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _ordinal: (12, 0))
    monkeypatch.setattr(
        _token_outer,
        "compile_route_topk",
        lambda payload, ordinal: route_payloads.append((dict(payload), ordinal)) or "r",
    )
    query = _token_outer.Query(
        tokens=8,
        top_k=6,
        experts=64,
        hidden=256,
        intermediate=128,
        dtype="bfloat16",
        activation="silu",
        gate_first=True,
        limit=None,
        alpha=1.0,
        beta=0.0,
        clamp_after=False,
        route_experts=64,
        route_dtype="bfloat16",
        route_score="softmax",
    )
    config = _token_outer.Config(fuse_routing=False)
    fn = getattr(
        _token_outer.compile_programs, "__wrapped__", _token_outer.compile_programs
    )
    result = fn(asdict(query), asdict(config), 0)
    assert result[-1] == "r"
    assert len(route_payloads) == 1
    payload, ordinal = route_payloads[0]
    assert ordinal == 0
    assert set(payload.keys()) == ROUTE_TUNING.query_fields
    assert "ep_world_size" not in payload
    assert "ep_layout" not in payload


def test_route_topk_state_rejects_mismatched_ep_rank_presence():
    logits = torch.zeros((4, 32), dtype=torch.bfloat16)
    topk_logits = torch.zeros((4, 4), dtype=torch.float32)
    topk_ids = torch.zeros((4, 4), dtype=torch.int32)
    topk_weights = torch.zeros((4, 4), dtype=torch.float32)
    ep_rank = torch.tensor([0], dtype=torch.int32)

    state_ep = _RouteTopKState(
        _sample_query(
            num_tokens=4,
            num_experts=32,
            top_k=4,
            has_correction_bias=False,
            logits_row_stride=32,
            topk_row_stride=4,
            ids_row_stride=4,
            weights_row_stride=4,
            ep_world_size=4,
        ),
        launcher=None,
    )
    with pytest.raises(ValueError, match="EP rank tensor presence"):
        state_ep.run(logits, topk_logits, topk_ids, topk_weights)

    state_plain = _RouteTopKState(
        _sample_query(
            num_tokens=4,
            num_experts=32,
            top_k=4,
            has_correction_bias=False,
            logits_row_stride=32,
            topk_row_stride=4,
            ids_row_stride=4,
            weights_row_stride=4,
            ep_world_size=1,
        ),
        launcher=None,
    )
    with pytest.raises(ValueError, match="EP rank tensor presence"):
        state_plain.run(logits, topk_logits, topk_ids, topk_weights, ep_rank=ep_rank)


@pytest.mark.parametrize("bad_world_size", [0, -2, True, False, None, "4", 1.0, 1.5])
@pytest.mark.parametrize("provide_rank", [False, True])
def test_route_topk_state_rejects_invalid_ep_world_size_with_value_error(
    bad_world_size, provide_rank
):
    logits = torch.zeros((4, 32), dtype=torch.bfloat16)
    topk_logits = torch.zeros((4, 4), dtype=torch.float32)
    topk_ids = torch.zeros((4, 4), dtype=torch.int32)
    topk_weights = torch.zeros((4, 4), dtype=torch.float32)
    ep_rank = torch.tensor([0], dtype=torch.int32) if provide_rank else None
    state_bad = _RouteTopKState(
        _sample_query(
            num_tokens=4,
            num_experts=32,
            top_k=4,
            has_correction_bias=False,
            logits_row_stride=32,
            topk_row_stride=4,
            ids_row_stride=4,
            weights_row_stride=4,
            ep_world_size=bad_world_size,
        ),
        launcher=None,
    )
    with pytest.raises(ValueError):
        state_bad.run(logits, topk_logits, topk_ids, topk_weights, ep_rank=ep_rank)


def test_route_topk_custom_op_fake_tracing_accepts_optional_ep_rank():
    # Ensure custom op registration module is imported.
    import b12x.moe.fused_moe._routing_ops  # noqa: F401

    with FakeTensorMode():
        logits = torch.empty((8, 64), dtype=torch.bfloat16)
        topk_logits = torch.empty((8, 6), dtype=torch.float32)
        topk_ids = torch.empty((8, 6), dtype=torch.int32)
        topk_weights = torch.empty((8, 6), dtype=torch.float32)
        ep_rank = torch.empty((1,), dtype=torch.int32)
        torch.ops.b12x.route_topk(
            logits, topk_logits, topk_ids, topk_weights, 0, None, None, None, None
        )
        torch.ops.b12x.route_topk(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            0,
            None,
            None,
            None,
            None,
            ep_rank,
        )


def test_ref_filter_local_ep_routes_edge_cases():
    ids = torch.tensor([[0, 1, 2, 3, -1, 7]], dtype=torch.int32)
    weights = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.0, 0.5]], dtype=torch.float32)

    out_ids, out_w = _ref_filter_local_ep_routes(
        ids, weights, rank=3, world_size=4, total_experts=8, layout="interleaved"
    )
    assert out_ids.tolist() == [[-1, -1, -1, 0, -1, 1]]
    assert torch.allclose(out_w, torch.tensor([[0.0, 0.0, 0.0, 0.4, 0.0, 0.5]]))

    out_ids_c, out_w_c = _ref_filter_local_ep_routes(
        ids, weights, rank=1, world_size=4, total_experts=8, layout="contiguous"
    )
    assert out_ids_c.tolist() == [[-1, -1, 0, 1, -1, -1]]
    assert torch.allclose(out_w_c, torch.tensor([[0.0, 0.0, 0.3, 0.4, 0.0, 0.0]]))

    for bad_rank in (-1, 4):
        for layout in ("interleaved", "contiguous"):
            oob_ids, oob_w = _ref_filter_local_ep_routes(
                ids,
                weights,
                rank=bad_rank,
                world_size=4,
                total_experts=8,
                layout=layout,
            )
            assert oob_ids.tolist() == [[-1, -1, -1, -1, -1, -1]]
            assert torch.all(oob_w == 0.0)


def _run_ep_local_graph_parity(
    *,
    num_experts: int,
    top_k: int,
    num_tokens: int,
    ep_layout: str,
    score_func: str,
    with_valid_tokens: bool,
    compile_forward: bool,
) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(17 + num_experts + num_tokens)
    logits = (
        torch.randn((num_tokens, num_experts), dtype=torch.bfloat16, device=device)
        * 2.0
    )
    bias = (
        torch.linspace(-0.25, 0.25, num_experts, dtype=torch.float32, device=device)
        if score_func != "softmax"
        else None
    )
    img_bias = bias.flip(0) if bias is not None else None
    img_mask = (
        ((torch.arange(num_tokens, device=device) % 3) == 0)
        if img_bias is not None
        else None
    )
    valid_count = max(1, num_tokens // 2) if with_valid_tokens else num_tokens
    valid = (
        torch.tensor([valid_count], dtype=torch.int32, device=device)
        if with_valid_tokens
        else None
    )
    ep_world_size = 4

    ref_logits = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    ref_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    ref_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    routing.route_topk(
        logits,
        ref_logits,
        ref_ids,
        ref_weights,
        renormalize=True,
        score_func=score_func,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
        num_valid_tokens=valid,
        routed_scaling_factor=1.5,
    )

    out_logits = torch.empty_like(ref_logits)
    out_ids = torch.empty_like(ref_ids)
    out_weights = torch.empty_like(ref_weights)
    ep_rank = torch.zeros((1,), dtype=torch.int32, device=device)
    options = dict(
        renormalize=True,
        score_func=score_func,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
        num_valid_tokens=valid,
        routed_scaling_factor=1.5,
        ep_rank=ep_rank,
    )
    owners = tuple(
        t
        for t in (
            logits,
            out_logits,
            out_ids,
            out_weights,
            bias,
            img_bias,
            img_mask,
            valid,
            ep_rank,
        )
        if t is not None
    )
    plan = fused_moe.plan_route_topk(
        fused_moe.RouteTopKInvocation(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            logits_dtype="bfloat16",
            score_func=score_func,
            renormalize=True,
            has_correction_bias=bias is not None,
            has_image_correction_bias=img_bias is not None,
            has_image_mask=img_mask is not None,
            has_valid_tokens=valid is not None,
            routed_scaling_factor=1.5,
            ep_world_size=ep_world_size,
            ep_layout=ep_layout,
        )
    )
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="route",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            logits, out_logits, out_ids, out_weights, **options
                        ),
                        owners=owners,
                    ),
                ),
            )
        )
        stream.wait_stream(torch.cuda.current_stream(device))

        def _forward():
            fused_moe.route_topk(
                plan, logits, out_logits, out_ids, out_weights, **options
            )

        run = (
            torch.compile(_forward, fullgraph=True, dynamic=False)
            if compile_forward
            else _forward
        )
        try:
            with torch.cuda.stream(stream):
                run()
            stream.synchronize()
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                run()
            session.freeze()

            for rank in range(ep_world_size):
                ep_rank.fill_(rank)
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                after = torch.cuda.memory_stats(device)
                assert (
                    before["allocation.all.allocated"]
                    == after["allocation.all.allocated"]
                )
                expected_ids, expected_weights = _ref_filter_local_ep_routes(
                    ref_ids,
                    ref_weights,
                    rank=rank,
                    world_size=ep_world_size,
                    total_experts=num_experts,
                    layout=ep_layout,
                )
                assert torch.equal(out_logits, ref_logits)
                assert torch.equal(out_ids, expected_ids)
                assert torch.equal(out_weights, expected_weights)
        finally:
            stream.synchronize()
            graph.reset()


@_CUDA_REQUIRED
@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("num_tokens", [1, 16, 64, 128])
@pytest.mark.parametrize("ep_layout", ["interleaved", "contiguous"])
@pytest.mark.parametrize("score_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("with_valid_tokens", [False, True])
def test_fused_ep_local_zero_ulp_parity_and_rank_invariant_graph(
    num_experts: int,
    top_k: int,
    num_tokens: int,
    ep_layout: str,
    score_func: str,
    with_valid_tokens: bool,
):
    _run_ep_local_graph_parity(
        num_experts=num_experts,
        top_k=top_k,
        num_tokens=num_tokens,
        ep_layout=ep_layout,
        score_func=score_func,
        with_valid_tokens=with_valid_tokens,
        compile_forward=False,
    )


@_CUDA_REQUIRED
@pytest.mark.parametrize("ep_layout", ["interleaved", "contiguous"])
def test_fused_ep_local_torch_compile_fullgraph_cuda_graph(ep_layout: str):
    _run_ep_local_graph_parity(
        num_experts=384,
        top_k=6,
        num_tokens=16,
        ep_layout=ep_layout,
        score_func="sqrtsoftplus",
        with_valid_tokens=True,
        compile_forward=True,
    )


@_CUDA_REQUIRED
def test_fused_ep_local_nan_rows_and_oob_rank_safety():
    device = torch.device("cuda:0")
    logits = torch.full((4, 32), float("nan"), dtype=torch.bfloat16, device=device)
    out_logits = torch.empty((4, 4), dtype=torch.float32, device=device)
    out_ids = torch.empty((4, 4), dtype=torch.int32, device=device)
    out_weights = torch.empty((4, 4), dtype=torch.float32, device=device)
    ep_rank = torch.tensor([0], dtype=torch.int32, device=device)

    routing.route_topk(
        logits,
        out_logits,
        out_ids,
        out_weights,
        renormalize=True,
        score_func="softmax",
        ep_world_size=4,
        ep_layout="interleaved",
        ep_rank=ep_rank,
    )
    torch.cuda.synchronize()
    assert torch.all(out_ids == -1)
    assert torch.all(out_weights == 0.0)

    finite = torch.randn((4, 32), dtype=torch.bfloat16, device=device)
    for bad_rank in (-1, 4, 99):
        for layout in ("interleaved", "contiguous"):
            ep_rank.fill_(bad_rank)
            routing.route_topk(
                finite,
                out_logits,
                out_ids,
                out_weights,
                renormalize=True,
                score_func="softmax",
                ep_world_size=4,
                ep_layout=layout,
                ep_rank=ep_rank,
            )
            torch.cuda.synchronize()
            assert torch.all(out_ids == -1)
            assert torch.all(out_weights == 0.0)
