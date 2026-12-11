"""Preparation admits configurations by their declared scratch requirements."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import (
    CandidateResourceIneligibleError,
    CollectiveRequirement,
    FixedMemoryRequirements,
    MemoryRequirements,
    PersistentMemory,
    PreparedCall,
    current_plan,
)
from .test_defaults import Config, Query, contract
from .test_session import _deterministic_timer, declaration, session


def _request(name="scratch", *, scale=256, materialized=None, **kwargs):
    def memory(config, device):
        return MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="workspace",
                    shape=(config.width * scale,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            ),
            persistent=(PersistentMemory(current_plan(), 16),),
        )

    def materialize(selection, device):
        if materialized is not None:
            materialized.append(selection.config.width)
        return SimpleNamespace(value=selection.config.width * 3)

    plan = replace(
        declaration(**kwargs), _memory_requirements=memory, _materialize=materialize
    )
    return plan.request(
        name=name,
        prepare_call=lambda state: PreparedCall(run=lambda: state.value),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )


@pytest.mark.parametrize("invalid", [-1, True, 1.5, "256"])
def test_scratch_limit_requires_a_nonnegative_byte_count(tmp_path, invalid):
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match="nonnegative byte count"):
            engine.configure_scratch_limit(invalid)


def test_scratch_limit_is_fixed_before_preparation_begins(tmp_path):
    with session(tmp_path) as engine:
        item = _request(tuning=contract(default=1, values=(1,)))
        assert engine.candidate_memory_envelope((item,)).scratch_nbytes == 256
        engine.configure_scratch_limit(256)
        job = engine.begin((item,))
        engine.configure_scratch_limit(256)
        with pytest.raises(RuntimeError, match="before preparation begins"):
            engine.configure_scratch_limit(512)
        job.close()
        with pytest.raises(RuntimeError, match="before preparation begins"):
            engine.configure_scratch_limit(None)


def test_scratch_envelope_and_race_admit_the_same_configurations(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    materialized = []
    item = _request(tuning=contract(), materialized=materialized)
    with session(tmp_path) as engine:
        assert engine.candidate_memory_envelope((item,)).scratch_nbytes == 1792
        engine.configure_scratch_limit(512)
        envelope = engine.candidate_memory_envelope((item,))
        assert envelope.scratch_nbytes == 512
        assert envelope.pending_persistent_nbytes == 16
        result = engine.prepare((item,))
        assert result.selections["scratch"].config == Config(2)
        assert result.benchmarked_candidates == 2
        assert result.coverage["scratch"] == {
            "cartesian_count": 3,
            "legal_count": 3,
            "effective_count": 3,
            "measured_count": 2,
            "scratch_ineligible_count": 1,
        }
    assert set(materialized) == {1, 2}


@pytest.mark.parametrize("mode", ["override", "default", "effort_off"])
def test_required_selections_fail_before_materializing(tmp_path, monkeypatch, mode):
    if mode == "effort_off":
        monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    materialized = []
    item = _request(
        tuning=contract(),
        pin=Config(4) if mode == "override" else None,
        materialized=materialized,
    )
    with session(tmp_path, autotune=mode != "default") as engine:
        engine.configure_scratch_limit(512)
        with pytest.raises(CandidateResourceIneligibleError, match="scratch limit"):
            engine.prepare((item,))
    assert materialized == []


def test_scratch_limit_reports_an_empty_eligible_catalog(tmp_path):
    item = _request(tuning=contract())
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(0)
        with pytest.raises(CandidateResourceIneligibleError, match="no eligible"):
            engine.candidate_memory_envelope((item,))
        with pytest.raises(CandidateResourceIneligibleError, match="no eligible"):
            engine.prepare((item,))


def test_cached_winner_that_fits_survives_scratch_limit_changes(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    for limit, source, measured in (
        (512, "tuned", 2),
        (768, "cached", 0),
        (1024, "cached", 0),
        (None, "cached", 0),
    ):
        with session(tmp_path) as engine:
            engine.configure_scratch_limit(limit)
            result = engine.prepare((_request(tuning=contract()),))
            assert result.selections["scratch"].source == source
            assert result.selections["scratch"].config == Config(2)
            assert result.benchmarked_candidates == measured


def test_winner_above_a_lower_limit_races_admitted_candidates_only(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    sizes = {1: 256, 2: 1024, 4: 512}
    item = _request(tuning=contract())
    original = item.plan._memory_requirements
    item = replace(
        item,
        plan=replace(
            item.plan,
            _memory_requirements=lambda config, device: original(
                Config(sizes.get(config.width, 256) // 256), device
            ),
        ),
    )
    for limit, source, width, measured in (
        (None, "tuned", 2, 3),
        (768, "tuned", 1, 2),
        (768, "cached", 1, 0),
        (None, "cached", 2, 0),
        (2048, "cached", 2, 0),
    ):
        with session(tmp_path) as engine:
            engine.configure_scratch_limit(limit)
            result = engine.prepare((item,))
            assert result.selections["scratch"].source == source
            assert result.selections["scratch"].config == Config(width)
            assert result.benchmarked_candidates == measured


MiB = 1 << 20

# export7t tuned under a 2,000 MiB candidate scratch limit; c128b replayed its
# cache under about 1,425 MiB. Every export-7 winner needs at most 572.4 MiB,
# but catalogs hold losers between the two limits, and some hold candidates
# above both. Values are scratch MiB by width; each op's winner is the width
# whose output, width times rows, is closest to 6. Dependencies chain the keys.
_EXPORT7T_OPS = {
    "moe.decode": (3, {1: 64, 2: 572.4, 4: 1600, 8: 2400}, ()),
    "norm.mhc": (6, {1: 16, 2: 1800, 3: 1500, 4: 3000, 5: 100}, ()),
    "gemm.mm": (2, {1: 8, 3: 400, 6: 1500}, ("moe.decode",)),
    "attention.decode": (3, {1: 32, 2: 96}, ("gemm.mm",)),
}


def _export7t_requests():
    requests = []
    for name, (rows, scratch, dependencies) in _EXPORT7T_OPS.items():
        widths = tuple(sorted(scratch))

        def memory(config, device, scratch=scratch):
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="workspace",
                        shape=(int(scratch[config.width] * MiB),),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                ),
            )

        plan = replace(
            declaration(tuning=contract(default=widths[0], values=widths)),
            query=Query(rows),
            _memory_requirements=memory,
            _materialize=lambda selection, device, rows=rows: SimpleNamespace(
                value=selection.config.width * rows
            ),
        )
        requests.append(
            plan.request(
                name=name,
                prepare_call=lambda state: PreparedCall(run=lambda: state.value),
                benchmark_call=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
                dependencies=dependencies,
            )
        )
    return tuple(requests)


def test_export7t_selections_replay_cached_under_the_c128b_scratch_limit(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    results = []
    for limit in (2000 * MiB, 1425 * MiB):
        with session(tmp_path) as engine:
            engine.configure_scratch_limit(limit)
            results.append(engine.prepare(_export7t_requests()))
    export, replay = results
    assert export.benchmarked_candidates == 3 + 4 + 3 + 2
    assert {name: selected.config for name, selected in export.selections.items()} == {
        "moe.decode": Config(2),
        "norm.mhc": Config(1),
        "gemm.mm": Config(3),
        "attention.decode": Config(2),
    }
    assert replay.benchmarked_candidates == 0
    assert replay.cache_hits == len(_EXPORT7T_OPS)
    assert {name: selected.source for name, selected in replay.selections.items()} == {
        name: "cached" for name in _EXPORT7T_OPS
    }
    assert {name: selected.config for name, selected in replay.selections.items()} == {
        name: selected.config for name, selected in export.selections.items()
    }


def test_coalesced_bindings_all_constrain_the_catalog(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    first = _request("first", tuning=contract(), scale=128)
    materialized = []
    second = _request("second", tuning=contract(), scale=256, materialized=materialized)
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        assert engine.candidate_memory_envelope((first, second)).scratch_nbytes == 512
        result = engine.prepare((first, second))
        assert result.benchmarked_candidates == 2
        assert result.selections["first"].config == Config(2)
        assert result.selections["second"].config == Config(2)
    assert materialized == [2]


def _fixed_request(name, *, owner, scratch_bytes=256, persistent_bytes=16):
    item = _request(name, tuning=contract())
    return replace(
        item,
        plan=replace(
            item.plan,
            _memory_requirements=FixedMemoryRequirements(
                MemoryRequirements(
                    scratch=(
                        ScratchBufferSpec(
                            name="workspace",
                            shape=(scratch_bytes,),
                            dtype=torch.uint8,
                            device=torch.device("cpu"),
                        ),
                    ),
                    persistent=(PersistentMemory(owner, persistent_bytes),),
                )
            ),
        ),
    )


@pytest.mark.parametrize("count", (1, 64))
def test_fixed_binding_is_sized_once_per_candidate_across_layers(
    tmp_path, monkeypatch, count
):
    _deterministic_timer(monkeypatch)
    requests = tuple(_fixed_request(f"layer{i}", owner="slab") for i in range(count))
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(256)
        measured_bindings = []
        candidate_memory = engine._candidate_memory

        def observe(bindings, config):
            measured_bindings.append(len(bindings))
            return candidate_memory(bindings, config)

        monkeypatch.setattr(engine, "_candidate_memory", observe)
        envelope = engine.candidate_memory_envelope(requests)
        assert envelope.scratch_nbytes == 256
        assert envelope.pending_persistent_nbytes == 16
        result = engine.prepare(requests)
        assert result.benchmarked_candidates == 3
        assert len(result.selections) == count
        assert all(
            selected.config == Config(2) for selected in result.selections.values()
        )
        assert set(measured_bindings) == {1}
        assert all(item.plan.prepared is not None for item in requests)


def test_fixed_bindings_preserve_distinct_storage_owners(tmp_path):
    first = _fixed_request("first", owner="first-slab")
    repeated = _fixed_request("repeated", owner="first-slab")
    second = _fixed_request("second", owner="second-slab", persistent_bytes=32)
    with session(tmp_path) as engine:
        envelope = engine.candidate_memory_envelope((first, repeated, second))
        assert envelope.pending_persistent_nbytes == 48
        assert {entry.key for entry in envelope.persistent} == {
            "first-slab",
            "second-slab",
        }


def test_different_fixed_workspace_binding_constrains_admission(tmp_path):
    first = _fixed_request("first", owner="slab", scratch_bytes=256)
    second = _fixed_request("second", owner="slab", scratch_bytes=768)
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        with pytest.raises(CandidateResourceIneligibleError, match="no eligible"):
            engine.candidate_memory_envelope((first, second))
        with pytest.raises(CandidateResourceIneligibleError, match="no eligible"):
            engine.prepare((first, second))


def test_replacing_fixed_memory_callback_restores_dynamic_binding_checks(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    first = _fixed_request("first", owner="slab")
    second = _fixed_request("second", owner="slab")
    memory = _request().plan._memory_requirements
    second = replace(second, plan=replace(second.plan, _memory_requirements=memory))
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        envelope = engine.candidate_memory_envelope((first, second))
        assert envelope.scratch_nbytes == 512
        assert envelope.pending_persistent_nbytes == 32
        result = engine.prepare((first, second))
        assert result.benchmarked_candidates == 2
        assert result.selections["first"].config == Config(2)
        assert result.selections["second"].config == Config(2)


def test_fixed_memory_rejects_conflicting_residency():
    with pytest.raises(ValueError, match="conflicting residency"):
        FixedMemoryRequirements(
            MemoryRequirements(
                persistent=(
                    PersistentMemory("slab", 16, 4),
                    PersistentMemory("slab", 32, 8),
                )
            )
        )


def test_shared_bindings_count_persistent_storage_once(tmp_path):
    first = _request("first", tuning=contract(), shared=True)
    second = _request("second", tuning=contract(), shared=True)
    with session(tmp_path) as engine:
        assert (
            engine.candidate_memory_envelope((first, second)).pending_persistent_nbytes
            == 16
        )
        engine.configure_scratch_limit(512)
        envelope = engine.candidate_memory_envelope((first, second))
        assert envelope.scratch_nbytes == 512
        assert envelope.pending_persistent_nbytes == 16


def test_shared_alias_checks_scratch_before_installing(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    first = _request("first", tuning=contract(), shared=True)
    second = _request("second", tuning=contract(), scale=1024, shared=True)
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        engine.prepare((first,))
        prepared = first.plan.prepared
        with pytest.raises(CandidateResourceIneligibleError, match="scratch limit"):
            engine.prepare((second,))
        assert second.plan.prepared is None
        assert prepared.users == [first.plan]


@pytest.mark.parametrize("frozen", [False, True])
def test_prepared_selections_still_require_admissible_scratch(
    tmp_path, monkeypatch, frozen
):
    _deterministic_timer(monkeypatch)
    sizes = {1: 256, 2: 512, 4: 1024, 7: 1792}
    item = _request(tuning=contract())
    original = item.plan._memory_requirements
    item = replace(
        item,
        plan=replace(
            item.plan,
            _memory_requirements=lambda config, device: original(
                Config(sizes[config.width] // 256), device
            ),
        ),
    )
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        engine.prepare((item,))
        prepared = item.plan.prepared
        if frozen:
            engine.freeze()
        sizes[2] = 1024
        with pytest.raises(CandidateResourceIneligibleError, match="scratch limit"):
            engine.prepare((item,))
        assert item.plan.prepared is prepared


def test_collective_catalog_advertises_its_local_admission(tmp_path):
    item = _request(tuning=replace(contract(), collective_signature=lambda query: ()))
    item = replace(item, collective=CollectiveRequirement("scratch:0", (0, 1)))
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        job = engine.begin((item,))
        state = job.advance()
        while state.ready_collective_tuning is None:
            state = job.advance()
        requirement = state.ready_collective_tuning
        assert requirement.step == "catalog"
        catalog = requirement.payload["candidates"]
        assert [entry[0]["width"] for entry in catalog] == [1, 2, 4]
        assert [catalog[i][0]["width"] for i in requirement.payload["admitted"]] == [
            1,
            2,
        ]
        job.close()


def _install_payload(item, configuration, config, device):
    from b12x.preparation.types import Selection, _Prepared

    selection = Selection(
        item.plan.component_id, configuration.encoded_query, config, "tuned"
    )
    item.plan._install(
        _Prepared(
            SimpleNamespace(value=getattr(config, "width", 1) * 3),
            selection,
            frozenset(),
            None,
            (),
            (),
            device,
            users=[item.plan],
        )
    )
    return selection


def test_installation_checks_real_glm_bindings_once(tmp_path):
    from b12x.attention.dsa_indexer import glm_pool
    from b12x.preparation.session import PreparationJob, _Obligation

    calls, requests = [], []
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(0)
        for index in range(64):
            plan = glm_pool._plan(
                glm_pool.PoolQuery(mode="quantize", rows=64), torch.device("cpu")
            )
            original = plan._memory_requirements

            def memory(config, device, original=original):
                calls.append(config)
                return original(config, device)

            plan = replace(plan, _memory_requirements=memory)
            item = plan.request(
                name=f"quantize{index}", prepare_call=lambda state: None
            )
            configuration = plan.contract.configure(plan.query, device=None)
            _install_payload(item, configuration, configuration.default, engine.device)
            requests.append(item)
        obligation = _Obligation(
            requests[0],
            configuration,
            requests=tuple(requests),
            selection=requests[0].plan.selection,
            ready=True,
        )
        job = PreparationJob(engine, tuple(requests), autotune=True)
        calls.clear()
        selections = {}
        assert list(job._install_obligation(obligation, selections)) == []
        assert len(selections) == len(requests)
        assert len(calls) == len(requests)


def test_warmup_checks_each_retained_configuration_across_all_bindings(tmp_path):
    from b12x.preparation.session import PreparationJob, _Obligation

    tuning = contract(default=1)
    first = _request("first", tuning=tuning, scale=256)
    second = _request("second", tuning=tuning, scale=128)
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(256)
        configuration = tuning.configure(first.plan.query, device=None)
        selected = _install_payload(first, configuration, Config(1), engine.device)
        _install_payload(second, configuration, Config(2), engine.device)
        obligation = _Obligation(
            first,
            configuration,
            requests=(first, second),
            selection=selected,
            ready=True,
        )
        job = PreparationJob(engine, (first, second), autotune=False)
        with pytest.raises(CandidateResourceIneligibleError, match="scratch limit"):
            list(job._install_obligation(obligation, {}))
        assert first.plan.selection.config == Config(1)
        assert second.plan.selection.config == Config(2)


def test_shared_alias_preserves_the_eligible_installation_group_configuration(tmp_path):
    tuning = contract(default=1)
    first = _request("first", tuning=tuning, scale=256)
    alias = _request("alias", tuning=tuning, scale=128, shared=True)
    last = _request("last", tuning=tuning, scale=128)
    owner = _request("owner", tuning=tuning, scale=128, shared=True)
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(256)
        engine.prepare((owner,), selected_configs={owner.plan: Config(2)})
        owner_payload = owner.plan.prepared
        engine.prepare((first, last), selected_configs={first.plan: Config(1)})
        result = engine.prepare((first, alias, last))
        assert all(
            result.selections[name].config == Config(1)
            for name in ("first", "alias", "last")
        )
        assert alias.plan.prepared is not owner_payload
        assert owner.plan.prepared is owner_payload
        assert owner.plan.selection.config == Config(2)


def test_shared_alias_configuration_rechecks_the_entire_preparation_group(tmp_path):
    tuning = contract(default=1)
    owner = _request("owner", tuning=tuning, scale=128, shared=True)
    alias = _request("alias", tuning=tuning, scale=128, shared=True)
    larger = _request("larger", tuning=tuning, scale=256)
    with session(tmp_path) as engine:
        engine.configure_scratch_limit(256)
        engine.prepare((owner,), selected_configs={owner.plan: Config(2)})
        owner_payload = owner.plan.prepared
        with pytest.raises(CandidateResourceIneligibleError, match="scratch limit"):
            engine.prepare((alias, larger))
        assert alias.plan.prepared is None
        assert larger.plan.prepared is None
        assert owner.plan.prepared is owner_payload


def test_warmup_default_binding_checks_scale_linearly(tmp_path):
    from b12x.preparation.session import PreparationJob, _Obligation
    from b12x.preparation.types import Selection

    observed = []
    for count in (4, 16):
        calls, requests = [], []
        tuning = contract(default=1)
        for index in range(count):
            item = _request(f"binding{index}", tuning=tuning)
            original = item.plan._memory_requirements

            def memory(config, device, original=original):
                calls.append(config)
                return original(config, device)

            requests.append(
                replace(item, plan=replace(item.plan, _memory_requirements=memory))
            )
        with session(tmp_path / str(count), prime=False) as engine:
            engine.configure_scratch_limit(256)
            configuration = tuning.configure(requests[0].plan.query, device=None)
            selected = Selection(
                requests[0].plan.component_id,
                configuration.encoded_query,
                configuration.default,
                "default",
            )
            obligation = _Obligation(
                requests[0],
                configuration,
                requests=tuple(requests),
                selection=selected,
            )
            job = PreparationJob(engine, tuple(requests), autotune=False)
            assert all(
                step == "gpu" for step in job._install_obligation(obligation, {})
            )
            assert all(item.plan.selection.config == Config(1) for item in requests)
            observed.append(len(calls))
    assert observed[1] <= 4 * observed[0]
