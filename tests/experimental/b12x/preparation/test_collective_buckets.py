"""Collective preparation calibrates payload intervals and validates their winners."""

from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import pytest

from b12x.preparation import (
    CollectiveBucket,
    CollectiveGrid,
    CollectiveRequirement,
    FrozenMapping,
    Knob,
    ParameterSpace,
    PreparedCall,
    autotune_effort,
)
from b12x.preparation import _collective
from .test_defaults import Query, contract
from .test_session import _deterministic_timer, request, session


def coordinate(progress):
    if progress.ready_collective_tuning is not None:
        value = progress.ready_collective_tuning
        return (value,) * len(value.ranks)
    if progress.ready_collectives:
        return progress.ready_collectives[0].key


@pytest.fixture
def host_races(monkeypatch):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)


@dataclass(frozen=True)
class LaunchConfig:
    width: int
    blocks: int


@pytest.mark.parametrize(
    "changes",
    [
        {"identity": {}},
        {"size_bytes": 0},
        {"size_bytes": True},
        {"size_bytes": 9},
        {"limit": 0},
        {"limit": 1.5},
    ],
)
def test_bucket_rejects_invalid_identity_size_and_limit(changes):
    payload = dict(
        identity={"operation": "arithmetic"},
        size_bytes=5,
        limit=2,
        grid=CollectiveGrid(upper_bytes=8, band=1),
    )
    with pytest.raises(ValueError):
        CollectiveBucket(**(payload | changes))


def test_invalid_bucket_callback_fails_before_racing(tmp_path, host_races):
    validated = []
    (item,) = grid_declarations((5,), validated)
    item = replace(
        item,
        plan=replace(
            item.plan,
            contract=replace(item.plan.contract, collective_bucket=lambda query: ()),
        ),
    )
    with session(tmp_path) as engine:
        with pytest.raises(TypeError, match="CollectiveBucket"):
            engine.prepare((item,), coordinator=coordinate)
    assert validated == []


@pytest.mark.parametrize("mode", ("custom_benchmark", "dependency", "pin"))
def test_custom_benchmark_dependencies_and_pins_bypass_calibration(
    tmp_path, host_races, mode
):
    items = []
    for item in grid_declarations((17, 19), []):
        if mode == "pin":
            item = replace(item, plan=replace(item.plan, override=LaunchConfig(4, 1)))
        elif mode == "dependency":
            item = replace(item, dependencies=("input",))
        else:
            item = replace(
                item, benchmark_call=lambda state, call=item.benchmark_call: call(state)
            )
        items.append(item)
    if mode == "dependency":
        items.insert(
            0,
            request(
                name="input",
                tuning=replace(contract(values=(2,)), component_id="test.input"),
            ),
        )
    with session(tmp_path) as engine:
        result = engine.prepare(items, coordinator=coordinate)
    if mode == "pin":
        assert result.benchmarked_candidates == 0
        assert all(
            choice.config == LaunchConfig(4, 1) for choice in result.selections.values()
        )
    else:
        assert result.benchmarked_candidates == 12


@pytest.mark.parametrize("limit", (6, 8))
def test_small_competing_catalog_reuses_complete_winner(tmp_path, host_races, limit):
    validated = []
    with session(tmp_path) as engine:
        result = engine.prepare(
            grid_declarations((17, 19), validated, limit=limit), coordinator=coordinate
        )
    assert result.benchmarked_candidates == 6
    assert result.coverage["rows-17"]["measured_count"] == 0
    assert (
        result.selections["rows-17"].config
        == result.selections["rows-19"].config
        == LaunchConfig(2, 2)
    )
    assert [(pair, producer) for row, pair, producer in validated if row == 17] == [
        ((2, 2), 1),
        ((2, 2), 2),
    ]


def test_grid_separates_shapes_with_different_eligible_assignments(
    tmp_path, host_races
):
    first, second = grid_declarations((17, 19), [])
    tuning = first.plan.contract
    original_parameters = tuning.parameters

    def parameters(query, device):
        space = original_parameters(query, device)
        return replace(
            space, predicates=(lambda assignment: assignment["blocks"] == 1,)
        )

    first = replace(
        first, plan=replace(first.plan, contract=replace(tuning, parameters=parameters))
    )
    with session(tmp_path) as engine:
        result = engine.prepare((first, second), coordinator=coordinate)
    assert result.coverage["rows-17"]["measured_count"] == 3
    assert result.coverage["rows-19"]["measured_count"] == 6
    assert result.selections["rows-17"].config == LaunchConfig(1, 1)
    assert result.selections["rows-19"].config == LaunchConfig(2, 2)


@pytest.mark.parametrize(
    "choices,match",
    [
        (None, "nonempty"),
        ([], "nonempty"),
        ([{"width": width, "blocks": 1} for width in (1, 2, 4)], "within the limit"),
        ([{"width": 1, "blocks": 1}, {"width": 1, "blocks": 1}], "unique"),
        (
            [{"width": 1, "blocks": 1}, {"width": 1, "blocks": 4}],
            "eligible assignments",
        ),
        ([{"width": 1}], "eligible assignments"),
        ([{"width": 2, "blocks": 1}], "differs from its first choice"),
        (
            [{"width": 2, "blocks": 1}, {"width": 1, "blocks": 1}],
            "differs from its first choice",
        ),
    ],
)
def test_invalid_cached_grid_choices_fail_before_binding(
    tmp_path, host_races, choices, match
):
    import json

    with session(tmp_path) as engine:
        engine.prepare(grid_declarations((16,), []), coordinator=coordinate)
        path = engine._cache.path
    payload = json.loads(path.read_text())
    record = next(iter(payload["records"].values()))
    record["coverage"]["bucket_choices"] = choices
    path.write_text(json.dumps(payload))
    validated = []
    (item,) = grid_declarations((16,), validated)
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match=match):
            engine.prepare((item,), coordinator=coordinate)
        assert item.plan.prepared is None
    assert validated == []


@pytest.mark.parametrize("blocked", [(1, 1), (2, 1)], ids=["winner", "shortlist"])
def test_collective_selection_must_fit_both_ranks(tmp_path, host_races, blocked):
    import torch
    from contextlib import ExitStack
    from b12x._lib.scratch import ScratchBufferSpec
    from b12x.preparation import MemoryRequirements

    def memory(config, device):
        size = {blocked: 512, (4, 2): 768}.get((config.width, config.blocks), 256)
        return MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="ws",
                    shape=(size,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            )
        )

    def prepare(rank_one_limit, *, cache_only):
        validated = []
        with ExitStack() as stack:
            jobs = []
            for rank in range(2):
                engine = stack.enter_context(
                    session(tmp_path / str(rank), prime=False, cache_only=cache_only)
                )
                engine.configure_scratch_limit(rank_one_limit if rank else 1024)
                (item,) = grid_declarations((16,), validated)
                plan = replace(item.plan, _memory_requirements=memory)
                jobs.append(engine.begin((replace(item, plan=plan),)))
            states = [job.advance() for job in jobs]
            while not all(s.done for s in states):
                tuning = tuple(s.ready_collective_tuning for s in states)
                if all(tuning):
                    args = dict(collective_tuning=tuning)
                elif all(s.ready_collectives for s in states):
                    args = dict(collective_key=states[0].ready_collectives[0].key)
                else:
                    args = {}
                states = [
                    state if state.done else job.advance(**args)
                    for state, job in zip(states, jobs, strict=True)
                ]
            return (
                [job.result().selections["rows-16"].source for job in jobs],
                [job.result().selections["rows-16"].config for job in jobs],
                [
                    job.result().coverage["rows-16"].get("scratch_ineligible_count", 0)
                    for job in jobs
                ],
                validated,
            )

    sources, full_configs, full_ineligible, _ = prepare(1024, cache_only=False)
    assert sources == ["tuned"] * 2
    assert full_configs == [LaunchConfig(1, 1)] * 2
    assert full_ineligible == [0, 0]
    # A different execution catalog on just one rank, but the whole recorded
    # shortlist fits on both. Cache-only must succeed without a trial.
    sources, configs, _, validated = prepare(512, cache_only=True)
    assert (sources, configs, validated) == (
        ["cached"] * 2,
        [LaunchConfig(1, 1)] * 2,
        [],
    )
    with pytest.raises(LookupError, match="no completed collective selection"):
        prepare(256, cache_only=True)
    sources, restricted_configs, restricted_ineligible, validated = prepare(
        256, cache_only=False
    )
    assert sources == ["tuned"] * 2
    assert restricted_ineligible == [2, 2]
    assert {pair for _, pair, _ in validated} == (
        {(w, b) for w in (1, 2, 4) for b in (1, 2)} - {blocked, (4, 2)}
    )
    # Replaying the restricted limit hits its own restricted record.
    sources, configs, _, validated = prepare(256, cache_only=True)
    assert (sources, configs, validated) == (["cached"] * 2, restricted_configs, [])
    # Returning to the wider/unrestricted limit still retrieves Run 1's winner.
    for wider in (1024, None):
        sources, configs, ineligible, validated = prepare(wider, cache_only=True)
        assert (sources, configs, ineligible, validated) == (
            ["cached"] * 2,
            full_configs,
            [0, 0],
            [],
        )


def test_reused_parent_pruned_by_efficiency_still_needs_scratch(tmp_path, host_races):
    import torch
    from b12x._lib.scratch import ScratchBufferSpec
    from b12x.preparation import MemoryRequirements

    validated = []
    items = grid_declarations((17, 19), validated)
    tuning = items[0].plan.contract

    def parameters(query, device):
        space = tuning.parameters(query, device)
        if query.rows == 17:
            return replace(
                space,
                efficiency_predicates=(lambda a: (a["width"], a["blocks"]) != (2, 2),),
            )
        return space

    adjusted = replace(tuning, parameters=parameters)
    bound = []
    for item in items:

        def memory(config, device, row=item.plan.query.rows):
            size = 512 if row == 17 and config == LaunchConfig(2, 2) else 256
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="ws",
                        shape=(size,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            )

        bound.append(
            replace(
                item,
                plan=replace(item.plan, contract=adjusted, _memory_requirements=memory),
            )
        )
    with session(tmp_path, prime=False) as engine:
        engine.configure_scratch_limit(256)
        result = engine.prepare(bound, coordinator=coordinate)
    assert result.selections["rows-19"].config == LaunchConfig(2, 2)
    assert result.coverage["rows-17"]["measured_count"] == 5
    assert all((row, pair) != (17, (2, 2)) for row, pair, _ in validated)


def test_mixed_legacy_grid_records_promote_without_losing_parent_lineage(
    tmp_path, host_races
):
    import json
    from b12x.preparation._cache import digest

    rows = (16, 17, 19, 24)
    catalogs = {}

    def observe(progress):
        value = progress.ready_collective_tuning
        if value is not None and value.step == "catalog":
            catalogs[value.key] = value.payload
        return coordinate(progress)

    with session(tmp_path, prime=False) as engine:
        items = grid_declarations(rows, [])
        result = engine.prepare(items, coordinator=observe)
        path = engine._cache.path
        stored = json.loads(path.read_text())
        # Keep only the anchor's new record and rewrite every other record into
        # the legacy UUID-keyed format (dropping shape aliases so promotion is
        # exercised end to end).
        anchor_key = result.plans["rows-16"].prepared.collective_tuning.key
        legacy_store = {anchor_key: stored["records"][anchor_key]}
        legacy_keys = {}
        for group, payload in catalogs.items():  # Parents come first.
            row = int(group.split("/")[1])
            name = f"rows-{row}"
            grid = payload["grid"]
            legacy_keys[group] = digest(
                dict(
                    measurement=_collective.COLLECTIVE_MEASUREMENT,
                    repetitions={"reduction_token_target": 100, "default": 1},
                    rounds=engine.rounds,
                    samples=engine.samples,
                    members=[(payload["device"], payload["local_key"])] * 2,
                    collective_bucket=(2, payload["bucket"].to_dict()),
                    bucket_calibration=None,
                    collective_grid=(
                        1,
                        grid["role"],
                        [
                            (
                                legacy_keys[parent],
                                result.coverage[f"rows-{parent.split('/')[1]}"][
                                    "bucket_choices"
                                ],
                            )
                            for parent in grid["parents"]
                        ],
                    ),
                )
            )
            if row != 16:
                key = result.plans[name].prepared.collective_tuning.key
                legacy_store[legacy_keys[group]] = stored["records"][key]
        stored["records"] = legacy_store
    path.write_text(json.dumps(stored))
    for board in (None, "a-new-board"):
        with session(tmp_path, prime=False, cache_only=True) as engine:
            engine.device = replace(engine.device, uuid=board)
            replay = engine.prepare(grid_declarations(rows, []), coordinator=coordinate)
            assert replay.cache_hits == len(rows)


def test_plain_buckets_follow_bytes_and_preserve_collective_semantics():
    from b12x.comm.pcie._collective_tuning import _bucket

    def query(shape, **changes):
        payload = dict(
            surface="OneshotAllReduce.all_reduce",
            topology="pcie_ipc",
            call=dict(dtype="bfloat16", stage_input=True),
            setup=dict(shape=shape),
        )
        return SimpleNamespace(
            operation="all_reduce",
            world_size=changes.get("world_size", 4),
            inplace=changes.get("inplace", False),
            alternatives={"pull": payload},
        )

    first = _bucket(query((32, 5120)))
    assert first.identity == _bucket(query((36, 5120))).identity
    assert first.identity == _bucket(query((16, 10240))).identity
    assert first.identity == _bucket(query((40, 5120))).identity
    assert first.grid != _bucket(query((40, 5120))).grid
    assert first.grid == _bucket(query((16, 10240))).grid
    assert first.identity != _bucket(query((32, 5120), inplace=True)).identity
    assert first.identity != _bucket(query((32, 5120), world_size=2)).identity
    assert first.grid == CollectiveGrid(upper_bytes=320 * 1024, band=9)
    assert _bucket(query((160, 5120))).grid == CollectiveGrid(
        upper_bytes=1600 * 1024, band=10
    )

    def twoshot(transport):
        native = dict(
            surface="PCIeTwoShotBF16.all_reduce",
            topology="pcie_ipc",
            setup={},
            call=dict(
                dtype="bfloat16", shape=(4096,), row_elems=4096, transport=transport
            ),
        )
        return _bucket(
            SimpleNamespace(
                operation="all_reduce",
                world_size=4,
                inplace=False,
                alternatives={"twoshot": native},
            )
        )

    assert twoshot("push").grid == twoshot("pull").grid
    assert twoshot("push").identity != twoshot("pull").identity

    plain_addend = SimpleNamespace(
        operation="all_reduce",
        world_size=4,
        inplace=False,
        alternatives={
            "remote_push_rsag": dict(
                surface="OneshotAllReduce.all_reduce",
                topology="pcie_ipc",
                call=dict(dtype="bfloat16", stage_input=True, has_addend=True),
                setup=dict(shape=(32, 5120), payload_ready_max_blocks=64),
            )
        },
    )
    plain_no_addend = SimpleNamespace(
        operation="all_reduce",
        world_size=4,
        inplace=False,
        alternatives={
            "remote_push_rsag": dict(
                surface="OneshotAllReduce.all_reduce",
                topology="pcie_ipc",
                call=dict(dtype="bfloat16", stage_input=True),
                setup=dict(shape=(32, 5120), payload_ready_max_blocks=64),
            )
        },
    )
    assert _bucket(plain_addend).grid == _bucket(plain_no_addend).grid
    assert _bucket(plain_addend).identity != _bucket(plain_no_addend).identity


@pytest.mark.parametrize("pairwise", (False, True), ids=("oneshot", "twoshot_pairwise"))
def test_tp4_allreduce_reuses_complete_interval_winner(tmp_path, host_races, pairwise):
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        TUNING,
    )
    from b12x.preparation import (
        DetectedDevice,
        DeviceIdentity,
        MemoryRequirements,
        Plan,
    )

    validated = []
    items = []
    ranks = tuple(range(4))
    sizes = (4160, 4168) if pairwise else (264, 280, 288, 304)
    preferred = CollectiveConfig(
        implementation="twoshot_pairwise" if pairwise else "remote_push_full",
        threads=128 if pairwise else 64,
        blocks=8 if pairwise else 2,
    )
    for elements in sizes:
        native = dict(world_size=4, rank=0, topology="pcie_ipc")
        if pairwise:
            native.update(surface="PCIeTwoShotBF16.all_reduce", setup={})
            call = dict(
                dtype="bfloat16",
                shape=(elements,),
                threads=128,
                block_limit=8,
                row_elems=4096,
                transport="push",
            )
            alternatives = {
                "twoshot": dict(native, call=call),
                "twoshot_pairwise": dict(
                    native, call=dict(call, payload_schedule="pairwise")
                ),
            }
            default = "twoshot"
        else:
            native.update(
                surface="OneshotAllReduce.all_reduce", setup={"shape": (elements,)}
            )
            alternatives = {
                name: dict(
                    native,
                    call=dict(
                        transport=name,
                        dtype="bfloat16",
                        stage_input=True,
                        size_packs=elements // 8,
                        threads=128,
                        blocks=8,
                    ),
                )
                for name in ("pull", "remote_push_full")
            }
            default = "pull"
        query = CollectiveQuery(
            operation="all_reduce",
            world_size=4,
            rank=0,
            alternatives=FrozenMapping(alternatives),
            default=CollectiveConfig(implementation=default, threads=128, blocks=8),
        )

        def benchmark(state, elements=elements):
            return PreparedCall(
                run=lambda: None,
                output=6 if state == preferred else 7,
                produce=lambda: None,
                validate=lambda: validated.append((elements, state)),
            )

        plan = Plan(
            contract=TUNING,
            query=query,
            _compile_jobs=lambda config, device: (),
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: selection.config,
            _benchmark_call=benchmark,
        )
        name = str(elements)
        items.append(
            plan.request(
                name=name,
                collective=CollectiveRequirement(name, ranks),
                prepare_call=lambda state: PreparedCall(run=lambda: None),
            )
        )

    with session(tmp_path, prime=False) as engine:
        engine.device = DetectedDevice(
            None, DeviceIdentity("nvidia", (12, 0), 148, "test SM120")
        )
        result = engine.prepare(items, coordinator=coordinate)
        follower = 4160 if pairwise else 280
        representative = 4168 if pairwise else 288
        assert result.selections[str(representative)].config == preferred
        assert result.coverage[str(representative)]["measured_count"] > 0
        assert result.coverage[str(follower)]["measured_count"] == 0
        assert result.selections[str(follower)].config == preferred
        assert [config for size, config in validated if size == follower] == [preferred]
        if not pairwise:
            lower = result.coverage["264"]["measured_count"]
            upper = result.coverage["304"]["measured_count"]
            assert 0 < result.coverage["288"]["measured_count"] < lower == upper


def grid_declarations(rows, validated, *, failing=None, limit=2):
    from b12x.preparation._efficiency import capture_autotune_effort

    knobs = (Knob(name="width", values=(1, 2, 4)), Knob(name="blocks", values=(1, 2)))
    tuning = replace(
        contract(),
        config_fields=frozenset(("width", "blocks")),
        encode_config=asdict,
        decode_config=lambda payload: LaunchConfig(**payload),
        validate_config=lambda query, config, device: None,
        default_config=lambda query, device: LaunchConfig(2, 1),
        knobs=knobs,
        parameters=lambda query, device: ParameterSpace(
            knobs=knobs, autotune_effort=capture_autotune_effort()
        ),
        materialize=lambda query, device, assignment: LaunchConfig(**assignment),
        collective_signature=lambda query: query.rows,
        collective_bucket=lambda query: CollectiveBucket(
            identity={"operation": "arithmetic"},
            size_bytes=query.rows,
            limit=limit,
            grid=CollectiveGrid(
                upper_bytes=-(-query.rows // 4) * 4,
                band=(query.rows.bit_length() - 1) // 2,
            ),
        ),
    )

    def materialize(selection, device):
        row = selection.query["rows"]
        pair = (selection.config.width, selection.config.blocks)
        preferred = ((1, 1), (2, 1)) if row <= 16 else ((4, 2), (2, 2))
        if 16 < row <= 20:
            preferred = ((2, 2), (1, 1))
        value = 6 + (preferred.index(pair) if pair in preferred else 10)
        return SimpleNamespace(value=value, rows=row, pair=pair, produced=None)

    def benchmark(state):
        def produce(value):
            state.produced = value

        def validate():
            validated.append((state.rows, state.pair, state.produced))
            if state.rows == failing:
                raise ValueError("selected configuration failed exact-query validation")

        return PreparedCall(
            run=lambda: state.value,
            output=state.value,
            produce=lambda: produce(1),
            benchmark_producers=(lambda: produce(1), lambda: produce(2)),
            validate=validate,
        )

    items = []
    for row in rows:
        item = request(
            name=f"rows-{row}",
            tuning=tuning,
            benchmark=benchmark,
            collective=CollectiveRequirement(f"group/{row}", (0, 1)),
        )
        items.append(
            replace(
                item,
                plan=replace(
                    item.plan,
                    query=Query(row),
                    _materialize=materialize,
                    _benchmark_call=benchmark,
                ),
            )
        )
    return tuple(items)


@pytest.mark.parametrize("reverse", (False, True))
def test_grid_calibrates_anchors_and_reuses_validated_interval_winners(
    tmp_path, host_races, reverse
):
    rows = (16, 17, 19, 21, 22, 24)
    if reverse:
        rows = rows[::-1]
    for cached in (False, True):
        validated = []
        catalogs = []

        def record(progress):
            value = progress.ready_collective_tuning
            if value is not None and value.step == "catalog":
                catalogs.append(
                    (value.key, value.payload["grid"], len(value.payload["candidates"]))
                )
            return coordinate(progress)

        with session(tmp_path, prime=False) as engine:
            result = engine.prepare(
                grid_declarations(rows, validated), coordinator=record
            )
            assert result.benchmarked_candidates == (0 if cached else 16)
            assert result.cache_hits == (6 if cached else 0)
            assert [key for key, _, _ in catalogs] == [
                "group/16",
                "group/24",
                "group/19",
                "group/17",
                "group/21",
                "group/22",
            ]
            assert all(count == 6 for _, _, count in catalogs)
            assert [grid["role"] for _, grid, _ in catalogs] == [
                "full",
                "full",
                "refined",
                "reused",
                "reused",
                "reused",
            ]
            assert catalogs[2][1]["parents"] == ("group/16", "group/24")
            assert result.selections["rows-16"].config == LaunchConfig(1, 1)
            assert result.selections["rows-19"].config == LaunchConfig(2, 2)
            assert result.selections["rows-17"].config == LaunchConfig(2, 2)
            assert result.selections["rows-21"].config == LaunchConfig(4, 2)
            assert result.selections["rows-22"].config == LaunchConfig(4, 2)
            for row in (17, 21, 22):
                assert result.coverage[f"rows-{row}"]["measured_count"] == 0
            if cached:
                assert validated == []
            else:
                assert [
                    (pair, producer) for row, pair, producer in validated if row == 17
                ] == [((2, 2), 1), ((2, 2), 2)]
                assert len(validated) == (16 + 3) * 2


@pytest.mark.parametrize("changes", ({"upper_bytes": 0}, {"band": -1}, {"band": True}))
def test_grid_rejects_invalid_intervals(changes):
    with pytest.raises(ValueError):
        CollectiveGrid(**({"upper_bytes": 32, "band": 2} | changes))


def test_grid_validation_failure_does_not_cache_the_follower(tmp_path, host_races):
    validated = []
    with session(tmp_path, prime=False) as engine:
        with pytest.raises(ValueError, match="exact-query validation"):
            engine.prepare(
                grid_declarations((16, 17, 19, 24), validated, failing=17),
                coordinator=coordinate,
            )
    validated.clear()
    with session(tmp_path, prime=False) as engine:
        result = engine.prepare(
            grid_declarations((16, 17, 19, 24), validated), coordinator=coordinate
        )
        assert result.selections["rows-17"].source == "tuned"
        assert [(pair, producer) for row, pair, producer in validated if row == 17] == [
            ((2, 2), 1),
            ((2, 2), 2),
        ]


def test_grid_agrees_on_calibration_role_before_binding(tmp_path, host_races):
    validated = []

    def disagree(progress):
        value = progress.ready_collective_tuning
        if value is not None and value.step == "catalog":
            peer = replace(
                value,
                payload=FrozenMapping(
                    {**value.payload, "grid": {"role": "reused", "parents": ("other",)}}
                ),
            )
            return value, peer
        return coordinate(progress)

    with session(tmp_path, prime=False) as engine:
        with pytest.raises(ValueError, match="disagree on grid"):
            engine.prepare(
                grid_declarations((16, 17, 19, 24), validated), coordinator=disagree
            )
    assert validated == []


def test_grid_parent_program_change_invalidates_only_dependent_intervals(
    tmp_path, host_races, monkeypatch
):
    import importlib
    from b12x._lib.compile_plan import ProgramKey, record_program
    from b12x._lib.compile_pool import CompilationPlan, CompileJob

    module = importlib.import_module("b12x.preparation.session")
    available = set()
    changed = False

    def program(row, width, blocks):
        version = int(changed and (row, width, blocks) == (16, 4, 1))
        return ProgramKey("cute", f"grid-{row}-{width}-{blocks}-{version}")

    def build(plans):
        for plan in plans:
            available.update(plan.programs)

    monkeypatch.setattr(
        module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (program(*job.args),)),
    )
    monkeypatch.setattr(
        module, "compiled_program_available", lambda key: key in available
    )
    monkeypatch.setattr(module, "compile_in_process", build)

    def prepare():
        items = []
        for item in grid_declarations((16, 17, 19, 21, 22, 24), []):
            row = item.plan.query.rows
            factory = item.benchmark_call
            original = item.plan._materialize

            def materialize(selection, device, original=original, row=row):
                state = original(selection, device)
                state.program = program(row, *state.pair)
                return state

            def benchmark(state, factory=factory):
                call = factory(state)

                def run():
                    assert state.program in available
                    record_program(state.program)
                    return state.value

                return replace(call, run=run)

            items.append(
                replace(
                    item,
                    benchmark_call=benchmark,
                    plan=replace(
                        item.plan,
                        _materialize=materialize,
                        _benchmark_call=benchmark,
                        _compile_jobs=lambda config, device, row=row: (
                            CompileJob.create(
                                "test.compiler:compile",
                                row,
                                config.width,
                                config.blocks,
                            ),
                        ),
                    ),
                )
            )
        with session(tmp_path, prime=False, compile_workers=0) as engine:
            result = engine.prepare(items, coordinator=coordinate)
            records = engine._race_progress_cache().ledger_records()
        return result, records

    def candidates(records, row):
        """``(width, blocks) -> candidate`` of the latest record of one row."""
        record = next(
            item["record"]
            for item in reversed(records)
            if item["record"]["query"]["rows"] == row
        )
        return {
            (c["config"]["width"], c["config"]["blocks"]): c
            for c in record["candidates"]
        }

    first, first_records = prepare()
    assert first.benchmarked_candidates == 16
    assert prepare()[0].cache_hits == 6
    changed = True
    result, records = prepare()
    # Only the changed (16, 4, 1) program is measured; the dependent races'
    # unchanged candidates restore their measurements.
    assert result.benchmarked_candidates == 1
    assert result.restored_candidates == 9
    assert result.cache_hits == 3
    changed_candidate = candidates(records, 16)[(4, 1)]
    assert changed_candidate["restored"] is False
    assert changed_candidate["programs"] == [["cute", "grid-16-4-1-1"]]
    assert changed_candidate["latency_us"] == pytest.approx(
        candidates(first_records, 16)[(4, 1)]["latency_us"]
    )
    assert all(
        c["restored"]
        for row in (16, 19)
        for pair, c in candidates(records, row).items()
        if c["latency_us"] is not None and (row, pair) != (16, (4, 1))
    )
    assert {
        name
        for name, selected in result.selections.items()
        if selected.source == "tuned"
    } == {"rows-16", "rows-19", "rows-17"}


def test_grid_parent_shortlist_change_invalidates_dependent_choices(
    tmp_path, host_races
):
    import json

    rows = (16, 17, 19, 21, 22, 24)
    with session(tmp_path, prime=False) as engine:
        engine.prepare(grid_declarations(rows, []), coordinator=coordinate)
        path = engine._cache.path
    payload = json.loads(path.read_text())
    anchor = next(
        record
        for record in payload["records"].values()
        if record["assignment"] == {"width": 1, "blocks": 1}
    )
    anchor["coverage"]["bucket_choices"][1] = {"width": 4, "blocks": 1}
    path.write_text(json.dumps(payload))
    with session(tmp_path, prime=False) as engine:
        result = engine.prepare(grid_declarations(rows, []), coordinator=coordinate)
        assert result.benchmarked_candidates == 4
        assert result.cache_hits == 4
        assert result.selections["rows-19"].source == "tuned"
        assert result.selections["rows-17"].source == "tuned"


def test_grid_cancellation_does_not_publish_a_reused_choice(tmp_path, host_races):
    rows = (16, 17, 19, 24)
    cancelled = False

    def cancel(progress):
        nonlocal cancelled
        value = progress.ready_collective_tuning
        if (
            value is not None
            and value.key == "group/17"
            and value.step.startswith("validated/")
        ):
            cancelled = True
            peer = replace(
                value, payload=FrozenMapping({**value.payload, "cancel": True})
            )
            return value, peer
        return coordinate(progress)

    with session(tmp_path, prime=False) as engine:
        result = engine.prepare(grid_declarations(rows, []), coordinator=cancel)
        assert cancelled
        assert result.selections["rows-17"].source == "default"
    validated = []
    with session(tmp_path, prime=False) as engine:
        result = engine.prepare(
            grid_declarations(rows, validated), coordinator=coordinate
        )
        assert result.benchmarked_candidates == 0
        assert result.cache_hits == 3
        assert result.selections["rows-17"].source == "tuned"
        assert [producer for row, _, producer in validated if row == 17] == [1, 2]


def test_grid_rank_membership_separates_calibration_families(tmp_path, host_races):
    items = grid_declarations((16, 17, 19, 24), [])
    items = tuple(
        replace(item, collective=replace(item.collective, ranks=(1, 2)))
        if item.plan.query.rows == 17
        else item
        for item in items
    )
    with session(tmp_path, prime=False) as engine:
        result = engine.prepare(items, coordinator=coordinate)
        assert result.coverage["rows-17"]["measured_count"] == 6
        assert result.benchmarked_candidates == 22


def test_grid_uses_global_minimum_and_band_maxima_as_full_anchors(tmp_path, host_races):
    catalogs = []

    def record(progress):
        value = progress.ready_collective_tuning
        if value is not None and value.step == "catalog":
            catalogs.append((value.key, value.payload["grid"]))
        return coordinate(progress)

    with session(tmp_path, prime=False) as engine:
        result = engine.prepare(
            grid_declarations((68, 16, 64, 24, 20, 72), []), coordinator=record
        )
    assert [key for key, plan in catalogs if plan["role"] == "full"] == [
        "group/16",
        "group/24",
        "group/72",
    ]
    assert [plan["parents"] for _, plan in catalogs if plan["role"] == "refined"] == [
        ("group/16", "group/24"),
        ("group/24", "group/72"),
        ("group/24", "group/72"),
    ]
    assert result.benchmarked_candidates == 26


@pytest.mark.parametrize("effort", ("audit", "off"))
def test_grid_preserves_full_audit_and_explicit_untuned_preparation(
    tmp_path, host_races, effort
):
    with autotune_effort(effort), session(tmp_path, prime=False) as engine:
        result = engine.prepare(
            grid_declarations((16, 17, 19, 24), []), coordinator=coordinate
        )
    assert result.benchmarked_candidates == (24 if effort == "audit" else 0)
    assert all("bucket_choices" not in value for value in result.coverage.values())


def test_grid_rejects_divergent_parent_records_before_refinement(tmp_path, host_races):
    validated = []

    def disagree(progress):
        value = progress.ready_collective_tuning
        if value is not None and value.key == "group/19" and value.step == "cache":
            parents = value.payload["grid_parents"]
            peer = replace(
                value,
                payload=FrozenMapping(
                    {
                        **value.payload,
                        "grid_parents": (("other", parents[0][1]), *parents[1:]),
                    }
                ),
            )
            return value, peer
        return coordinate(progress)

    with session(tmp_path, prime=False) as engine:
        with pytest.raises(ValueError, match="disagree on grid_parents"):
            engine.prepare(
                grid_declarations((16, 17, 19, 24), validated), coordinator=disagree
            )
    assert {row for row, _, _ in validated} == {16, 24}


def test_grid_cache_only_reuses_equivalent_renamed_bindings(tmp_path, host_races):
    rows = (16, 17, 19, 21, 22, 24)
    with session(tmp_path, prime=False) as engine:
        original = engine.prepare(grid_declarations(rows, []), coordinator=coordinate)
    validated = []
    renamed = tuple(
        replace(
            item,
            name="alias/" + item.name,
            collective=replace(item.collective, key="alias/" + item.collective.key),
        )
        for item in grid_declarations(rows, validated)
    )
    parents = []

    def record(progress):
        value = progress.ready_collective_tuning
        if value is not None and value.step == "catalog":
            parents.extend(value.payload["grid"]["parents"])
        return coordinate(progress)

    with session(tmp_path, prime=False, cache_only=True) as engine:
        result = engine.prepare(renamed, coordinator=record)
    assert result.cache_hits == len(rows)
    assert result.benchmarked_candidates == 0
    assert validated == []
    assert parents and all(name.startswith("alias/") for name in parents)
    assert {
        name.removeprefix("alias/"): value.config
        for name, value in result.selections.items()
    } == {name: value.config for name, value in original.selections.items()}


@pytest.mark.parametrize(
    "seed_cohort,cache_only", ((True, True), (True, False), (False, False))
)
def test_grid_retained_anchor_preserves_same_cohort_and_bound_payload(
    tmp_path, host_races, seed_cohort, cache_only
):
    rows = (16, 17, 19, 21, 22, 24)
    if seed_cohort:
        with session(tmp_path, prime=False) as engine:
            engine.prepare(grid_declarations(rows, []), coordinator=coordinate)
    validated = []
    items = grid_declarations(rows, validated)
    with session(tmp_path, prime=False, cache_only=cache_only) as engine:
        engine.prepare((items[0],), coordinator=coordinate)
        retained = items[0].plan.prepared
        validated.clear()
        result = engine.prepare(items, coordinator=coordinate)
        assert items[0].plan.prepared is retained
        assert result.benchmarked_candidates == (0 if seed_cohort else 10)
        assert result.cache_hits == (5 if seed_cohort else 0)
        assert result.selections["rows-17"].config == LaunchConfig(2, 2)
        assert result.selections["rows-21"].config == LaunchConfig(4, 2)
        assert all(row != 16 for row, _, _ in validated)


@pytest.mark.parametrize("retained_row", (17, 19))
def test_grid_does_not_promote_retained_partial_calibration_to_full_anchor(
    tmp_path, host_races, retained_row
):
    items = grid_declarations((16, 17, 19, 24), [])
    with session(tmp_path, prime=False) as engine:
        engine.prepare(items, coordinator=coordinate)
        retained = next(item for item in items if item.plan.query.rows == retained_row)
        payload = retained.plan.prepared
        other = grid_declarations((24,), [])[0]
        with pytest.raises(
            ValueError, match="cannot supply the declared full calibration"
        ):
            engine.prepare((retained, other), coordinator=coordinate)
        assert retained.plan.prepared is payload


def test_grid_preserves_ready_custom_benchmark_binding_without_calibration_record(
    tmp_path, host_races
):
    validated = []
    items = grid_declarations((16, 17, 19, 24), validated)
    custom = replace(
        items[0], benchmark_call=lambda state: items[0].benchmark_call(state)
    )
    with session(tmp_path, prime=False) as engine:
        engine.prepare((custom,), coordinator=coordinate)
        payload = items[0].plan.prepared
        assert payload.collective_tuning is None
        validated.clear()
        result = engine.prepare(items, coordinator=coordinate)
        assert items[0].plan.prepared is payload
        assert result.benchmarked_candidates == 12
        assert all(row != 16 for row, _, _ in validated)


@pytest.mark.parametrize("retained_row", (17, 19))
def test_grid_cancellation_preserves_retained_partial_binding(
    tmp_path, host_races, retained_row
):
    rows = (16, 17, 19, 24)
    with session(tmp_path, prime=False) as engine:
        items = grid_declarations(rows, [])
        engine.prepare(items, coordinator=coordinate)
        retained = next(item for item in items if item.plan.query.rows == retained_row)
        payload = retained.plan.prepared
        records = dict(engine._selection_cache().records)
        fresh = grid_declarations(rows, [])
        mixed = tuple(
            retained if item.plan.query.rows == retained_row else item for item in fresh
        )

        def cancel(progress):
            value = progress.ready_collective_tuning
            if (
                value is not None
                and value.key == "group/16"
                and value.step == "catalog"
            ):
                engine.cancel_tuning()
            return coordinate(progress)

        result = engine.prepare(mixed, coordinator=cancel)
        assert retained.plan.prepared is payload
        assert result.selections[retained.name] == payload.selection
        assert result.selections["rows-16"].source == "cached"
        assert all(
            selection.source == "default"
            for name, selection in result.selections.items()
            if name not in (retained.name, "rows-16")
        )
        assert result.benchmarked_candidates == 0
        assert engine._selection_cache().records == records


@pytest.mark.parametrize("frozen", (False, True))
@pytest.mark.parametrize("retained_row", (16, 19))
def test_grid_retained_binding_rejects_different_rank_membership(
    tmp_path, host_races, frozen, retained_row
):
    with session(tmp_path, prime=False) as engine:
        items = grid_declarations((16, 17, 19, 24), [])
        engine.prepare(items, coordinator=coordinate)
        retained = next(item for item in items if item.plan.query.rows == retained_row)
        payload = retained.plan.prepared
        if frozen:
            engine.freeze()
        result = engine.prepare(items, coordinator=coordinate)
        assert result.benchmarked_candidates == 0
        changed = replace(
            retained, collective=replace(retained.collective, ranks=(0, 2))
        )
        with pytest.raises(ValueError, match="prepared ranks are \\(0, 1\\)"):
            engine.prepare((changed,), coordinator=coordinate)
        assert retained.plan.prepared is payload


def test_grid_same_plan_rejects_different_rank_groups_before_preparation(
    tmp_path, host_races
):
    validated = []
    (item,) = grid_declarations((16,), validated)
    alias = replace(
        item,
        name="different-ranks",
        collective=replace(item.collective, key="different-ranks", ranks=(0, 2)),
    )
    with session(tmp_path, prime=False) as engine:
        with pytest.raises(
            ValueError, match="same Plan must agree on collective ranks"
        ):
            engine.prepare((item, alias), coordinator=coordinate)
        assert item.plan.prepared is None
        assert validated == []
        assert not engine._selection_cache().records
        result = engine.prepare((item,), coordinator=coordinate)
        assert result.selections[item.name].source == "tuned"


@pytest.mark.parametrize("grid", (False, True))
@pytest.mark.parametrize("failure", ("validation", "cancel", "success"))
def test_each_producer_agrees_on_validation_and_cancellation_before_invoking_again(
    tmp_path, host_races, monkeypatch, grid, failure
):
    from contextlib import ExitStack

    from triton import knobs

    from b12x._lib import compiler

    original_compile = compiler._call_cute_compile
    original_listener = knobs.compilation.listener
    monkeypatch.setattr(compiler, "_call_cute_compile", original_compile)
    monkeypatch.setattr(knobs.compilation, "listener", original_listener)
    entered = [[], []]
    with ExitStack() as stack:
        jobs = []
        for rank in range(2):
            engine = stack.enter_context(
                session(tmp_path / str(rank), prime=False, compile_workers=0)
            )
            items = grid_declarations((16, 17, 19, 24), [])
            if not grid:
                items = tuple(
                    replace(
                        item,
                        plan=replace(
                            item.plan,
                            contract=replace(
                                item.plan.contract, collective_bucket=None
                            ),
                        ),
                    )
                    for item in items
                )
            target = items[1]

            def benchmark(
                state, factory=target.benchmark_call, rank=rank, engine=engine
            ):
                call = factory(state)

                def run():
                    entered[rank].append(state.produced)
                    return call.run()

                def validate():
                    call.validate()
                    if rank == 0 and state.produced == 1:
                        if failure == "validation":
                            raise ValueError("rank zero rejected the first producer")
                        if failure == "cancel":
                            engine.cancel_tuning()

                return replace(call, run=run, validate=validate)

            items = (
                items[0],
                replace(
                    target,
                    benchmark_call=benchmark,
                    plan=replace(target.plan, _benchmark_call=benchmark),
                ),
                *items[2:],
            )
            jobs.append(engine.begin(items))
        allowed = {}
        states = [None, None]
        errors = [None, None]
        try:
            for _ in range(10000):
                for rank, job in enumerate(jobs):
                    try:
                        if states[rank] is None or not states[rank].done:
                            states[rank] = job.advance(**allowed)
                    except Exception as error:
                        errors[rank] = error
                    assert compiler._call_cute_compile is original_compile
                    assert knobs.compilation.listener is original_listener
                if any(errors) or all(state.done for state in states):
                    break
                allowed = {}
                if all(state.ready_collective_tuning is not None for state in states):
                    allowed["collective_tuning"] = tuple(
                        state.ready_collective_tuning for state in states
                    )
                elif all(state.ready_collectives for state in states):
                    pending = tuple(state.ready_collectives[0] for state in states)
                    assert pending[0] == pending[1]
                    allowed["collective_key"] = pending[0].key
            else:
                pytest.fail("collective preparation did not terminate")
            expected = [1, 2] * (1 if grid else 6) if failure == "success" else [1]
            assert entered == [expected, expected]
            if failure == "validation":
                assert isinstance(errors[0], ValueError)
                assert str(errors[0]) == "rank zero rejected the first producer"
                assert isinstance(errors[1], RuntimeError)
                assert (
                    "rank 0: ValueError: rank zero rejected the first producer"
                    in str(errors[1])
                )
            else:
                assert errors == [None, None]
                source = "tuned" if failure == "success" else "default"
                assert all(
                    job.result().selections["rows-17"].source == source for job in jobs
                )
        finally:
            for job in jobs:
                job.close()
            assert compiler._call_cute_compile is original_compile
            assert knobs.compilation.listener is original_listener


def _dsv41_tp4_allreduce_request(rows, *, preferred, validated, has_addend=True):
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        TUNING,
    )
    from b12x.preparation import MemoryRequirements, Plan

    hidden = 5120
    size_packs = (rows * hidden) // 8
    pull_blocks = min(32, max(1, -(-size_packs // 512)))
    simple_blocks = min(36, max(1, -(-size_packs // 128)))
    native_oneshot = dict(
        world_size=4,
        rank=0,
        topology="pcie_ipc",
        surface="OneshotAllReduce.all_reduce",
        setup=dict(shape=(rows, hidden), payload_ready_max_blocks=64),
    )
    alternatives = {}
    for name, default_blocks, default_threads in (
        ("pull", pull_blocks, 512),
        ("remote_push_full", 16, 256),
        ("remote_push_ll", 36, 128),
        ("remote_push_rsag", 16, 256),
        ("remote_push_simple", simple_blocks, 128),
    ):
        call = dict(
            transport=name,
            dtype="bfloat16",
            stage_input=True,
            size_packs=size_packs,
            threads=default_threads,
            blocks=default_blocks,
        )
        if has_addend:
            call["has_addend"] = True
        alternatives[name] = dict(native_oneshot, call=call)
    ts_call = dict(
        dtype="bfloat16",
        shape=(rows, hidden),
        threads=128,
        block_limit=64,
        row_elems=8,
        transport="push",
    )
    if has_addend:
        ts_call["has_addend"] = True
    native_ts = dict(
        world_size=4,
        rank=0,
        topology="pcie_ipc",
        surface="PCIeTwoShotBF16.all_reduce",
        setup={},
    )
    alternatives["twoshot"] = dict(native_ts, call=ts_call)
    alternatives["twoshot_pairwise"] = dict(
        native_ts,
        call=dict(ts_call, block_limit=8, payload_schedule="pairwise"),
    )
    query = CollectiveQuery(
        operation="all_reduce",
        world_size=4,
        rank=0,
        alternatives=FrozenMapping(alternatives),
        default=CollectiveConfig(
            implementation="remote_push_rsag", threads=256, blocks=16
        ),
    )

    def benchmark(state, rows=rows):
        return PreparedCall(
            run=lambda: None,
            output=5 if state == preferred else 9,
            produce=lambda: None,
            validate=lambda: validated.append((rows, state)),
        )

    plan = Plan(
        contract=TUNING,
        query=query,
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: selection.config,
        _benchmark_call=benchmark,
    )
    name = f"dsv41-r{rows}-add{int(has_addend)}"
    return plan.request(
        name=name,
        collective=CollectiveRequirement(name, (0, 1, 2, 3)),
        prepare_call=lambda state: PreparedCall(run=lambda: None),
    )


def test_refined_and_reused_efficiency_pruned_warm_reload(tmp_path, host_races):
    rows_list = (16, 20, 25, 27)

    def make_items(validated):
        base = grid_declarations(rows_list, validated, limit=1)
        tuning = base[0].plan.contract
        original_parameters = tuning.parameters

        def parameters(query, device):
            space = original_parameters(query, device)
            if query.rows == 20:
                excluded = ((1, 1), (4, 2))
            elif query.rows == 25:
                excluded = ((4, 2),)
            else:
                return space
            return replace(
                space,
                efficiency_predicates=(
                    lambda a, excluded=excluded: (a["width"], a["blocks"])
                    not in excluded,
                ),
            )

        shared_contract = replace(tuning, parameters=parameters)
        return [
            replace(item, plan=replace(item.plan, contract=shared_contract))
            for item in base
        ]

    with session(tmp_path) as engine:
        cold = engine.prepare(make_items([]), coordinator=coordinate)
    assert 0 < cold.coverage["rows-20"]["measured_count"] <= 2
    assert cold.selections["rows-20"].config == LaunchConfig(1, 1)
    assert cold.coverage["rows-25"]["measured_count"] == 0
    assert cold.selections["rows-25"].config == LaunchConfig(4, 2)

    with session(tmp_path) as engine:
        warm = engine.prepare(make_items([]), coordinator=coordinate)
    assert warm.benchmarked_candidates == 0
    for row in rows_list:
        assert warm.selections[f"rows-{row}"].source == "cached"
        assert (
            warm.selections[f"rows-{row}"].config
            == cold.selections[f"rows-{row}"].config
        )


@pytest.mark.parametrize(
    "forged",
    [
        dict(implementation="remote_push_rsag", threads=999, blocks=16),
        dict(implementation="remote_push_rsag", threads=256, blocks=128),
        dict(implementation="remote_push_rsag", threads=256, blocks=16, submode="bad"),
        dict(
            implementation="remote_push_rsag", threads=256, blocks=16, active_blocks=4
        ),
        dict(implementation="twoshot", threads=999, blocks=16),
        dict(implementation="twoshot", threads=128, blocks=128),
        dict(implementation="twoshot", threads=128, blocks=16, submode="bad"),
        dict(implementation="twoshot", threads=128, blocks=16, active_blocks=4),
    ],
)
def test_collective_tuning_rejects_unvalidated_query_default(forged):
    from b12x.comm.pcie._collective_tuning import CollectiveConfig, _validate_config

    base = _dsv41_tp4_allreduce_request(
        16,
        preferred=CollectiveConfig(
            implementation="remote_push_rsag", threads=256, blocks=16
        ),
        validated=[],
    ).plan.query
    bad_default = CollectiveConfig(**forged)
    query = replace(base, default=bad_default)
    with pytest.raises(ValueError):
        _validate_config(query, bad_default, None)


def test_restricted_and_shape_alias_under_scratch_limit_admit_pruned_winners(
    tmp_path, host_races
):
    """Restricted and shape_alias hits under scratch_limit admit legal pruned choices that fit."""
    from b12x.preparation import MemoryRequirements, ScratchBufferSpec
    import torch

    rows_list = (16, 20, 25, 27)

    def make_items(*, prune=True, oversize_nonwinner=False, oversize_winner=False):
        base = grid_declarations(rows_list, [], limit=1)
        tuning = base[0].plan.contract
        original_parameters = tuning.parameters

        def parameters(query, device):
            space = original_parameters(query, device)
            if not prune:
                return space
            # Prune parent winners (1, 1) on refined row 20 and (4, 2) on reused row 25.
            if query.rows == 20:
                excluded = ((1, 1), (4, 2))
            elif query.rows == 25:
                excluded = ((4, 2),)
            else:
                return space
            return replace(
                space,
                efficiency_predicates=(
                    lambda a, excluded=excluded: (a["width"], a["blocks"])
                    not in excluded,
                ),
            )

        def memory(config, device):
            size = 256
            if oversize_nonwinner and (config.width, config.blocks) == (1, 2):
                size = 4096
            elif oversize_winner and (config.width, config.blocks) in ((1, 1), (4, 2)):
                size = 4096
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="ws",
                        shape=(size,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            )

        shared_contract = replace(tuning, parameters=parameters)
        return [
            replace(
                item,
                plan=replace(
                    item.plan, contract=shared_contract, _memory_requirements=memory
                ),
            )
            for item in base
        ]

    # 1. Cold run without scratch_limit saves shape_alias records for pruned rows 20 & 25.
    with session(tmp_path / "alias") as engine:
        cold = engine.prepare(make_items(prune=True), coordinator=coordinate)
    assert cold.selections["rows-20"].config == LaunchConfig(1, 1)
    assert cold.selections["rows-25"].config == LaunchConfig(4, 2)

    # Single-shape row 20 replay under scratch_limit hits shape_alias even though (1, 1)
    # is efficiency-pruned from obligation.candidates, and rejects it when oversize.
    with session(tmp_path / "alias", cache_only=True) as engine:
        engine.configure_scratch_limit(1024)
        alias_hit = engine.prepare(
            [make_items(prune=True, oversize_nonwinner=True)[1]],
            coordinator=coordinate,
        )
    assert alias_hit.selections["rows-20"].source == "cached"
    assert alias_hit.selections["rows-20"].config == LaunchConfig(1, 1)

    with session(tmp_path / "alias", cache_only=True) as engine:
        engine.configure_scratch_limit(1024)
        with pytest.raises(LookupError):
            engine.prepare(
                [make_items(prune=True, oversize_winner=True)[1]],
                coordinator=coordinate,
            )

    # 2. Restricted-key warm reload for refined (row 20) and reused (row 25) under scratch_limit.
    with session(tmp_path / "restricted") as engine:
        engine.configure_scratch_limit(1024)
        cold_r = engine.prepare(
            make_items(prune=False, oversize_nonwinner=True), coordinator=coordinate
        )
    with session(tmp_path / "restricted", cache_only=True) as engine:
        engine.configure_scratch_limit(1024)
        warm_r = engine.prepare(
            make_items(prune=False, oversize_nonwinner=True), coordinator=coordinate
        )
    assert warm_r.benchmarked_candidates == 0
    for row in rows_list:
        assert warm_r.selections[f"rows-{row}"].source == "cached"
        assert (
            warm_r.selections[f"rows-{row}"].config
            == cold_r.selections[f"rows-{row}"].config
        )
