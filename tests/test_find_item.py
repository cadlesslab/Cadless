"""Finding a stored item by its interface: what fits a box and mates by a feature.

The search answers only from nodes the caller can read: a node held by a version
of the caller's own project or of the build's (the catalogue). Another owner's
work is never an answer, and never named as where an answer came from.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog.item import Interface
from cadless.find_item import (
    FeatureTerm,
    InterfaceQuery,
    find_item,
    interface_query,
    meets,
    parse_feature,
    parse_fits,
)
from cadless.identity import SYSTEM_KEY, Principal, register_principal_resolver
from cadless.identity import unregister_principal_resolver as _unregister
from cadless.scoped_store import ScopedStore
from cadless.store import Store

A = "user-a"
B = "user-b"
HEADER = "X-Test-Principal"


def run(coro):
    return asyncio.run(coro)


def _key(n: int) -> str:
    return f"{n:064x}"


def _interface(envelope, *features):
    return {
        "envelope": envelope,
        "features": [
            {"name": name, "kind": kind, "frame": [0, 0, 0, 1, 0, 0, 0], "sizes": sizes}
            for name, kind, sizes in features
        ],
    }


BORE_52 = ("axle-hole", "bore", {"diameter": 5.2})


async def _node(store: Store, n: int, project_id: int, owner, interface) -> str:
    """A solid node with ``interface``, held by a fresh version of ``project_id``."""
    key = _key(n)
    await store.record_solid_node(key, doc={"kind": "solid"}, recipe="r", params={}, blobs=[])
    version = await store.add_version(project_id, "p", "code", True, owner=owner)
    await store.hold_node(key, f"version:{version.id}")
    await store.record_node_interface(key, interface)
    return key


@pytest.fixture
def world(tmp_path):
    """The catalogue, A's own work and B's private work, each with interfaced nodes."""
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await store.init()
        wheel = await store.create_project("Wheel", catalog_item_id="wheel", owner=SYSTEM_KEY)
        crate = await store.create_project("Crate", catalog_item_id="storage-box", owner=SYSTEM_KEY)
        gear = await store.create_project("Gear", catalog_item_id="gear", owner=SYSTEM_KEY)
        mine = await store.create_project("A's hub", owner=A)
        theirs = await store.create_project("B's secret hub", owner=B)
        keys = {
            # Meets both: a 5.2 mm bore, inside 30 x 30 x 15.
            "wheel": await _node(store, 1, wheel.id, SYSTEM_KEY, _interface([20, 20, 10], BORE_52)),
            # The bore, but too tall for the box.
            "crate": await _node(store, 2, crate.id, SYSTEM_KEY, _interface([20, 20, 40], BORE_52)),
            # Fits, but its bore is 6 mm.
            "gear": await _node(
                store, 3, gear.id, SYSTEM_KEY, _interface([10, 10, 5], ("h", "bore", {"d": 6.0}))
            ),
            "mine": await _node(store, 4, mine.id, A, _interface([25, 25, 12], BORE_52)),
            "theirs": await _node(store, 5, theirs.id, B, _interface([5, 5, 5], BORE_52)),
        }
        return keys, theirs.id

    keys, theirs_id = run(seed())
    return store, keys, theirs_id


ACCEPTANCE = InterfaceQuery(
    fits=(30.0, 30.0, 15.0), features=(FeatureTerm("bore", "diameter", 5.2),)
)


def test_a_bore_that_fits_returns_the_items_meeting_both(world):
    store, keys, _ = world
    found = run(find_item(ScopedStore(store, Principal(A)), None, ACCEPTANCE)).items
    assert {item.key for item in found} == {keys["wheel"], keys["mine"]}
    wheel = next(item for item in found if item.key == keys["wheel"])
    assert [s.catalog_item_id for s in wheel.sources] == ["wheel"]


def test_another_owners_private_node_is_never_returned(world):
    store, keys, _ = world
    for query in (ACCEPTANCE, InterfaceQuery()):
        found = run(find_item(ScopedStore(store, Principal(A)), None, query)).items
        seen = {item.key for item in found}
        assert keys["theirs"] not in seen
    # The owner finds it, so its absence above is the scope and not the filter.
    seen_by_b = run(find_item(ScopedStore(store, Principal(B)), None, ACCEPTANCE))
    assert keys["theirs"] in {item.key for item in seen_by_b.items}


def test_a_shared_node_names_only_the_callers_sources(world):
    """Two owners who built the same leaf hold one node; neither learns of the other."""
    store, keys, theirs_id = world

    async def b_holds_the_wheel_too():
        version = await store.add_version(theirs_id, "p", "code", True, owner=B)
        await store.hold_node(keys["wheel"], f"version:{version.id}")

    run(b_holds_the_wheel_too())
    found = run(find_item(ScopedStore(store, Principal(A)), "secret", InterfaceQuery()))
    assert found.items == ()
    wheel = next(
        item
        for item in run(find_item(ScopedStore(store, Principal(A)), None, ACCEPTANCE)).items
        if item.key == keys["wheel"]
    )
    assert {s.project_name for s in wheel.sources} == {"Wheel"}


def test_the_text_matches_names_ids_and_feature_names(world):
    store, keys, _ = world
    scoped = ScopedStore(store, Principal(A))

    def keys_for(text):
        return [i.key for i in run(find_item(scoped, text, InterfaceQuery())).items]

    assert keys_for("STORAGE") == [keys["crate"]]
    assert keys_for("Hub") == [keys["mine"]]
    by_feature = set(keys_for("axle-hole"))
    assert by_feature == {keys["wheel"], keys["crate"], keys["mine"]}


def test_the_result_count_is_bounded(world):
    store, _, _ = world
    found = run(find_item(ScopedStore(store, Principal(A)), None, InterfaceQuery(), limit=2))
    assert len(found.items) == 2
    assert found.more
    everything = run(find_item(ScopedStore(store, Principal(A)), None, InterfaceQuery()))
    assert len(everything.items) == 4
    assert not everything.more
    with pytest.raises(ValueError):
        run(find_item(ScopedStore(store, Principal(A)), None, InterfaceQuery(), limit=51))
    with pytest.raises(ValueError):
        run(find_item(ScopedStore(store, Principal(A)), "x" * 101, InterfaceQuery()))


def test_an_interface_is_checked_before_it_is_recorded(world):
    store, keys, _ = world
    with pytest.raises(ValueError):
        run(store.record_node_interface(keys["wheel"], {"envelope": [1, 2]}))
    with pytest.raises(ValueError):
        run(store.record_node_interface(keys["wheel"], _interface([1, 1, 1], ("h", "hole", {}))))
    with pytest.raises(ValueError):
        run(store.record_node_interface(keys["wheel"], _interface([0, 1, 1])))
    many = [(f"f{i}", "free", {f"s{j}": 1.0 for j in range(64)}) for i in range(256)]
    with pytest.raises(ValueError):
        run(store.record_node_interface(keys["wheel"], _interface([1, 1, 1], *many)))
    with pytest.raises(LookupError):
        run(store.record_node_interface(_key(99), _interface([1, 1, 1])))


@pytest.mark.parametrize(
    "text",
    [
        "30,30",
        "30,30,15,1",
        "nan,1,1",
        "inf,1,1",
        "1e3,1,1",
        "-1,1,1",
        "0,1,1",
        "10001,1,1",
        "1_0,1,1",
        " 30,30,15",
        "1.005,1,1",
        "\u0663,1,1",
        "1" * 65,
    ],
)
def test_a_malformed_envelope_is_refused(text):
    with pytest.raises(ValueError):
        parse_fits(text)


def test_an_envelope_reads_as_three_millimetre_sizes():
    assert parse_fits("30,30.5,15") == (30.0, 30.5, 15.0)


@pytest.mark.parametrize(
    "text",
    [
        "hole:diameter=5.2",
        "bore:",
        "bore:5.2",
        "bore:diameter=nan",
        "bore:diameter=0",
        "bore:=5.2",
        "bore:dia meter=5.2",
        "bore:diameter=" + "1" * 40,
        "BORE",
    ],
)
def test_a_malformed_feature_is_refused(text):
    with pytest.raises(ValueError):
        parse_feature(text)


def test_a_feature_reads_as_a_kind_and_an_optional_size():
    assert parse_feature("bore:diameter=5.2") == FeatureTerm("bore", "diameter", 5.2)
    assert parse_feature("slot") == FeatureTerm("slot")
    with pytest.raises(ValueError):
        interface_query(None, ["bore"] * 5)


@pytest.fixture
def hosted(world):
    store, keys, _ = world
    register_principal_resolver(lambda request: Principal(request.headers.get(HEADER, "nobody")))
    try:
        with TestClient(create_app(store=store)) as client:
            yield client, keys
    finally:
        _unregister()


def test_the_route_answers_the_acceptance_query_for_the_caller_only(hosted):
    client, keys = hosted
    params = {"fits": "30,30,15", "feature": "bore:diameter=5.2"}
    as_a = client.get("/catalog/items", params=params, headers={HEADER: A})
    assert as_a.status_code == 200
    assert {item["key"] for item in as_a.json()["items"]} == {keys["wheel"], keys["mine"]}
    as_b = client.get("/catalog/items", params=params, headers={HEADER: B})
    assert {item["key"] for item in as_b.json()["items"]} == {keys["wheel"], keys["theirs"]}


@pytest.mark.parametrize(
    "params",
    [
        {"fits": "nan,1,1"},
        {"feature": "hole:diameter=5"},
        {"feature": ["bore"] * 5},
    ],
)
def test_the_route_refuses_a_malformed_query(hosted, params):
    client, _ = hosted
    assert client.get("/catalog/items", params=params, headers={HEADER: A}).status_code == 422


def _meets(envelope, features, query):
    return meets(Interface.model_validate(_interface(envelope, *features)), query)


BORE = FeatureTerm("bore", "diameter", 5.2)


def test_a_size_is_asked_for_by_its_name():
    deep_narrow = [("h", "bore", {"diameter": 3.0, "depth": 5.2})]
    assert not _meets([9, 9, 9], deep_narrow, InterfaceQuery(features=(BORE,)))
    depth = FeatureTerm("bore", "depth", 5.2)
    assert _meets([9, 9, 9], deep_narrow, InterfaceQuery(features=(depth,)))


def test_sizes_are_compared_on_a_hundredth_grid():
    assert _meets([9, 9, 9], [("h", "bore", {"diameter": 5.204})], InterfaceQuery(features=(BORE,)))
    assert not _meets(
        [9, 9, 9], [("h", "bore", {"diameter": 5.21})], InterfaceQuery(features=(BORE,))
    )


def test_an_envelope_fits_turned_a_quarter_turn():
    axle = InterfaceQuery(fits=(40.0, 10.0, 10.0))
    assert _meets([10, 10, 40], [], axle)
    assert not _meets([10, 11, 40], [], axle)


def test_an_envelope_equal_to_the_box_fits():
    assert _meets([30, 30, 15], [], InterfaceQuery(fits=(30.0, 30.0, 15.0)))


def test_no_envelope_fits_no_box():
    assert not meets(Interface(), InterfaceQuery(fits=(30.0, 30.0, 15.0)))
    assert meets(Interface(), InterfaceQuery())


def test_every_feature_asked_for_is_needed():
    slot = FeatureTerm("slot")
    both = InterfaceQuery(features=(BORE, slot))
    assert _meets([9, 9, 9], [BORE_52, ("s", "slot", {})], both)
    assert not _meets([9, 9, 9], [BORE_52], both)


def test_a_feature_of_another_kind_is_not_the_one_asked_for():
    peg = [("p", "peg", {"diameter": 5.2})]
    assert not _meets([9, 9, 9], peg, InterfaceQuery(features=(BORE,)))


def test_two_features_asked_for_need_two_features():
    twice = InterfaceQuery(features=(BORE, BORE))
    assert not _meets([9, 9, 9], [BORE_52], twice)
    assert _meets([9, 9, 9], [BORE_52, ("other", "bore", {"diameter": 5.2})], twice)
    # One feature able to serve either term is given to the term only it can serve.
    either = InterfaceQuery(features=(FeatureTerm("bore"), BORE))
    assert _meets([9, 9, 9], [BORE_52, ("plain", "bore", {})], either)


def test_a_node_many_projects_hold_names_a_few_newest_first(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await store.init()
        key = None
        for n in range(10):
            project = await store.create_project(f"Copy {n}", owner=A)
            if key is None:
                key = await _node(store, 1, project.id, A, _interface([1, 1, 1], BORE_52))
            else:
                version = await store.add_version(project.id, "p", "code", True, owner=A)
                await store.hold_node(key, f"version:{version.id}")
        return key

    key = run(seed())
    scoped = ScopedStore(store, Principal(A))
    (item,) = run(find_item(scoped, None, InterfaceQuery())).items
    assert [s.project_name for s in item.sources] == [f"Copy {n}" for n in range(9, 1, -1)]
    (by_text,) = run(find_item(scoped, "copy 0", InterfaceQuery())).items
    assert by_text.key == key
    assert by_text.sources[0].project_name == "Copy 0"
    assert len(by_text.sources) == 8


def test_a_project_is_named_once_by_its_newest_version(world):
    store, keys, _ = world

    async def again():
        projects = await store.catalog_item_ids()
        wheel = next(pid for pid, item in projects.items() if item == "wheel")
        version = await store.add_version(wheel, "p", "code", True)
        await store.hold_node(keys["wheel"], f"version:{version.id}")
        return version.id

    newest = run(again())
    found = run(find_item(ScopedStore(store, Principal(A)), "wheel", InterfaceQuery())).items
    assert [s.version_id for s in found[0].sources] == [newest]


def test_a_search_past_its_budget_goes_on_after_the_last_node_it_examined(tmp_path, monkeypatch):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await store.init()
        project = await store.create_project("Parts", owner=A)
        for n in range(1, 7):
            features = [BORE_52] if n == 6 else []
            await _node(store, n, project.id, A, _interface([1, 1, 1], *features))

    run(seed())
    monkeypatch.setattr("cadless.store.MOST_NODES_SCANNED", 5)
    monkeypatch.setattr("cadless.store._FIND_BATCH", 2)
    scoped = ScopedStore(store, Principal(A))
    bore = InterfaceQuery(features=(BORE,))
    first = run(find_item(scoped, None, bore))
    assert (first.items, first.more, first.after) == ((), True, _key(5))
    second = run(find_item(scoped, None, bore, after=first.after))
    assert [item.key for item in second.items] == [_key(6)]
    assert (second.more, second.after) == (False, None)


def test_a_page_goes_on_after_its_last_answer(world):
    store, keys, _ = world
    scoped = ScopedStore(store, Principal(A))
    first = run(find_item(scoped, None, InterfaceQuery(), limit=2))
    assert first.after == first.items[-1].key
    rest = run(find_item(scoped, None, InterfaceQuery(), after=first.after))
    assert [i.key for i in first.items + rest.items] == [
        keys["wheel"],
        keys["crate"],
        keys["gear"],
        keys["mine"],
    ]


@pytest.mark.parametrize("after", ["1" * 63, "A" * 64, "g" * 64, "1" * 65])
def test_a_search_goes_on_only_after_a_node_key(world, after):
    store, _, _ = world
    with pytest.raises(ValueError):
        run(find_item(ScopedStore(store, Principal(A)), None, InterfaceQuery(), after=after))


def test_the_text_is_matched_without_its_surrounding_space(world):
    store, keys, _ = world
    found = run(find_item(ScopedStore(store, Principal(A)), "  hub  ", InterfaceQuery()))
    assert [item.key for item in found.items] == [keys["mine"]]


def _budgeted(tmp_path, monkeypatch, b_holds, a_holds):
    """A store where B privately holds the nodes numbered ``b_holds`` and A
    ``a_holds``, every one with an interface and none with a bore; the search's
    budget cut to five nodes in batches of two."""
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def seed():
        await store.init()
        theirs = await store.create_project("B's", owner=B)
        mine = await store.create_project("A's", owner=A)
        for n in b_holds:
            await _node(store, n, theirs.id, B, _interface([1, 1, 1]))
        for n in a_holds:
            await _node(store, n, mine.id, A, _interface([1, 1, 1]))

    run(seed())
    monkeypatch.setattr("cadless.store.MOST_NODES_SCANNED", 5)
    monkeypatch.setattr("cadless.store._FIND_BATCH", 2)
    return ScopedStore(store, Principal(A))


def test_a_page_never_ends_on_a_node_the_caller_cannot_read(tmp_path, monkeypatch):
    scoped = _budgeted(tmp_path, monkeypatch, b_holds=range(1, 7), a_holds=())
    found = run(find_item(scoped, None, InterfaceQuery(features=(BORE,))))
    assert (found.items, found.more, found.after) == ((), False, None)


def test_where_a_page_ends_tells_nothing_of_which_keys_another_holds(tmp_path, monkeypatch):
    # B holds 1 to 10, A 20 to 30. Were B's nodes walked, a page going on after
    # 4 would end on 9 and one after 5 on 10: a difference that says 5 is held.
    scoped = _budgeted(tmp_path, monkeypatch, b_holds=range(1, 11), a_holds=range(20, 31))
    bore = InterfaceQuery(features=(BORE,))
    before = run(find_item(scoped, None, bore, after=_key(4)))
    at = run(find_item(scoped, None, bore, after=_key(5)))
    assert (before.more, before.after) == (at.more, at.after) == (True, _key(24))


def test_a_holder_spelled_otherwise_than_a_version_reads_as_none(world):
    store, keys, _ = world

    async def held_oddly():
        project = await store.create_project("A's other", owner=A)
        version = await store.add_version(project.id, "p", "code", True, owner=A)
        await store.hold_node(keys["theirs"], f"version:0{version.id}")
        await store.hold_node(keys["theirs"], f"imports:{version.id}x")

    run(held_oddly())
    found = run(find_item(ScopedStore(store, Principal(A)), None, InterfaceQuery())).items
    assert keys["theirs"] not in {item.key for item in found}


def test_a_page_holding_every_answer_says_there_are_no_more(world):
    store, _, _ = world
    found = run(find_item(ScopedStore(store, Principal(A)), None, InterfaceQuery(), limit=4))
    assert len(found.items) == 4
    assert (found.more, found.after) == (False, None)
