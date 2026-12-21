"""A version's tree of nodes: addressed by path, changed in memory, re-keyed above its leaves."""

import asyncio
from dataclasses import replace

import pytest

from cadless import closure
from cadless.closure import ClosureRefused, Leaf, Members, Stored, build_closure, resolve
from cadless.config import Settings
from cadless.item_key import helpers_called
from cadless.members import build_nodes
from cadless.node_tree import (
    HERE,
    LeafNode,
    Member,
    MembersNode,
    NodeConflict,
    NodeNotFound,
    NodeRefused,
    Step,
    described,
    find,
    leaf_places,
    locate,
    member_name,
    parse_path,
    part_names,
    placed,
    rekeyed,
    reparametrized,
    same_tree,
    split,
    to_closure,
    with_member,
    with_steps,
    without_member,
)
from cadless.store import Store

BOX = "from build123d import Box\nparams = {'w': 3.0}\nresult = Box(params['w'], 1, 1)\n"
K = [f"{n:064x}" for n in range(1, 8)]
AWAY = (5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _leaf(key, **params):
    return LeafNode(key, BOX, {"w": 3.0, **params}, {"w": "float"})


def _tree():
    """root: body, axle (wheel, wheel, hub)."""
    axle = MembersNode(
        K[4],
        (
            Member("wheel", _leaf(K[1]), AWAY),
            Member("wheel", _leaf(K[1])),
            Member("hub", _leaf(K[2])),
        ),
    )
    return MembersNode(K[5], (Member("body", _leaf(K[0])), Member("axle", axle, AWAY)))


# ---- paths -------------------------------------------------------------------


def test_the_empty_path_is_the_root_and_an_empty_segment_is_refused():
    assert parse_path("") == ()
    assert locate(_tree(), "") == ()
    for bad in ("axle//hub", "axle/", "/axle"):
        with pytest.raises(NodeRefused, match="empty segment"):
            parse_path(bad)


def test_a_segment_names_a_member_and_name_n_the_nth_of_one_name():
    tree = _tree()

    assert locate(tree, "axle/hub") == (1, 2)
    assert locate(tree, "axle/wheel[0]") == (1, 0)
    assert locate(tree, "axle/wheel[1]") == (1, 1)
    assert find(tree, "body").key == K[0]


def test_a_name_two_members_share_is_refused_and_a_missing_one_is_not_found():
    tree = _tree()

    with pytest.raises(NodeRefused, match="2 members are named 'wheel'"):
        locate(tree, "axle/wheel")
    for missing in ("axle/wheel[2]", "axle/tyre", "body/inside", "axle/wheel[01]"):
        with pytest.raises(NodeNotFound):
            locate(tree, missing)


_LONG = "y" * 6000


@pytest.mark.parametrize(
    ("path", "says"),
    [
        (f"{_LONG}//b", "holds an empty segment"),
        (f"body/{_LONG}", "is a leaf"),
        (f"axle/[{'9' * 6000}]", "no member is named"),
        (f"axle/{_LONG}", "no member is named"),
    ],
)
def test_a_path_past_any_name_is_quoted_short_in_its_refusal(path, says):
    with pytest.raises((NodeRefused, NodeNotFound)) as refused:
        locate(_tree(), path)

    assert says in str(refused.value)
    assert len(str(refused.value)) < 300


def test_a_shared_name_and_a_new_member_s_name_are_quoted_short():
    shared = MembersNode(K[5], (Member(_LONG, _leaf(K[0])), Member(_LONG, _leaf(K[1]))))
    with pytest.raises(NodeRefused) as refused:
        locate(shared, _LONG)
    assert len(str(refused.value)) < 300
    # The leaf a path goes on past is named as the tree names it, still short.
    named = MembersNode(K[5], (Member("y" * 128, _leaf(K[0])),))
    with pytest.raises(NodeNotFound, match="is a leaf") as refused:
        locate(named, "y" * 128 + "/x")
    assert "y" * 128 not in str(refused.value)
    # A route caps a new member's name at a name's most; within it, the name is
    # still quoted short.
    with pytest.raises(NodeRefused, match=r"does not end in \[n\]") as refused:
        member_name("y" * 120 + "[3]")
    assert "y" * 120 not in str(refused.value)


# ---- changes -----------------------------------------------------------------


def test_a_move_unkeys_the_member_s_parents_and_keeps_every_other_key():
    moved = placed(_tree(), "axle/hub", at=AWAY)

    axle = moved.members[1].node
    assert (moved.key, axle.key) == (None, None)
    assert axle.members[2].pose == AWAY
    # The hub itself is not changed: it is placed elsewhere.
    assert axle.members[2].node.key == K[2]
    assert moved.members[0].node.key == K[0]
    assert [m.node.key for m in axle.members[:2]] == [K[1], K[1]]


def test_a_move_takes_a_pose_only_as_a_pose():
    with pytest.raises(NodeRefused, match="pose"):
        placed(_tree(), "body", at=(0, 0, 0, 0, 0, 0, 0))
    with pytest.raises(NodeRefused, match="root"):
        placed(_tree(), "", at=AWAY)


def test_a_reparametrized_leaf_loses_its_key_with_its_parents_and_keeps_its_other_params():
    changed = reparametrized(_tree(), "axle/hub", {"w": 4.0})

    hub = changed.members[1].node.members[2].node
    assert (hub.key, hub.params) == (None, {"w": 4.0})
    assert changed.members[0].node.key == K[0]


def test_only_a_leaf_with_a_recipe_of_its_own_is_reparametrized():
    with pytest.raises(NodeConflict, match="made of members"):
        reparametrized(_tree(), "axle", {"w": 1.0})
    part = MembersNode(K[5], (Member("a", LeafNode(K[0], BOX, {"w": 3.0}, part=0)),))
    with pytest.raises(NodeConflict, match="one part of a script"):
        reparametrized(part, "a", {"w": 1.0})
    with pytest.raises(NodeRefused, match="no parameter named 'depth'"):
        reparametrized(_tree(), "body", {"depth": 1.0})


def test_members_are_added_under_a_new_name_and_removed_but_never_the_last():
    added = with_member(_tree(), "", Member("spare", _leaf(K[3]), AWAY))
    assert [m.name for m in added.members] == ["body", "axle", "spare"]
    with pytest.raises(NodeConflict, match="already named 'body'"):
        with_member(_tree(), "", Member("body", _leaf(K[3])))
    with pytest.raises(NodeConflict, match="leaf holds no members"):
        with_member(_tree(), "body", Member("x", _leaf(K[3])))

    removed = without_member(_tree(), "axle/hub")
    assert [m.name for m in removed.members[1].node.members] == ["wheel", "wheel"]
    lone = MembersNode(K[5], (Member("a", _leaf(K[0])),))
    with pytest.raises(NodeRefused, match="placing nothing"):
        without_member(lone, "a")


# ---- building and re-keying --------------------------------------------------


def test_a_tree_is_sent_with_each_node_under_a_label_of_its_own():
    # Nested members each label their own members: none may take another's label.
    inner = MembersNode(None, (Member("x", _leaf(None)), Member("y", _leaf(None, w=5.0))))
    middle = MembersNode(None, (Member("inner", inner), Member("z", _leaf(None, w=6.0))))
    tree = MembersNode(None, (Member("middle", middle), Member("last", _leaf(None, w=7.0))))

    sent = to_closure(tree)
    items, root = sent.items, sent.root
    resolved = resolve(items, root, lambda r, p, t: (f"{p['w']:064.0f}", "tc"))

    assert [(i["path"], i["name"]) for i in resolved.instances] == [
        (["middle", "inner"], "x"),
        (["middle", "inner"], "y"),
        (["middle"], "z"),
        ([], "last"),
    ]
    assert len(list(leaf_places(tree))) == len(resolved.instances)


def test_one_part_of_a_script_is_sent_by_its_key_and_a_leaf_with_a_recipe_as_it():
    tree = MembersNode(
        None, (Member("a", LeafNode(K[0], BOX, {"w": 3.0}, part=1)), Member("b", _leaf(K[1])))
    )

    sent = to_closure(tree)
    items, root = sent.items, sent.root

    sent = [items[p.ref] for p in items[root].placements]
    assert sent[0] == Stored(K[0])
    assert isinstance(sent[1], Leaf) and sent[1].params == {"w": 3.0}
    with pytest.raises(NodeConflict):
        to_closure(MembersNode(None, (Member("a", LeafNode(K[0], None)),)))


def test_an_unchanged_tree_read_from_a_build_re_keys_to_the_root_the_build_recorded():
    # The documents written here are the ones a build of several parts records:
    # read back unchanged, a tree must key to the root it was read from.
    location = [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    parts = [
        {"name": "a", "path": [], "group_ids": [], "color": None, "solid": 0, "location": location},
        {
            "name": "b",
            "path": ["g"],
            "group_ids": [1],
            "color": [1.0, 0.0, 0.0, 1.0],
            "solid": 1,
            "location": location,
        },
    ]
    built = build_nodes(parts, [K[0], K[1]])
    docs = {node.key: node.document for node in built.nodes}

    def read(key):
        if key not in docs:
            return LeafNode(key, BOX, {"w": 3.0})
        # Unkeyed, as a tree changed throughout is: every document is written again.
        return MembersNode(
            None,
            tuple(
                Member(
                    m["name"],
                    read(m["key"]),
                    tuple(m["pose"]),
                    None if m.get("color") is None else tuple(m["color"]),
                )
                for m in docs[key]["members"]
            ),
        )

    tree = read(built.root)
    again = rekeyed(tree, {})

    assert again.key == built.root
    assert dict(again.documents) == docs
    assert set(again.rows) == {(r.parent, r.name, r.child, r.pose) for r in built.rows}
    assert set(again.leaves) == {K[0], K[1]}


def test_re_keying_takes_each_built_leaf_s_key_by_its_place():
    changed = reparametrized(_tree(), "body", {"w": 9.0})

    keyed = rekeyed(changed, {(0,): K[6]})

    assert keyed.root.members[0].node.key == K[6]
    # The axle is not under the body: it keeps the key it was read with.
    assert keyed.root.members[1].node.key == K[4]
    assert keyed.key not in (None, K[5])
    with pytest.raises(NodeConflict, match="not built"):
        rekeyed(changed, {})


# ---- a stored leaf in a closure ----------------------------------------------


def test_a_stored_leaf_is_sent_by_its_key_and_one_named_by_no_key_is_refused():
    items = {"root": Members((closure.Placement("a", "s"),)), "s": Stored(K[0])}

    resolved = resolve(items, "root", lambda *a: pytest.fail("a stored leaf was keyed"))

    assert [(leaf.key, leaf.stored) for leaf in resolved.leaves] == [(K[0], True)]
    with pytest.raises(ClosureRefused, match="named by no key"):
        resolve({"root": Stored("../elsewhere")}, "root", lambda *a: None)


def test_a_stored_leaf_the_store_does_not_hold_fails_the_closure_with_nothing_sent(
    tmp_path, monkeypatch
):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(store.init())
    cfg = Settings(worker_url="http://w.invalid", data_dir=tmp_path / "data")

    class Empty:
        def key_of(self, *a, **k):
            pytest.fail("a stored leaf was keyed")

        def held(self, key, cap):
            return None

    monkeypatch.setattr(closure, "run_items", lambda *a, **k: pytest.fail("the closure was sent"))
    items = {"root": Members((closure.Placement("a", "s"),)), "s": Stored(K[0])}

    result = asyncio.run(
        build_closure(
            items, "root", store=store, solids=Empty(), export_dir=str(tmp_path), config=cfg
        )
    )

    assert not result.ok
    assert f"no longer holds the leaf {K[0]}" in result.error


# ---- members of one name, and names a path cannot spell ----------------------


def test_members_of_one_name_are_built_apart_and_listed_as_they_were_built():
    tree = placed(_tree(), "body", at=AWAY)

    sent = to_closure(tree)
    items, root = sent.items, sent.root
    resolved = resolve(items, root, lambda r, p, t: (f"{p['w']:064.0f}", "tc"))

    assert [(i["path"], i["name"]) for i in resolved.instances] == [
        ([], "body"),
        (["axle"], "wheel[0]"),
        (["axle"], "wheel[1]"),
        (["axle"], "hub"),
    ]
    assert part_names(tree) == [
        ("body", []),
        ("wheel[0]", ["axle"]),
        ("wheel[1]", ["axle"]),
        ("hub", ["axle"]),
    ]


def test_members_of_one_name_that_would_be_built_as_another_member_is_named_conflict():
    clash = MembersNode(
        None,
        (
            Member("c", _leaf(K[0])),
            Member("c", _leaf(K[1])),
            Member("c[0]", _leaf(K[2])),
        ),
    )

    with pytest.raises(NodeConflict, match="cannot be built apart"):
        to_closure(clash)


def test_a_build_s_refusal_names_the_node_by_its_path():
    bad = with_member(_tree(), "axle", Member("tyre", LeafNode(None, BOX, {"depth": 1.0})))

    sent = to_closure(bad)
    items, root = sent.items, sent.root

    with pytest.raises(ClosureRefused) as refused:
        resolve(items, root, lambda r, p, t: ("0" * 64, "tc"))
    assert "'axle/tyre'" in sent.told(str(refused.value))


def test_a_member_is_reached_by_its_place_whatever_it_is_named():
    stored = MembersNode(K[5], (Member("a/b", _leaf(K[0])), Member("c[0]", _leaf(K[1]))))

    assert locate(stored, "[0]") == (0,)
    assert locate(stored, "c[0]") == (1,)
    with pytest.raises(NodeNotFound, match="holds 2"):
        locate(stored, "[2]")


def test_a_new_member_is_named_as_a_path_can_spell_it():
    for bad in ("a/b", "wheel[0]", "[1]", " spaced", ""):
        with pytest.raises(NodeRefused):
            member_name(bad)
        with pytest.raises(NodeRefused):
            with_member(_tree(), "", Member(bad, _leaf(K[3])))
    assert member_name("wheel 2") == "wheel 2"


# ---- changes that change nothing ---------------------------------------------


def test_a_placement_change_that_names_nothing_to_change_is_refused():
    with pytest.raises(NodeRefused, match="nothing to change"):
        placed(_tree(), "body")
    with pytest.raises(NodeRefused, match="not both"):
        placed(_tree(), "body", color=(1, 0, 0, 1), uncolored=True)


def test_a_tree_changed_back_to_itself_is_the_same_tree_whatever_its_keys():
    tree = _tree()

    assert same_tree(placed(tree, "body", at=tree.members[0].pose), tree)
    assert not same_tree(placed(tree, "body", at=AWAY), tree)
    assert not same_tree(reparametrized(tree, "body", {"w": 4.0}), tree)


def test_nodes_are_built_under_labels_no_member_s_name_can_spell():
    # A member named "a/b", and a member "b" of a member "a": by names alone,
    # one path. A member named "root", as the root is labelled.
    tree = MembersNode(
        None,
        (
            Member("a/b", _leaf(K[0], w=1.0)),
            Member("a", MembersNode(None, (Member("b", _leaf(K[1], w=2.0)),))),
            Member("root", _leaf(K[2], w=3.0)),
        ),
    )

    sent = to_closure(tree)
    resolved = resolve(sent.items, sent.root, lambda r, p, t: (f"{p['w']:064.0f}", "tc"))

    assert [i["solid"] for i in resolved.instances] == [f"{w:064.0f}" for w in (1.0, 2.0, 3.0)]


def test_a_refusal_quotes_an_unknown_param_s_name_cut_short():
    with pytest.raises(NodeRefused) as refused:
        reparametrized(_tree(), "body", {"x" * 200: 1.0})

    assert "x" * 40 + "..." in str(refused.value)
    assert "x" * 41 not in str(refused.value)


# ---- seams -------------------------------------------------------------------

PLATE = "from build123d import Box\nparams = {'w': 300.0}\nresult = Box(params['w'], 100, 10)\n"
SEAM = {"origin": (0.0, 0.0, 0.0), "normal": (1.0, 0.0, 0.0), "insert_along": (0, 0, 1)}


def test_a_seam_makes_the_leaf_two_members_each_a_recipe_of_its_own():
    tree = _tree()

    made = split(tree, "body", clearance=0.2, **SEAM)

    body = made.members[0]
    assert (body.name, body.pose, body.node.key, made.key) == ("body", HERE, None, None)
    assert [m.name for m in body.node.members] == ["behind", "ahead"]
    assert all(m.pose == HERE and m.color is None for m in body.node.members)
    behind, ahead = (m.node for m in body.node.members)
    assert (behind.key, behind.params, behind.types) == (None, {"w": 3.0}, {"w": "float"})
    assert behind.recipe.startswith(BOX) and ahead.recipe.startswith(BOX)
    assert "keep='behind'" in behind.recipe and "keep='ahead'" in ahead.recipe
    assert helpers_called(behind.recipe) == frozenset({"split_and_join"})
    # The axle was not touched, so it keeps its key.
    assert made.members[1] == tree.members[1]


def test_a_root_leaf_split_becomes_a_members_root():
    made = split(LeafNode(K[0], PLATE, {"w": 300.0}), "", clearance=0.2, **SEAM)

    assert isinstance(made, MembersNode)
    assert [m.name for m in made.members] == ["behind", "ahead"]


@pytest.mark.build123d
def test_each_half_s_recipe_builds_the_half_split_and_join_gives():
    from build123d import Axis, Plane

    from cadless.joinery import split_and_join
    from cadless.script_runtime import run_script

    made = split(LeafNode(None, PLATE, {"w": 300.0}), "", clearance=0.2, **SEAM)
    whole = run_script(PLATE, "<plate>")["result"]
    pair = split_and_join(whole, Plane(origin=(0, 0, 0), z_dir=(1, 0, 0)), Axis.Z, 0.2)

    for member, expected in zip(made.members, pair, strict=True):
        built = run_script(member.node.recipe, "<half>")["result"]
        assert built.volume == pytest.approx(expected.volume, rel=1e-9)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"insert_along": (1, 1, 0)}, "one of the six axis directions"),
        ({"insert_along": "Z"}, "one of the six axis directions"),
        ({"normal": (0.0, 0.0, 0.0)}, "the seam's normal"),
        ({"origin": (0.0, float("nan"), 0.0)}, "three finite numbers"),
        ({"clearance": float("inf")}, "clearance"),
        ({"origin": (10**400, 0.0, 0.0)}, "three finite numbers"),
        ({"clearance": 10**400}, "clearance"),
    ],
)
def test_a_seam_that_cannot_be_written_is_refused(change, said):
    given = {**SEAM, "clearance": 0.2, **change}

    with pytest.raises(NodeRefused, match=said):
        split(_tree(), "body", **given)


def test_only_a_leaf_with_a_recipe_of_its_own_is_split():
    part = MembersNode(None, (Member("one", LeafNode(K[0], None, part=0)),))

    with pytest.raises(NodeConflict, match="made of members"):
        split(_tree(), "axle", clearance=0.2, **SEAM)
    with pytest.raises(NodeConflict, match="one part of a script"):
        split(part, "one", clearance=0.2, **SEAM)


# ---- assembly steps, kept with the version ------------------------------------


def _stepped():
    """root: a, b, each a keyed leaf, put on as b then a."""
    tree = MembersNode(
        None,
        (
            Member("a", LeafNode(K[0], BOX, {"w": 3.0})),
            Member("b", LeafNode(K[1], BOX, {"w": 3.0})),
        ),
    )
    return with_steps(tree, "", (Step("Set b down", (1,)), Step("Put a on b", (0, 1))))


async def _written(store, tree, *, leaves=K[:2]):
    await store.init()
    for key in leaves:
        await store.record_solid_node(key, doc={"kind": "solid"}, recipe=BOX, params={}, blobs=[])
    project = await store.create_project("stepped")
    return await store.add_version(project.id, "p", None, True, tree=rekeyed(tree, {}))


def test_a_tree_with_steps_is_written_and_read_back_with_them(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def write_and_read():
        version = await _written(store, _stepped())
        return await store.version_tree(version.id)

    read = asyncio.run(write_and_read())

    assert read.steps == (Step("Set b down", (1,)), Step("Put a on b", (0, 1)))
    assert [s["members"] for s in described(read)["steps"]] == [["b"], ["a", "b"]]


def test_a_copy_of_a_version_keeps_its_trees_steps(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    async def branched():
        version = await _written(store, _stepped())
        branch = await store.branch_project(version.id)
        seed = (await store.list_versions(branch.id))[0]
        return await store.version_tree(seed.id)

    assert asyncio.run(branched()).steps == _stepped().steps


def test_a_tree_with_steps_keys_as_the_same_tree_without_them():
    plain = rekeyed(replace(_stepped(), steps=()), {})
    stepped = rekeyed(_stepped(), {})

    assert stepped.key == plain.key
    assert stepped.documents == plain.documents


def test_steps_tell_two_trees_apart_unless_asked_not_to():
    plain = replace(_stepped(), steps=())

    assert not same_tree(_stepped(), plain)
    assert same_tree(_stepped(), plain, steps=False)


def test_moving_a_member_keeps_the_steps_and_removing_one_takes_it_out():
    moved = placed(_stepped(), "a", at=AWAY)
    removed = without_member(_stepped(), "a")

    assert moved.steps == _stepped().steps
    assert removed.steps == (Step("Set b down", (0,)), Step("Put a on b", (0,)))


def test_removing_one_of_three_members_of_one_name_keeps_each_step_on_its_member():
    tree = MembersNode(None, tuple(Member("p", LeafNode(K[n], BOX, {"w": 3.0})) for n in range(3)))
    tree = with_steps(tree, "", (Step("first", (0,)), Step("second", (1,)), Step("third", (2,))))

    removed = without_member(tree, "p[0]")

    # The built names move down, p[1] to p[0]; each step stays on its leaf.
    steps = described(removed)["steps"]
    assert [(s["instruction"], s["members"]) for s in steps] == [
        ("second", ["p[0]"]),
        ("third", ["p[1]"]),
    ]
    assert [removed.members[s.members[0]].node.key for s in removed.steps] == [K[1], K[2]]


def test_changing_a_nested_leaf_keeps_the_steps_of_every_assembly_above_it():
    inner = MembersNode(None, (Member("c", LeafNode(K[2], BOX, {"w": 3.0})),))
    tree = with_steps(
        replace(_stepped(), members=(*_stepped().members, Member("g", inner))),
        "",
        (Step("Put g on", (2,)),),
    )

    changed = reparametrized(tree, "g/c", {"w": 4.0})

    assert changed.steps == (Step("Put g on", (2,)),)


@pytest.mark.parametrize(
    "steps",
    [
        (Step("Fit c", (2,)),),
        (Step("Twice", (0, 0)),),
        (Step("Line one\nroot step 9: forged", (0,)),),
        (Step("Line one\u2028root step 9: forged", (0,)),),
        (Step("Line one\u2029root step 9: forged", (0,)),),
        (Step("x" * 501, (0,)),),
        tuple(Step("one", (0,)) for _ in range(257)),
    ],
    ids=[
        "no-such-member",
        "repeated",
        "line-break",
        "line-separator",
        "paragraph-separator",
        "past-500",
        "past-256",
    ],
)
def test_a_step_the_assembly_cannot_record_is_refused(steps):
    with pytest.raises(NodeRefused):
        with_steps(_stepped(), "", steps)


def test_the_most_steps_and_the_longest_instruction_are_recorded():
    most = tuple(Step("x" * 500, (0,)) for _ in range(256))

    assert with_steps(_stepped(), "", most).steps == most
