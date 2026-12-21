"""The node tools' draft tree: an outline checked on envelopes, leaves written and checked one by one."""

import pytest

from cadless.node_tree import LeafNode, MembersNode, NodeConflict, NodeRefused, find
from cadless.node_turn import (
    OUTLINE_MOST,
    Draft,
    Generated,
    add_member,
    outline,
    outline_lines,
    place,
    remove_member,
    set_parameters,
    set_step,
    write_leaves,
)

PLATE = "from build123d import Box\nparams = {'w': 30.0}\nresult = Box(params['w'], 20, 4)\n"

FIXTURE = {
    "members": [
        {"name": "plate", "envelope": [30, 20, 4]},
        {
            "name": "clamp",
            "at": [5, 2, 4],
            "members": [
                {"name": "jaw", "envelope": [4, 2, 6]},
                {"name": "screw", "at": [3, 0, 0], "envelope": [2, 2, 8]},
            ],
        },
    ]
}


def _drafted() -> Draft:
    draft = Draft(loaded=True)
    outline(draft, FIXTURE)
    return draft


def _writes(*made: Generated):
    asked: list[list[tuple[str, str]]] = []

    def generate(leaves):
        asked.append(leaves)
        return list(made)

    return asked, generate


def test_an_outline_is_a_tree_of_unwritten_leaves_each_with_its_envelope():
    draft = _drafted()

    assert isinstance(draft.root, MembersNode)
    assert draft.unwritten() == ["plate", "clamp/jaw", "clamp/screw"]
    assert draft.envelopes["clamp/screw"] == (2.0, 2.0, 8.0)
    assert find(draft.root, "clamp").members[1].pose[:3] == (3.0, 0.0, 0.0)
    assert not draft.complete()
    assert outline_lines(draft) == [
        "plate: leaf, envelope 30 x 20 x 4 mm, at (0, 0, 0), not written",
        "clamp: 2 members, at (5, 2, 4)",
        "clamp/jaw: leaf, envelope 4 x 2 x 6 mm, at (0, 0, 0), not written",
        "clamp/screw: leaf, envelope 2 x 2 x 8 mm, at (3, 0, 0), not written",
    ]


@pytest.mark.parametrize(
    ("tree", "said"),
    [
        ({"members": [{"name": "a", "envelope": [1, 0, 1]}]}, "three positive lengths"),
        ({"members": [{"name": "a"}]}, "three positive lengths"),
        ({"members": []}, "at least one"),
        (
            {
                "members": [
                    {"name": "a", "envelope": [1, 1, 1]},
                    {"name": "a", "envelope": [1, 1, 1]},
                ]
            },
            "named 'a'",
        ),
        ({"members": [{"name": "a/b", "envelope": [1, 1, 1]}]}, "'/'"),
    ],
)
def test_an_outline_that_cannot_be_checked_on_its_envelopes_is_refused(tree, said):
    with pytest.raises(NodeRefused, match=said):
        outline(Draft(loaded=True), tree)


def test_on_an_assembly_turn_an_envelope_past_the_printer_s_room_is_refused():
    with pytest.raises(NodeRefused, match="does not fit the printer's room"):
        outline(
            _drafted(),
            FIXTURE | {"members": [{"name": "deck", "envelope": [300, 20, 4]}]},
            room=(200, 200, 190),
        )
    # Turned a quarter on the bed, it fits.
    outline(
        Draft(loaded=True),
        {"members": [{"name": "rail", "envelope": [20, 180, 4]}]},
        room=(190, 20, 190),
    )


def test_sibling_envelopes_that_overlap_where_they_stand_are_noted():
    notes = outline(
        Draft(loaded=True),
        {
            "members": [
                {"name": "a", "envelope": [10, 10, 10]},
                {"name": "b", "at": [5, 0, 0], "envelope": [10, 10, 10]},
            ]
        },
    )

    assert notes == ["the envelopes of a and b overlap where they stand"]


def test_a_large_tree_is_outlined_one_sub_assembly_at_a_time():
    many = {"members": [{"name": f"p{i}", "envelope": [1, 1, 1]} for i in range(OUTLINE_MOST + 1)]}
    with pytest.raises(NodeRefused, match="one sub-assembly at a time"):
        outline(Draft(loaded=True), many)

    draft = Draft(loaded=True)
    outline(
        draft,
        {
            "members": [
                {"name": "left", "envelope": [1, 1, 1]},
                {"name": "right", "envelope": [1, 1, 1]},
            ]
        },
    )
    outline(
        draft,
        {"members": [{"name": f"p{i}", "envelope": [1, 1, 1]} for i in range(OUTLINE_MOST)]},
        under="left",
    )

    assert len(find(draft.root, "left").members) == OUTLINE_MOST
    assert "left" not in draft.envelopes and "left/p0" in draft.envelopes


def test_each_leaf_is_its_own_generation_and_one_past_its_envelope_is_reported_at_it():
    draft = _drafted()
    asked, generate = _writes(
        Generated(True, PLATE, {"w": 30.0}, (30.0, 20.0, 4.0)),
        Generated(True, PLATE, {"w": 30.0}, (30.0, 20.0, 4.0)),
    )

    said = write_leaves(
        draft,
        [{"path": "plate", "brief": "a plate"}, {"path": "clamp/jaw", "brief": "a jaw"}],
        generate,
    )

    assert said == {
        "plate": "written",
        "clamp/jaw": "misses its interface: built past its envelope: X 30 mm against 4, Y 20 mm against 2",
    }
    [leaves] = asked
    assert [path for path, _ in leaves] == ["plate", "clamp/jaw"]
    assert "within an envelope of 4 x 2 x 6 mm" in leaves[1][1]
    assert draft.unwritten() == ["clamp/screw"]
    assert "clamp/jaw: leaf, envelope 4 x 2 x 6 mm, at (0, 0, 0), misses:" in "\n".join(
        outline_lines(draft)
    )


def test_a_failed_generation_is_reported_at_its_leaf_and_leaves_it_unwritten():
    draft = _drafted()
    _asked, generate = _writes(Generated(False, error="execution: boom"))

    said = write_leaves(draft, [{"path": "clamp/screw", "brief": "a screw"}], generate)

    assert said == {"clamp/screw": "failed: execution: boom"}
    assert "clamp/screw" in draft.unwritten()


def test_only_a_leaf_is_written():
    with pytest.raises(NodeConflict, match="made of members"):
        write_leaves(_drafted(), [{"path": "clamp", "brief": "x"}], _writes()[1])


def test_members_are_added_and_removed_with_what_is_known_of_them():
    draft = _drafted()

    add_member(draft, "clamp", "nut", [0, 0, 8], [3, 3, 2])
    assert draft.envelopes["clamp/nut"] == (3.0, 3.0, 2.0)
    assert isinstance(find(draft.root, "clamp/nut"), LeafNode)

    remove_member(draft, "clamp")
    assert [p for p in draft.envelopes] == ["plate"]


def test_a_step_names_members_of_its_assembly():
    draft = _drafted()

    set_step(draft, "clamp", 1, "Fit the screw through the jaw", ["jaw", "screw"])

    assert "clamp step 1: Fit the screw through the jaw (jaw, screw)" in outline_lines(draft)
    with pytest.raises(NodeRefused, match="members are names"):
        set_step(draft, "clamp", 2, "Fit the nut", ["nut"])
    with pytest.raises(NodeRefused, match="index is from 1 to 2"):
        set_step(draft, "clamp", 3, "Later", ["jaw"])


def _measured(sides):
    measured = []

    def measure(recipe, params):
        measured.append((recipe, dict(params)))
        return Generated(True, recipe, params, sides)

    return measured, measure


def test_a_leaf_reparametrized_is_measured_again_and_a_miss_stays_until_it_fits():
    draft = _drafted()
    write_leaves(
        draft,
        [{"path": "plate", "brief": "a plate"}],
        _writes(Generated(True, PLATE, {"w": 30.0}, (60.0, 20.0, 4.0)))[1],
    )
    measured, still_wide = _measured((45.0, 20.0, 4.0))

    said = set_parameters(draft, "plate", {"w": 45.0}, still_wide)

    assert measured == [(PLATE, {"w": 45.0})]
    assert said.startswith("misses its interface: built past its envelope: X 45 mm")
    assert "plate" in draft.misses
    _measured_ok, fits = _measured((30.0, 20.0, 4.0))
    assert set_parameters(draft, "plate", {"w": 30.0}, fits) == "written"
    assert "plate" not in draft.misses


def test_a_fitting_leaf_reparametrized_past_its_envelope_is_reported():
    draft = _drafted()
    write_leaves(
        draft,
        [{"path": "plate", "brief": "a plate"}],
        _writes(Generated(True, PLATE, {"w": 30.0}, (30.0, 20.0, 4.0)))[1],
    )

    said = set_parameters(draft, "plate", {"w": 80.0}, _measured((80.0, 20.0, 4.0))[1])

    assert said.startswith("misses its interface")
    assert find(draft.root, "plate").params == {"w": 80.0}


def test_a_leaf_named_by_its_place_is_known_by_its_one_path():
    draft = _drafted()

    said = write_leaves(
        draft,
        [{"path": "[1]/[0]", "brief": "a jaw"}],
        _writes(Generated(True, PLATE, {"w": 30.0}, (30.0, 20.0, 4.0)))[1],
    )

    assert list(said) == ["clamp/jaw"]
    assert "clamp/jaw" in draft.misses


def test_a_number_too_large_for_a_float_is_refused_as_any_unreadable_one():
    from cadless.node_tree import NodeRefused

    draft = _drafted()

    with pytest.raises(NodeRefused, match="three positive lengths"):
        add_member(draft, "clamp", "pin", None, [10**400, 1, 1])
    with pytest.raises(NodeRefused):
        place(draft, "plate", [10**400, 0, 0])


def test_each_leaf_a_call_generates_is_charged_to_the_turn(monkeypatch):
    from cadless import node_turn
    from cadless.node_tree import NodeRefused

    monkeypatch.setattr(node_turn, "NODE_CALLS_MOST", 3)
    draft = _drafted()
    draft.calls = 1
    asked, generate = _writes(*[Generated(True, PLATE, {"w": 30.0}, (30.0, 20.0, 4.0))] * 3)

    with pytest.raises(NodeRefused, match="at most 3 node tools in a turn"):
        write_leaves(
            draft,
            [
                {"path": "plate", "brief": "a plate"},
                {"path": "clamp/jaw", "brief": "a jaw"},
                {"path": "clamp/screw", "brief": "a screw"},
            ],
            generate,
        )

    assert asked == [] and draft.calls == 1
    one = _writes(Generated(True, PLATE, {"w": 30.0}, (30.0, 20.0, 4.0)))[1]
    write_leaves(draft, [{"path": "plate", "brief": "a plate"}], one)
    assert draft.calls == 2
