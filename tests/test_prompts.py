"""Prompt assembly + code extraction tests. No Bedrock."""

import pytest

from cadless.config import settings
from cadless.llm.providers import StreamChunk
from cadless.llm.types import StopReason, StreamEvent
from cadless.printer_profile import AssemblySpec, BuildVolume
from cadless.prompts import (
    _OPEN_SIDES,
    REFERENCE_IMAGE_INSTRUCTION,
    CodeGenerator,
    CutOffScript,
    PatchFailed,
    _assembly_edit_rules,
    _assembly_rules,
    _patch_instruction,
    build_refinement_message,
    build_repair_message,
    build_user_message,
    extract_code,
    extract_code_and_params,
    refine_diff_ratio,
)
from cadless.script_patch import parse_blocks
from cadless.server_paths import TOLD_MOST


def test_extract_fenced_python():
    text = "Here you go:\n```python\nfrom build123d import *\nresult = Box(1,1,1)\n```\nDone"
    code = extract_code(text)
    assert code.startswith("from build123d import *")
    assert "Box(1,1,1)" in code
    assert "Here you go" not in code


def test_extract_plain_unfenced():
    text = "Response: from build123d import *\nresult = Box(2,2,2)"
    code = extract_code(text)
    assert code.startswith("from build123d import *")
    assert "Response:" not in code


def test_extract_strips_an_opening_fence_that_never_closes():
    # A reply cut off mid-script still opened with a fence; what follows it is
    # the code, not a syntax error on line 1.
    text = "```python\nfrom build123d import *\nresult = Box(1,1,1) - Box("
    code = extract_code(text)
    assert code.startswith("from build123d import *")
    assert "```" not in code


def test_extract_leaves_a_fence_inside_the_script_alone():
    # Only a fence on a line of its own opens a block; one quoted inside the
    # script is part of the script.
    text = 'from build123d import *\nlabel = "```"\nresult = Box(1,1,1)\n'
    assert extract_code(text) == text


def test_extract_first_block_only():
    text = "```python\nresult = 1\n```\nand\n```python\nresult = 2\n```"
    assert "result = 1" in extract_code(text)
    assert "result = 2" not in extract_code(text)


def test_extract_code_and_params_pulls_both():
    text = (
        "```python\nfrom build123d import *\n\n"
        'params = {"length": 40, "width": 20}\n'
        'result = Box(params["length"], params["width"], 5)\n```'
    )
    code, params = extract_code_and_params(text)
    assert "Box(params" in code
    assert params == {"length": 40, "width": 20}


def test_extract_code_and_params_empty_when_no_block():
    code, params = extract_code_and_params("```python\nresult = Box(1, 1, 1)\n```")
    assert "Box(1, 1, 1)" in code
    assert params == {}


def test_build_user_message_has_fewshot_and_intent():
    msg = build_user_message("A 5 mm cube")
    assert "Request: A 5 mm cube" in msg
    assert "build123d" in msg  # few-shot present


def test_build_repair_message_includes_error_and_prev_code():
    msg = build_repair_message("a cube", "result = Box(", "SyntaxError: unexpected EOF")
    assert "SyntaxError" in msg
    assert "result = Box(" in msg
    assert "result" in msg


def test_build_repair_message_with_structured_context_is_line_anchored():
    from cadless.worker import RepairContext

    ctx = RepairContext(
        error_type="StdFail_NotDone",
        message="BRep_API: command not done",
        offending_line="result = Cylinder(5, 10) - Box(20, 20, 20)",
        last_traceback=(
            "Traceback (most recent call last):\n"
            '  File "<generated>", line 3, in <module>\n'
            "    result = Cylinder(5, 10) - Box(20, 20, 20)\n"
            "StdFail_NotDone: BRep_API: command not done"
        ),
    )
    msg = build_repair_message("a part", "from build123d import *\n", "ignored", context=ctx)
    # The structured fields make the prompt line-anchored.
    assert "StdFail_NotDone" in msg
    assert "BRep_API: command not done" in msg
    assert "result = Cylinder(5, 10) - Box(20, 20, 20)" in msg
    assert "Traceback (most recent call last)" in msg


def test_build_repair_message_names_no_server_directory_in_its_traceback():
    """What the model is shown it can write into what a person reads; the
    script's own frames, which a repair is made from, name none."""
    from cadless.worker import RepairContext

    ctx = RepairContext(
        error_type="PermissionError",
        message="[Errno 13] Permission denied: '/srv/data/stage/model.step'",
        offending_line="result = f()",
        last_traceback=(
            "Traceback (most recent call last):\n"
            '  File "/srv/cadless/_worker_child.py", line 158, in main\n'
            '  File "<generated>", line 3, in <module>\n'
            "ValueError: bad"
        ),
    )

    msg = build_repair_message("a part", "result = f()\n", "ignored", context=ctx)

    assert '  File "_worker_child.py", line 158, in main' in msg
    assert '  File "<generated>", line 3, in <module>' in msg
    assert "Permission denied: 'model.step'" in msg
    assert "/srv/" not in msg


def test_build_repair_message_tells_a_failure_of_any_length_within_a_bound():
    """What a script raises is as long as it chose, and every repair prompt that
    carries it is paid for."""
    from cadless.worker import RepairContext

    ctx = RepairContext(
        error_type="ValueError",
        message=" /a" * 10_000,
        offending_line=None,
        last_traceback="Traceback (most recent call last):\n" + "  frame\n" * 10_000,
    )

    failure = build_repair_message("a part", "result = f()\n", "ignored", context=ctx)

    assert len(failure) < 2 * TOLD_MOST + 2000


class _FakeProvider:
    """Records the last ``stream_turn`` call and replays a canned reply.

    Mirrors the streaming half of the :class:`ChatProvider` protocol so
    ``CodeGenerator`` can be unit-tested without Bedrock. ``stop_reason`` is
    what the reply ends on; a cut-off reply ends on ``max_tokens``.
    """

    def __init__(self, reply, stop_reason=StopReason.END_TURN):
        self.reply = reply
        self.stop_reason = stop_reason
        self.last = None
        self.last_params = None
        self.calls = 0

    def stream_turn(self, *, model, system, messages, tools, params):
        self.calls += 1
        user = "".join(b.text or "" for b in messages[-1].content if b.text)
        self.last = (system, user, model)
        self.last_params = params
        self.last_temperature = params.temperature
        yield StreamChunk(StreamEvent.TURN_START)
        yield StreamChunk(StreamEvent.TEXT_DELTA, {"text": self.reply})
        yield StreamChunk(StreamEvent.TURN_DELTA, {"stop_reason": self.stop_reason})
        yield StreamChunk(StreamEvent.TURN_STOP)

    def capabilities(self, model):
        from cadless.llm.types import Capabilities

        return Capabilities(supports_images=True)


def test_generator_generate_extracts_code():
    fake = _FakeProvider("```python\nfrom build123d import *\nresult = Box(3,3,3)\n```")
    gen = CodeGenerator(provider=fake)
    code = gen.generate("a 3mm cube")
    assert "Box(3,3,3)" in code
    assert "Request: a 3mm cube" in fake.last[1]


def test_generator_routes_through_provider_stream_turn():
    """CodeGenerator must call the injected provider's stream_turn() (the seam)."""
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake, model="haiku-4-5")
    gen.generate("a cube")
    assert fake.calls == 1
    system, _user, model = fake.last
    assert system  # SYSTEM_PROMPT forwarded
    assert model == "haiku-4-5"  # the injected slug, not the configured default


def test_an_assembly_turn_tells_the_model_which_printer_it_is_building_for():
    """The measurements have to reach the model. "Make it fit your printer" is
    not something a generator can act on."""
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.generate("a bookshelf", assembly=spec)

    user = fake.last[1]
    assert "210 x 200 x 195 mm" in user
    assert "0.35 mm of clearance" in user
    assert "split_and_join(part, plane, insert_along, clearance=0.35)" in user
    # The request itself survives the prefix.
    assert "Request: a bookshelf" in user


def test_the_brief_makes_every_seam_with_split_and_join():
    # Written by hand, joints failed the same few ways however the brief described
    # them; the helper builds them from the cut.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "Make every seam with split_and_join(part, plane, insert_along, clearance=0.2)" in brief
    # A seam's own: a snap fit or a socket for another part is still written by hand.
    assert "Never write a seam's dovetail, tab or socket yourself" in brief


def test_the_brief_says_the_helper_needs_no_import():
    # An import of it is refused by the validator; the script is handed it instead.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "call it without importing anything" in brief


def test_the_brief_says_which_axis_a_seam_comes_apart_along():
    # A joint swept across the axis a snap fit on the same part lifts along
    # leaves no order to assemble in.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "insert_along is the axis the whole part goes into the assembly along" in brief
    assert "the same axis as every other fit that holds that part" in brief


def test_the_brief_says_the_halves_come_together_along_the_way_the_part_goes_in():
    # Read as the way the two halves alone are pushed together, it was given the
    # cut plane's normal for a shell that snaps down onto a chassis: pegs across a
    # seam whose part goes in along another axis, and no order to assemble in.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "the two halves come together along it as well" in brief
    assert "Axis.Z for a part that sits or snaps down onto another" in brief


def test_the_brief_takes_the_normal_only_where_the_part_goes_in_along_it():
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert (
        "It is the plane's normal only when that is how the part goes in: a rod, an axle "
        "or a bar cut across its length, or a part cut through its height that sits "
        "down onto the piece below, joined by pegs"
    ) in brief


def test_the_brief_refuses_a_seam_made_any_other_way():
    # A plain cut passes every check there is, since nothing measures the joint.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "A seam made any other way -- a plain cut, a flat butt face" in brief


def test_the_brief_hands_the_helper_one_fused_solid():
    # A body with a spoiler or a pedestal built to stand just off it unions into
    # several solids, and the helper refuses every one of them.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "Hand it one solid: overlap the pieces a part is built from" in brief


def test_the_edit_rules_hand_the_helper_one_fused_solid():
    rules = " ".join(_assembly_edit_rules(_SPEC).split())
    assert "handing it one solid, the part's pieces overlapping" in rules


def test_the_brief_says_what_to_change_when_the_helper_refuses():
    brief = " ".join(_assembly_rules(_SPEC).split())
    # Only its own refusal: a failure inside the kernel says nothing of the kind.
    assert "If split_and_join refuses with a JoineryError, its message says what to change" in brief


def test_the_brief_puts_each_seam_where_each_side_stays_one_piece():
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "on a plane where each side stays one piece" in brief


def test_the_brief_keeps_the_clearance_on_every_other_fit():
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "Any other fit between separate parts keeps 0.2 mm of clearance" in brief


def test_the_brief_cuts_every_part_longer_than_the_room():
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "a rod or a rail longer than the room is cut as well, never shortened" in brief


@pytest.mark.parametrize("rules", [_assembly_rules, _assembly_edit_rules])
def test_both_briefs_give_each_part_the_room_the_fit_check_holds_it_to(rules):
    """The bed less the skirt's room, and no taller than its last layer allows:
    told only the bed, a part is built to it and refused by the check and the plate."""
    brief = " ".join(rules(_SPEC).split())
    assert "within 196.8 x 186.8 x 194.9 mm on its own" in brief


def test_the_brief_asks_for_a_script_short_enough_to_finish():
    # A split rewrites the whole script, the longest reply a round writes, and
    # one cut off at the output limit fails whole.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "no decorative comment lines, no docstrings" in brief


def test_the_edit_rules_make_a_new_seam_with_split_and_join():
    rules = " ".join(_assembly_edit_rules(_SPEC).split())
    assert "make that seam with split_and_join(part, plane, insert_along, clearance=0.2)" in rules
    assert "insert_along being the axis the whole part goes into the assembly along" in rules
    assert "(the plane's normal only when that is how the part goes in" in rules
    assert "never write the seam's dovetail, tab or socket yourself" in rules


def test_the_edit_rules_keep_the_clearance_on_every_fit_but_a_seam():
    # The helper's seam faces meet with no gap; every other fit keeps one.
    rules = " ".join(_assembly_edit_rules(_SPEC).split())
    assert (
        "any fit between separate parts other than a seam split_and_join made must keep "
        "0.2 mm of clearance"
    ) in rules


def test_the_brief_says_which_axes_to_cut_along_and_not_to_shrink():
    """A brief that only said "fits" was met with a split along the width alone,
    the depth and the height left whole, and a shrink when the parts were refused.
    The rule has to be arithmetic on every axis, and the example in this
    printer's own numbers."""
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.generate("a bookshelf", assembly=spec)

    user = fake.last[1]
    assert "every axis" in user
    assert "246 mm wide and 487.5 mm tall" in user
    assert "2 along its width and 3 along its height" in user
    assert "never shrink" in user.lower()


def test_the_brief_s_worked_example_counts_pieces_as_the_check_does():
    # On a short bed the joint's reach is a large share of a piece, so a panel the
    # ratio alone cuts in 3 along its height needs 4 -- the count the size refusal
    # would then give.
    spec = AssemblySpec(volume=BuildVolume(width=27.2, depth=27.2, height=40.0), clearance_mm=0.2)
    brief = " ".join(_assembly_rules(spec).split())
    assert (
        "17.5 mm wide and 100 mm tall is cut into 2 along its width and 4 along its height" in brief
    )


def test_the_brief_counts_each_seam_s_joint_in_the_piece_that_carries_it():
    # Sized by the cut alone, a part cut in the middle leaves the half carrying the
    # tabs over the bed by the joint's reach.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "the half behind a seam's plane carries split_and_join's tabs or pegs" in brief
    assert "stand up to 12 mm past the cut" in brief
    assert "6 mm off-centre, toward the half behind it" in brief


@pytest.mark.parametrize(("clearance", "band", "spot"), [(0.2, "7.1", "5.5"), (0.5, "7.9", "6.1")])
def test_the_brief_states_the_solid_band_a_dovetail_needs_at_its_clearance(clearance, band, spot):
    # A shell cut through walls thinner than a joint's band leaves no axis a place.
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=clearance
    )
    brief = " ".join(_assembly_rules(spec).split())
    assert f"a band of the cut face at least {band} mm wide" in brief
    assert f"in a wall at least {band} mm thick running along insert_along" in brief
    assert f"for a peg, a solid spot at least {spot} mm across" in brief


def test_the_brief_keeps_a_hollow_part_s_top_or_floor_whole_across_a_seam():
    # A shell's own cavity box cut away the top that would have held the joint.
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert (
        "open on one side, in the top or floor opposite the opening where a line along "
        "insert_along crosses it through its thickness and nothing else, at least 3 mm"
    ) in brief
    assert "closed on every side, it gives it in its walls only" in brief


def test_the_edit_rules_count_the_joint_where_a_seam_is_made():
    rules = " ".join(_assembly_edit_rules(_SPEC).split())
    assert "the half behind its plane carries the tabs or pegs" in rules
    assert "12 mm past the cut" in rules


def test_an_edit_on_an_assembly_is_told_all_three_axes_and_not_to_shrink():
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )
    rules = _assembly_edit_rules(spec)
    assert "all three axes at once" in rules
    assert "never shrink" in rules.lower()


def test_a_turn_that_did_not_ask_for_an_assembly_is_unchanged_to_the_byte():
    """The whole guarantee of the option being off. An unconditional prefix, or a
    spec that leaked in from somewhere, is caught here rather than by a reader
    noticing their prompts grew."""
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)

    gen.generate("a bookshelf")

    assert fake.last[1] == build_user_message("a bookshelf")


def test_a_repair_round_on_an_assembly_turn_does_not_ask_for_one_solid():
    """Repair is the third way into the model, and the one that lands hardest: it
    fires on the turn whose request was hardest to get right in the first place.
    Closing with "assigns the final solid to `result`" there would instruct the
    model to undo the very thing that turn asked for, and nothing downstream
    would notice -- one fused solid is a perfectly ordinary result.
    """
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )

    message = build_repair_message("a shelf", "result = 1", "boom", None, spec)

    assert "Compound of separate solids" in message
    assert "final solid" not in message


def test_a_repair_round_on_an_ordinary_turn_asks_for_a_solid_or_placed_parts():
    message = build_repair_message("a shelf", "result = 1", "boom")

    assert "final solid" not in message
    assert "one solid, or a `Compound(children=[...])`" in message
    assert "given a label" in message


def test_a_refine_round_on_an_assembly_turn_does_not_ask_for_one_solid():
    """The trap the repair round above closes, one door along. An edit whose
    closing line says "the final solid" is an instruction to fuse the assembly the
    turn asked to edit, and it would be the only sentence in that message with an
    opinion on the matter."""
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2
    )

    message = build_refinement_message("make it taller", "result = 1", spec)

    assert "Compound of separate solids" in message
    assert "final solid" not in message


def test_a_refine_round_on_an_ordinary_turn_asks_for_a_solid_or_placed_parts():
    message = build_refinement_message("make it taller", "result = 1")

    assert "final solid" not in message
    assert "one solid, or a `Compound(children=[...])`" in message


def test_a_repair_round_on_an_assembly_turn_is_told_which_printer_it_is_for():
    """Asking for a Compound is not enough on its own. A repair told to produce
    separate solids but not how big the bed is has nothing to size the parts
    against, and one solid at the full requested size satisfies every word it can
    see. The requirements are framed around the message by the caller, so this
    asks the generator rather than the builder.
    """
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.repair("a shelf", "result = 1", "boom", assembly=spec)

    user = fake.last[1]
    assert "210 x 200 x 195 mm" in user
    assert "0.35 mm of clearance" in user


def test_a_refine_round_on_an_assembly_turn_is_told_which_printer_it_is_for():
    """The same requirement one door along. An edit to an assembly is still an
    assembly, so the rules that shaped it have to survive the edit."""
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.refine("make it taller", "result = Box(5,5,5)", assembly=spec)

    user = fake.last[1]
    assert "210 x 200 x 195 mm" in user
    assert "0.35 mm of clearance" in user


def test_a_refine_round_is_not_asked_to_choose_the_split():
    """The other half of the same message. An edit acts on a model whose split
    already exists, so the design brief -- how few parts, where the seams go, how
    they interlock, which way they print -- argues directly with this builder's own
    "EDIT in place, not redesign", and it is the half an edit must not receive.

    The first two assertions are what stop this passing vacuously: dropping the
    spec from the edit path entirely would satisfy every absence below, and that is
    the regression this whole change is undoing. The whole-block assertion is the
    one that cannot drift -- rewording the rules moves it too, whereas the two
    literal clauses would quietly stop matching anything and pass.
    """
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.refine("make it taller", "result = Box(5,5,5)", assembly=spec)

    user = fake.last[1]
    assert "210 x 200 x 195 mm" in user
    assert "0.35 mm of clearance" in user
    assert _assembly_rules(spec) not in user
    assert "FEWEST parts" not in user
    assert "where a cut does least harm" not in user


def test_a_repair_that_may_not_resplit_is_not_asked_to_choose_the_split():
    """The same half of the same message, one round further in. A repair beneath
    an edit is still that edit -- it fixes what the edit produced -- so framing it
    with the design brief puts the very clauses the edit prompt was cleared of
    back above a request to fix a fault.

    Pinned exactly like the refine case above, and for the same reasons: the two
    presence assertions stop it passing vacuously, since dropping the spec from
    this path entirely would satisfy every absence beneath them, and the
    whole-block assertion is the one that survives a rewording of the rules.

    The last assertion is a different subject that belongs on this composition
    rather than beside it: :func:`_assembly_edit_rules` leaves the Compound
    requirement out because the message it is wrapped around already closes with
    one, and that reasoning holds only while it stays out of exactly one of them.
    """
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.repair("a shelf", "result = 1", "boom", assembly=spec, may_resplit=False)

    user = fake.last[1]
    assert "210 x 200 x 195 mm" in user
    assert "0.35 mm of clearance" in user
    assert _assembly_rules(spec) not in user
    assert "FEWEST parts" not in user
    assert "where a cut does least harm" not in user
    assert user.count("Compound") == 1


def test_a_repair_that_was_told_nothing_keeps_the_framing_it_always_had():
    """The default is what makes this parameter source-compatible, so it is pinned
    on purpose rather than incidentally.

    A caller written before the parameter existed passes no keyword and must keep
    the prompt it has always sent. Until this test, the only assertion that would
    have noticed the default flipping was the block-ordering test above, which
    omits the keyword for reasons of its own -- so adding the keyword there for
    tidiness would have left the default guarded by nothing at all.
    """
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.repair("a shelf", "result = 1", "boom", assembly=spec)

    assert _assembly_rules(spec) in fake.last[1]


def test_a_repair_that_may_resplit_still_carries_the_whole_brief():
    """The exception, guarded where it is decided.

    A repair whose assembly check is what failed is the one round a redesign of
    the split actually answers, and the escalation an edit relies on runs through
    it: the check fires, forces a repair, and that repair has to be able to cut
    the model differently. Framing every repair by the constraints alone would
    close that door silently -- the turn would simply keep failing the same check
    until the budget ran out -- so the test above is not enough on its own.
    """
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )

    gen.repair("a shelf", "result = 1", "boom", assembly=spec, may_resplit=True)

    user = fake.last[1]
    assert _assembly_rules(spec) in user
    assert _assembly_edit_rules(spec) not in user


def test_a_repair_on_a_turn_that_did_not_ask_for_an_assembly_is_unchanged_to_the_byte():
    """The other half of the option-off guarantee.

    The equality alone would not give it: the expected value comes from the same
    builder the prompt does, so anything that leaked in *there* lands on both
    sides of the `==` and the test stays green (measured). The literals below are
    what close that, and they are written out rather than read from the module,
    because an expectation built from the constant under test cannot fail.
    """
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)

    gen.repair("a shelf", "result = 1", "boom")

    user = fake.last[1]
    assert user == build_repair_message("a shelf", "result = 1", "boom")
    assert user.startswith("The following build123d script was generated for this request:")
    assert "This part is for a 3D printer" not in user
    assert "The user attached a reference image" not in user


def test_a_refine_on_a_turn_that_did_not_ask_for_an_assembly_is_unchanged_to_the_byte():
    """Pinned the same way as the repair case above, and for the same reason."""
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)

    gen.refine("make it taller", "result = Box(5,5,5)")

    user = fake.last[1]
    assert user == build_refinement_message("make it taller", "result = Box(5,5,5)")
    assert user.startswith("Here is an existing build123d script.")
    assert "This part is for a 3D printer" not in user
    assert "The user attached a reference image" not in user


def test_generator_streams_tokens_via_on_token():
    """With on_token, generate() streams each text delta and assembles the code."""
    from cadless.llm.providers import StreamChunk
    from cadless.llm.providers.fake import FakeChatProvider
    from cadless.llm.types import StreamEvent

    parts = ["```python\n", "from build123d import *\n", "result = Box(5, 5, 5)\n", "```"]
    provider = FakeChatProvider(
        script=[StreamChunk(StreamEvent.TEXT_DELTA, {"text": p}) for p in parts]
    )
    gen = CodeGenerator(provider=provider)
    seen: list[str] = []
    code = gen.generate("a 5mm cube", on_token=seen.append)
    assert seen == parts  # every delta surfaced live, in order (>=2 tokens)
    assert "Box(5, 5, 5)" in code  # assembled from the stream + extracted


def _image_block():
    from cadless.llm.types import ContentBlock

    return ContentBlock.of_image(data="aGVsbG8=", media_type="image/png")


def _recording_stream_provider(reply: str):
    """A provider that records the messages it was handed and replays ``reply``."""
    from cadless.llm.providers import StreamChunk
    from cadless.llm.providers.fake import FakeChatProvider
    from cadless.llm.types import StreamEvent

    return FakeChatProvider(script=[StreamChunk(StreamEvent.TEXT_DELTA, {"text": reply})])


def _sent_blocks(provider):
    """The content blocks of the user message the provider was called with."""
    return provider.calls[-1]["messages"][-1].content


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda gen, images: gen.generate("a bracket", images=images), id="generate"),
        pytest.param(
            lambda gen, images: gen.refine("taller", "result = Box(1,1,1)", images=images),
            id="refine",
        ),
        pytest.param(
            lambda gen, images: gen.repair("a bracket", "bad", "boom", images=images),
            id="repair",
        ),
    ],
)
def test_every_codegen_path_carries_the_image_to_the_model(call):
    """Fresh generation, an edit and a repair all put the picture in front of the model.

    Only the streaming fresh-generation path could carry a message graph before
    this; the other two went through the text-only ``complete()``. An image that
    reached one of the three would have vanished on the next edit or repair round.
    """
    provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=provider)

    call(gen, [_image_block()])

    blocks = _sent_blocks(provider)
    assert [b.kind for b in blocks] == ["image", "text"]
    assert blocks[0].data == "aGVsbG8="


def test_a_forge_candidate_carries_the_image_too():
    """A candidate runs with no progress listener, so it has no ``on_token``."""
    provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=provider)

    gen.generate("a bracket", temperature=0.9, images=[_image_block()])

    assert [b.kind for b in _sent_blocks(provider)] == ["image", "text"]


def test_codegen_refuses_an_image_when_the_provider_reports_it_cannot_see():
    """The typed error has to actually fire, or the documents claiming it lie.

    The request boundary refuses first for a chat turn, but eval, distillation and
    anything composed beside the engine call the generator directly. Without this
    the picture reaches the vendor and comes back as whatever that API calls a
    malformed request.
    """
    from cadless.llm.provider import ImagesUnsupported
    from cadless.llm.types import Capabilities

    class _Blind(_FakeProvider):
        def capabilities(self, model):
            return Capabilities(supports_images=False)

    gen = CodeGenerator(provider=_Blind("```python\nresult = Box(1,1,1)\n```"))
    with pytest.raises(ImagesUnsupported):
        gen.generate("a bracket", images=[_image_block()])


def test_a_blind_provider_still_serves_a_text_only_call():
    from cadless.llm.types import Capabilities

    class _Blind(_FakeProvider):
        def capabilities(self, model):
            return Capabilities(supports_images=False)

    fake = _Blind("```python\nresult = Box(1,1,1)\n```")
    assert "Box(1,1,1)" in CodeGenerator(provider=fake).generate("a cube")


@pytest.mark.parametrize("how", ["generate", "refine", "repair"])
def test_every_codegen_call_is_one_stream_turn_and_never_complete(how):
    """The stop reason arrives only on the stream, so no codegen call may take the
    one-shot ``complete()``, which cannot carry it. ``complete()`` stays on the
    seam for its other callers and is not widened."""

    class _NoComplete(_FakeProvider):
        def complete(self, **kw):
            raise AssertionError("codegen took the one-shot path")

    fake = _NoComplete("```python\nresult = Box(1,1,1)\n```")
    _call(CodeGenerator(provider=fake), how)
    assert fake.calls == 1


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda gen, images: gen.generate("a bracket", images=images), id="generate"),
        pytest.param(
            lambda gen, images: gen.refine("taller", "result = Box(1,1,1)", images=images),
            id="refine",
        ),
        pytest.param(
            lambda gen, images: gen.repair("a bracket", "bad", "boom", images=images),
            id="repair",
        ),
    ],
)
def test_every_codegen_path_asks_the_model_to_read_the_picture(call):
    """Carrying the picture is only half of it. The instruction that asks the
    model to say what it sees before writing code was applied on two of the three
    ways in and dropped on the third, which is the same shape as the assembly
    spec above -- and repair is again the round where losing it costs most,
    because it is already working from an attempt that failed.
    """
    provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")

    call(CodeGenerator(provider=provider), [_image_block()])

    assert REFERENCE_IMAGE_INSTRUCTION in _sent_blocks(provider)[-1].text


def test_the_three_ways_into_the_model_frame_it_the_same_way():
    """generate, refine and repair wrap the same two blocks around their own
    message, and in the same order. An inverted path is invisible in any one
    prompt -- telling requires two of them side by side -- so the ordering is
    pinned here rather than asserted in a docstring, which never goes red.

    What each path is framed WITH is a separate question, and the answer is no
    longer the same for all three: an edit gets the constraints alone, because it
    is not entitled to choose the split. Each path therefore names its own rules
    builder below rather than sharing one literal, and repair appears twice
    because it has both framings -- the ordering has to hold on each of them, and
    the one it takes beneath an edit is the newer of the two. Deriving the marker
    from the source also keeps the failure legible under rewording: ``str.index``
    raises rather than passing vacuously, so a stale literal does not go quiet,
    but it reports a missing substring instead of the ordering this exists to pin.
    """
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )
    images = [_image_block()]
    calls = {
        "generate": (
            lambda gen: gen.generate("a bracket", images=images, assembly=spec),
            _assembly_rules,
        ),
        "refine": (
            lambda gen: gen.refine("taller", "result = 1", images=images, assembly=spec),
            _assembly_edit_rules,
        ),
        "repair": (
            lambda gen: gen.repair("a bracket", "bad", "boom", images=images, assembly=spec),
            _assembly_rules,
        ),
        "repair beneath an edit": (
            lambda gen: gen.repair(
                "a bracket", "bad", "boom", images=images, assembly=spec, may_resplit=False
            ),
            _assembly_edit_rules,
        ),
    }

    for name, (call, rules) in calls.items():
        provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")
        call(CodeGenerator(provider=provider))

        text = _sent_blocks(provider)[-1].text
        assert text.index(rules(spec)) < text.index(REFERENCE_IMAGE_INSTRUCTION), (
            f"{name} frames the picture above the assembly rules"
        )


def test_the_image_is_placed_before_the_words():
    # The prompt ends on "Response:", which is the model's cue to start writing.
    # Putting the picture after that would sit between the cue and the answer.
    provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")
    CodeGenerator(provider=provider).generate("a bracket", images=[_image_block()])

    blocks = _sent_blocks(provider)
    assert blocks[0].kind == "image"
    assert blocks[-1].text.rstrip().endswith("Response:")


def test_extract_reading_pulls_the_marked_paragraph():
    from cadless.prompts import extract_reading

    reply = (
        "REFERENCE: an L-bracket with two bolt holes on the short leg,\n"
        "roughly twice as long as it is tall.\n"
        "\n"
        "```python\nresult = Box(1,1,1)\n```"
    )
    assert extract_reading(reply) == (
        "an L-bracket with two bolt holes on the short leg, roughly twice as long as it is tall."
    )


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        pytest.param(
            "REFERENCE: an L-bracket.\n```python\nresult = Box(1,1,1)\n```",
            "an L-bracket.",
            id="fence-on-the-next-line",
        ),
        pytest.param(
            "REFERENCE: an L-bracket.\n\n```python\nresult = Box(1,1,1)\n```",
            "an L-bracket.",
            id="blank-line-then-fence",
        ),
        pytest.param(
            "REFERENCE: an L-bracket,\ntwice as long as it is tall.\n```python\nx = 1\n```",
            "an L-bracket, twice as long as it is tall.",
            id="wrapped-paragraph-then-fence",
        ),
        pytest.param("REFERENCE: an L-bracket.", "an L-bracket.", id="no-code-at-all"),
        pytest.param(
            "REFERENCE: an L-bracket.\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n",
            "an L-bracket.",
            id="a-block-on-the-next-line",
        ),
        pytest.param(
            "REFERENCE: an L-bracket.\n<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>> REPLACE\n",
            "an L-bracket.",
            id="a-block-written-with-other-brackets",
        ),
    ],
)
def test_extract_reading_stops_at_the_code_however_the_model_spaces_it(reply, expected):
    """The fence may follow immediately — the few-shot format teaches exactly that.

    ``render_few_shot`` renders every exemplar as "Response:" followed by a fence on
    the next line, so a reading that only ended at a blank line would swallow the
    script on the shape the prompt itself conditions for. It fails silently when it
    does: the code still extracts, the build still succeeds, and the flattened
    program lands in the stored reading and in every later turn that replays it.
    """
    from cadless.prompts import extract_reading

    reading = extract_reading(reply)
    assert reading == expected
    assert "```" not in reading
    assert "Box" not in reading


def test_extract_reading_is_none_when_the_model_did_not_write_one():
    from cadless.prompts import extract_reading

    assert extract_reading("```python\nresult = Box(1,1,1)\n```") is None


def test_the_reading_marker_never_confuses_the_code_extractor():
    from cadless.prompts import extract_reading

    reply = "REFERENCE: a cube.\n\n```python\nresult = Box(1,1,1)\n```"
    assert "REFERENCE" not in extract_code(reply)
    assert extract_reading(reply) == "a cube."


def test_a_text_only_prompt_does_not_ask_for_a_reading():
    """The codegen contract is unchanged for every turn that carries no picture."""
    provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")
    CodeGenerator(provider=provider).generate("a cube", on_token=lambda _t: None)

    sent = _sent_blocks(provider)[-1].text
    assert sent == build_user_message("a cube")


def test_an_image_turn_asks_the_model_to_write_down_what_it_sees():
    provider = _recording_stream_provider("```python\nresult = Box(1,1,1)\n```")
    CodeGenerator(provider=provider).generate("a bracket", images=[_image_block()])

    sent = _sent_blocks(provider)[-1].text
    assert "REFERENCE:" in sent
    assert build_user_message("a bracket") in sent  # the legacy prompt is still there


def test_the_reading_is_handed_to_the_sink():
    provider = _recording_stream_provider(
        "REFERENCE: an L-bracket.\n\n```python\nresult = Box(1,1,1)\n```"
    )
    seen: list[str] = []
    CodeGenerator(provider=provider).generate(
        "a bracket", images=[_image_block()], on_reading=seen.append
    )
    assert seen == ["an L-bracket."]


def test_a_reply_with_no_reading_still_builds():
    """The cache is a convenience. It must never be able to fail a build."""
    provider = _recording_stream_provider("```python\nresult = Box(2,2,2)\n```")
    seen: list[str] = []
    code = CodeGenerator(provider=provider).generate(
        "a bracket", images=[_image_block()], on_reading=seen.append
    )
    assert "Box(2,2,2)" in code
    assert seen == []


def test_an_edit_turn_also_produces_a_reading():
    provider = _recording_stream_provider(
        "REFERENCE: a taller bracket.\n\n```python\nresult = Box(1,1,1)\n```"
    )
    seen: list[str] = []
    CodeGenerator(provider=provider).refine(
        "taller", "result = Box(1,1,1)", images=[_image_block()], on_reading=seen.append
    )
    assert seen == ["a taller bracket."]


def test_generator_repair_uses_repair_message():
    fake = _FakeProvider("result = Box(4,4,4)\nfrom build123d import *")
    gen = CodeGenerator(provider=fake)
    gen.repair("a cube", "result = Box(", "boom")
    assert "boom" in fake.last[1]


def test_build_refinement_message_includes_prior_code_and_delta():
    msg = build_refinement_message("make the hole 8 mm", "params = {'hole': 6}\nresult = ...")
    assert "make the hole 8 mm" in msg
    assert "params = {'hole': 6}" in msg
    assert "result" in msg


def test_generator_refine_uses_refinement_message():
    fake = _FakeProvider("```python\nfrom build123d import *\nresult = Box(8,8,8)\n```")
    gen = CodeGenerator(provider=fake)
    code = gen.refine("make it 8mm", "from build123d import *\nresult = Box(5,5,5)")
    assert "Box(8,8,8)" in code
    # the refinement message carried both the delta and the prior code
    assert "make it 8mm" in fake.last[1]
    assert "Box(5,5,5)" in fake.last[1]


# ---: refine must be surgical / geometry-preserving ----------------


def test_refinement_message_instructs_surgical_geometry_preserving_edit():
    """The refine prompt must explicitly demand a minimal, preserving edit.

    Regression for: edit_model rewrote a 9244-char house down to 802
    chars on a small "align the floors" tweak. The prompt must tell the model to
    change only what is necessary and keep all other geometry/params identical,
    and must forbid a from-scratch rewrite / simplification.
    """
    msg = build_refinement_message("align the first and second floor", "result = ...")
    low = msg.lower()
    # Must instruct preserving everything else unchanged.
    assert "only" in low and ("necessary" in low or "required" in low)
    assert "identical" in low or "unchanged" in low or "preserve" in low
    # Must forbid wholesale rewrite / over-simplification.
    assert "rewrite" in low or "from scratch" in low or "simplif" in low
    # Must still return the full script (not a fragment).
    assert "full" in low


def test_refine_diff_ratio_is_zero_for_identical_code():
    code = "from build123d import *\nresult = Box(5, 5, 5)\n"
    assert refine_diff_ratio(code, code) == 0.0


def test_refine_diff_ratio_small_for_a_one_line_tweak():
    """A pure dimensional tweak changes one line -> a small ratio."""
    before = (
        "from build123d import *\n"
        'params = {"w": 5, "h": 5, "d": 5}\n'
        'result = Box(params["w"], params["h"], params["d"])\n'
    )
    after = (
        "from build123d import *\n"
        'params = {"w": 8, "h": 5, "d": 5}\n'  # only this line changed
        'result = Box(params["w"], params["h"], params["d"])\n'
    )
    assert refine_diff_ratio(before, after) < 0.5


def test_refine_diff_ratio_large_for_a_from_scratch_rewrite():
    """The 9244->802 over-simplification the bug describes must score high.

    This is the metric the edit-similarity guardrail/eval keys on: a small
    request that yields a wholesale rewrite produces a near-1.0 ratio, while a
    surgical edit stays small (the assertion in the eval test below).
    """
    big = (
        "from build123d import *\n"
        + "\n".join(f"part_{i} = Box({i + 1}, {i + 1}, {i + 1})" for i in range(80))
        + "\nresult = part_0\n"
    )
    tiny = "from build123d import *\nresult = Box(1, 1, 1)\n"
    ratio = refine_diff_ratio(big, tiny)
    assert ratio > 0.8


def test_surgical_refine_keeps_edit_similarity_bounded():
    """Edit-similarity eval: a small request must yield a bounded diff.

    Mirrors the eval the work item asks for — assert that a surgical refine
    (model preserves the structure, tweaks one line) keeps the code delta small.
    Drives the regression: before the fix the prompt did not demand preservation,
    so a rewrite (ratio ~1.0) would breach this bound.
    """
    prior = (
        "from build123d import *\n"
        'params = {"floor1_z": 0, "floor2_z": 30, "wall": 10}\n'
        "floor1 = Pos(0, 0, params['floor1_z']) * Box(100, 100, 5)\n"
        "floor2 = Pos(0, 0, params['floor2_z']) * Box(100, 100, 5)\n"
        "result = floor1 + floor2\n"
    )
    # A surgical edit: only the alignment line's offset changes.
    surgical = prior.replace('"floor2_z": 30', '"floor2_z": 5')
    fake = _FakeProvider(f"```python\n{surgical}```")
    gen = CodeGenerator(provider=fake)
    refined = gen.refine("align the first and second floor", prior)
    assert refine_diff_ratio(prior, refined) < 0.3


def test_the_system_prompt_teaches_a_tree_of_placed_labelled_parts():
    from cadless.system_prompt import SYSTEM_PROMPT

    assert "connected solid" not in SYSTEM_PROMPT
    assert "final solid" not in SYSTEM_PROMPT
    assert "Pos(...) * Rot(...)" in SYSTEM_PROMPT
    assert 'part.label = "wheel_fl"' in SYSTEM_PROMPT
    assert 'Compound(children=[...], label="front_axle")' in SYSTEM_PROMPT
    assert "one solid, or a `Compound(children=[...])`" in SYSTEM_PROMPT


# --- a reply the provider cut off -------------------------------------------

_CUT = "```python\nfrom build123d import *\nparts = []\nresult = Box("
_SPEC = AssemblySpec(volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.2)


def _call(gen, how, **kw):
    if how == "generate":
        return gen.generate("a bookshelf", **kw)
    if how == "refine":
        return gen.refine("taller", "result = Box(1,1,1)", **kw)
    return gen.repair("a bookshelf", "result = Box(1,1,1)", "validation: boom", **kw)


@pytest.mark.parametrize("how", ["generate", "refine", "repair"])
def test_a_reply_cut_at_the_token_limit_comes_back_saying_so(how):
    # The partial script is still handed over, so the repair sees what was
    # written; what it is told about it is that the reply was cut, not a
    # syntax error. A plain call left the cap to the provider, so it names none.
    fake = _FakeProvider(_CUT, stop_reason=StopReason.MAX_TOKENS)
    code = _call(CodeGenerator(provider=fake), how)
    assert isinstance(code, CutOffScript)
    assert code.limit is None
    assert code.startswith("from build123d import *")
    assert "cut off" in code.reason


def test_a_cut_script_survives_a_copy_with_its_limit_and_whether_it_was_an_edit():
    # An attempt record is copied by the eval harness; ``str`` alone would
    # hand a copy only the text.
    import copy
    import pickle

    cut = CutOffScript("result = Box(", limit=1234, edit=True)
    for twin in (copy.copy(cut), copy.deepcopy(cut), pickle.loads(pickle.dumps(cut))):
        assert isinstance(twin, CutOffScript)
        assert twin == cut and twin.limit == 1234 and twin.edit is True


@pytest.mark.parametrize("how", ["generate", "refine", "repair"])
def test_a_reply_that_ended_on_its_own_is_plain_code(how):
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    assert not isinstance(_call(CodeGenerator(provider=fake), how), CutOffScript)


def test_a_cut_reply_names_the_limit_it_was_actually_given(monkeypatch):
    monkeypatch.setattr(settings, "assembly_max_tokens", 5000)
    fake = _FakeProvider(_CUT, stop_reason=StopReason.MAX_TOKENS)
    code = CodeGenerator(provider=fake).generate("a bookshelf", assembly=_SPEC)
    assert code.limit == 5000
    assert "5000" in code.reason


@pytest.mark.parametrize("how", ["generate", "refine", "repair"])
def test_an_assembly_turn_asks_for_its_own_token_cap(how, monkeypatch):
    # The brief asks for joints the plain cap does not fit, so an assembly
    # call carries the larger cap and a plain call carries none.
    monkeypatch.setattr(settings, "assembly_max_tokens", 5000)
    fake = _FakeProvider("```python\nresult = Box(1,1,1)\n```")
    gen = CodeGenerator(provider=fake)
    _call(gen, how, assembly=_SPEC)
    assert fake.last_params.max_tokens == 5000
    _call(gen, how)
    assert fake.last_params.max_tokens is None


# --- the cap an edit or a repair asks for ---------------------------------------

_LONG = "x" * 30_001  # ceil(ceil(30,001 / 3) x 1.25) + 1,024 = 13,526
_OK = "```python\nresult = Box(1,1,1)\n```"


@pytest.fixture
def caps(monkeypatch):
    """The caps the expectations below are worked out from, set here rather
    than leaned on, so a changed default fails no behaviour test."""
    monkeypatch.setattr(settings, "bedrock_max_tokens", 2000)
    monkeypatch.setattr(settings, "assembly_max_tokens", 6000)
    monkeypatch.setattr(settings, "edit_max_tokens", 16_000)


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_an_edit_of_a_long_script_asks_for_a_cap_that_fits_it(how, caps):
    # The reply must hold the whole script again, so the cap follows the script
    # shown rather than the one sized for writing a part from nothing.
    fake = _FakeProvider(_OK)
    gen = CodeGenerator(provider=fake)
    if how == "refine":
        gen.refine("taller", _LONG)
    else:
        gen.repair("a bookshelf", _LONG, "validation: boom")
    assert fake.last_params.max_tokens == 13_526


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_an_edit_of_a_long_assembly_script_also_asks_for_the_fitted_cap(how, caps):
    fake = _FakeProvider(_OK)
    gen = CodeGenerator(provider=fake)
    if how == "refine":
        gen.refine("taller", _LONG, assembly=_SPEC)
    else:
        gen.repair("a bookshelf", _LONG, "validation: boom", assembly=_SPEC)
    assert fake.last_params.max_tokens == 13_526


@pytest.mark.parametrize(
    ("assembly", "expected"), [(None, None), (_SPEC, 6000)], ids=["plain", "assembly"]
)
def test_the_edit_ceiling_never_lowers_today_s_cap(assembly, expected, caps, monkeypatch):
    # Set below what a call already asks for, the ceiling would shrink every
    # edit; today's cap wins and the request is exactly today's.
    monkeypatch.setattr(settings, "edit_max_tokens", 1000)
    fake = _FakeProvider(_OK)
    CodeGenerator(provider=fake).refine("taller", _LONG, assembly=assembly)
    assert fake.last_params.max_tokens == expected


def test_the_edit_cap_stops_at_its_ceiling(caps, monkeypatch):
    monkeypatch.setattr(settings, "edit_max_tokens", 9000)
    fake = _FakeProvider(_OK)
    CodeGenerator(provider=fake).refine("taller", _LONG)
    assert fake.last_params.max_tokens == 9000


def test_a_ceiling_at_the_plain_cap_leaves_the_provider_its_default(caps, monkeypatch):
    # Raised to no more than the plain cap is not raised at all: the request
    # stays today's, with no cap named.
    monkeypatch.setattr(settings, "edit_max_tokens", 2000)
    fake = _FakeProvider(_OK)
    CodeGenerator(provider=fake).refine("taller", _LONG)
    assert fake.last_params.max_tokens is None


@pytest.mark.parametrize(("limit", "expected"), [(6000, 12_000), (9000, 16_000), (None, 4000)])
def test_a_repair_after_a_cut_reply_doubles_the_cap_it_was_cut_at(limit, expected, caps):
    # The fragment the cut left would size the cap below the script it was
    # meant to be; twice the cap it stopped at, up to the ceiling, does not.
    # A cut at the provider's default is a cut at the plain cap.
    fake = _FakeProvider(_OK)
    cut = CutOffScript("from build123d import *\nresult = Box(", limit=limit)
    CodeGenerator(provider=fake).repair("a bookshelf", cut, "validation: cut off")
    assert fake.last_params.max_tokens == expected


def test_generation_keeps_today_s_cap_however_long_the_request(caps):
    fake = _FakeProvider(_OK)
    CodeGenerator(provider=fake).generate("a bookshelf " * 3000)
    assert fake.last_params.max_tokens is None


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_a_cut_edit_asks_for_the_whole_script_again_not_a_shorter_one(how):
    # A shorter script is the wrong advice for an edit: the parts it would
    # drop are the ones the request did not ask to change.
    fake = _FakeProvider(_CUT, stop_reason=StopReason.MAX_TOKENS)
    code = _call(CodeGenerator(provider=fake), how)
    assert "shorter" not in code.reason
    assert "whole script" in code.reason


def test_an_edit_cut_at_the_ceiling_is_asked_to_write_it_more_compactly(caps):
    # No larger cap is left to ask for, and the same request would be cut at
    # the same place.
    cut = CutOffScript("result = Box(", limit=16_000, edit=True)
    assert "more compactly" in cut.reason and "whole script" in cut.reason
    assert "more compactly" not in CutOffScript("result = Box(", limit=12_000, edit=True).reason


def test_a_cut_generation_still_asks_for_a_shorter_script():
    fake = _FakeProvider(_CUT, stop_reason=StopReason.MAX_TOKENS)
    code = CodeGenerator(provider=fake).generate("a bookshelf")
    assert "shorter" in code.reason


def test_the_brief_states_the_overall_size_the_request_gave():
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0),
        clearance_mm=0.35,
        requested_mm=(500.0, 250.0, 400.0),
    )
    assert "it asks for 500 x 250 x 400 mm overall" in _assembly_rules(spec)


def test_the_edit_rules_state_the_overall_size_the_request_gave():
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0),
        clearance_mm=0.35,
        requested_mm=(500.0, 250.0, 400.0),
    )
    assert "overall size as 500 x 250 x 400 mm" in _assembly_edit_rules(spec)


def _asking_for(*sides: float) -> AssemblySpec:
    return AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0),
        clearance_mm=0.35,
        requested_mm=sides,
    )


def test_the_brief_names_one_requested_side_and_leaves_the_rest_to_the_design():
    # Read as a whole size, one length left the model to invent the others.
    brief = " ".join(_assembly_rules(_asking_for(400.0)).split())
    assert "it asks for the whole to measure 400 mm along one side" in brief
    assert "the sides it leaves open are the design's own" in brief


def test_the_edit_rules_name_two_requested_sides_and_leave_the_third_open():
    rules = " ".join(_assembly_edit_rules(_asking_for(400.0, 180.0)).split())
    assert "overall size as 400 mm and 180 mm along two sides" in rules
    assert "the sides it leaves open are the design's own" in rules


def test_a_whole_requested_size_leaves_no_side_open():
    assert _OPEN_SIDES not in _assembly_rules(_asking_for(500.0, 250.0, 400.0))
    assert _OPEN_SIDES not in _assembly_edit_rules(_asking_for(500.0, 250.0, 400.0))


def test_a_brief_without_a_size_names_none():
    spec = AssemblySpec(
        volume=BuildVolume(width=210.0, depth=200.0, height=195.0), clearance_mm=0.35
    )
    assert "Keep every dimension the request gives. Never shrink" in _assembly_rules(spec)
    assert "mm overall" not in _assembly_rules(spec)
    assert "overall size as" not in _assembly_edit_rules(spec)


# --- an edit returned as search-and-replace blocks --------------------------------

_SHOWN = "from build123d import *\nleg = Box(4, 4, 70)\nresult = leg\n"
_BLOCK = "<<<<<<< SEARCH\nleg = Box(4, 4, 70)\n=======\nleg = Box(4, 4, 90)\n>>>>>>> REPLACE\n"


def _edit(gen, how, shown=_SHOWN):
    if how == "refine":
        return gen.refine("longer legs", shown)
    return gen.repair("a table", shown, "validation: boom")


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_with_patches_off_an_edit_asks_for_the_whole_script(how):
    fake = _FakeProvider(_OK)
    _edit(CodeGenerator(provider=fake), how)
    assert "<<<<<<< SEARCH" not in fake.last[1]


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_with_patches_on_an_edit_asks_for_blocks(how, monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider(_OK)
    _edit(CodeGenerator(provider=fake), how)
    assert "<<<<<<< SEARCH" in fake.last[1]


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_the_blocks_a_reply_returns_are_applied_to_the_script_shown(how, monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider(f"Longer legs.\n\n{_BLOCK}")
    code = _edit(CodeGenerator(provider=fake), how)
    assert code == _SHOWN.replace("70)", "90)")


@pytest.mark.parametrize("how", ["refine", "repair"])
def test_blocks_that_do_not_apply_carry_the_script_shown_and_why(how, monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    wrong = _BLOCK.replace("Box(4, 4, 70)\n=", "Box(4, 4, 71)\n=")
    fake = _FakeProvider(wrong)
    code = _edit(CodeGenerator(provider=fake), how)
    assert isinstance(code, PatchFailed)
    assert code == _SHOWN
    assert "could not be applied" in code.reason and "does not appear" in code.reason


@pytest.mark.parametrize(
    "reply",
    [
        _BLOCK + "<<<<<<< SEARCH\nresult = leg\n=======\nresult = leg\n",
        "<<<<<<< SEARCH\nleg\n",
    ],
    ids=["after-a-block-that-closed", "alone"],
)
def test_a_block_left_open_fails_whole_and_carries_the_script_shown(reply, monkeypatch):
    # Applying the blocks that closed would return part of the edit as all of
    # it, and a reply of nothing else would hand back its patch text as code.
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    code = CodeGenerator(provider=_FakeProvider(reply)).refine("longer legs", _SHOWN)
    assert isinstance(code, PatchFailed)
    assert code == _SHOWN and "not closed" in code.reason


def test_the_example_block_the_prompt_shows_is_one_the_parser_reads():
    assert len(parse_blocks(_patch_instruction("", "edit"))) == 1


def test_a_repair_whose_blocks_fail_still_names_the_fault_it_was_fixing(monkeypatch):
    # The script carried on still has that fault, and the next repair is told
    # only what this reply did wrong.
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    wrong = _BLOCK.replace("Box(4, 4, 70)\n=", "Box(4, 4, 71)\n=")
    code = _edit(CodeGenerator(provider=_FakeProvider(wrong)), "repair")
    assert isinstance(code, PatchFailed)
    assert "does not appear" in code.reason and "validation: boom" in code.reason


def test_a_repair_cut_while_writing_blocks_still_names_the_fault_it_was_fixing(monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider("<<<<<<< SEARCH\nleg = Bo", stop_reason=StopReason.MAX_TOKENS)
    code = _edit(CodeGenerator(provider=fake), "repair")
    assert isinstance(code, CutOffScript)
    assert code == _SHOWN and "validation: boom" in code.reason


def test_a_repair_cut_at_the_ceiling_is_told_both_how_to_fit_and_what_to_fix(monkeypatch):
    monkeypatch.setattr(settings, "edit_max_tokens", 16_000)
    cut = CutOffScript(_SHOWN, limit=16_000, edit=True, fixing="validation: boom")
    assert "more compactly" in cut.reason and "validation: boom" in cut.reason


def test_a_cut_whole_script_with_patches_on_is_kept_as_the_fragment(monkeypatch):
    # A reply cut while writing the whole script carries what it wrote, not the
    # script shown: the next repair is sized from that cut.
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider(
        "```python\nfrom build123d import *\nleg = Bo", stop_reason=StopReason.MAX_TOKENS
    )
    code = CodeGenerator(provider=fake).refine("longer legs", _SHOWN)
    assert isinstance(code, CutOffScript)
    assert code != _SHOWN and code.startswith("from build123d import *")


def test_a_reply_cut_while_writing_blocks_fails_whole(monkeypatch):
    # Half the blocks would be an edit nobody asked for; the cut carries the
    # script shown, so the next repair sees a whole script to rewrite.
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider(_BLOCK + "<<<<<<< SEARCH\nresult = le", stop_reason=StopReason.MAX_TOKENS)
    code = CodeGenerator(provider=fake).refine("longer legs", _SHOWN)
    assert isinstance(code, CutOffScript)
    assert code == _SHOWN and code.edit is True


def test_a_whole_script_is_still_taken_with_patches_on(monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider("```python\nresult = Box(9, 9, 9)\n```")
    assert CodeGenerator(provider=fake).refine("redo it", _SHOWN) == "result = Box(9, 9, 9)\n"


def test_a_repair_of_a_cut_fragment_asks_for_the_whole_script(monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    fake = _FakeProvider(_OK)
    cut = CutOffScript("from build123d import *\nresult = Box(", limit=2000)
    CodeGenerator(provider=fake).repair("a table", cut, "validation: cut off")
    assert "<<<<<<< SEARCH" not in fake.last[1]


def test_a_failed_patch_survives_a_copy_with_its_reason_and_fault():
    import copy
    import pickle

    failed = PatchFailed(_SHOWN, reason="block 1 does not appear", fixing="validation: boom")
    for twin in (copy.copy(failed), copy.deepcopy(failed), pickle.loads(pickle.dumps(failed))):
        assert isinstance(twin, PatchFailed)
        assert twin == _SHOWN and twin.reason == "block 1 does not appear"
        assert twin.fixing == "validation: boom"


def test_a_run_of_failed_repairs_names_the_first_fault_once(monkeypatch):
    # Each repair is told the last reply's reason; carrying that whole reason
    # on would nest every failure inside the next.
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    wrong = _BLOCK.replace("Box(4, 4, 70)\n=", "Box(4, 4, 71)\n=")
    gen = CodeGenerator(provider=_FakeProvider(wrong))
    shown = gen.repair("a table", _SHOWN, "validation: boom")
    for _ in range(2):
        shown = gen.repair("a table", shown, shown.reason)
    assert isinstance(shown, PatchFailed)
    assert shown.reason.count("could not be applied") == 1
    assert shown.reason.endswith("meant to fix: validation: boom")


def test_a_repair_after_a_failed_refine_claims_no_fault_the_script_lacks(monkeypatch):
    # The refine left the user's script as it was: there is nothing in it to
    # fix, and its failure is not this reply's.
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    wrong = _BLOCK.replace("Box(4, 4, 70)\n=", "Box(4, 4, 71)\n=")
    gen = CodeGenerator(provider=_FakeProvider(wrong))
    refined = gen.refine("longer legs", _SHOWN)
    repaired = gen.repair("a table", refined, refined.reason)
    assert isinstance(repaired, PatchFailed)
    assert repaired.reason.count("could not be applied") == 1
    assert "still has the fault" not in repaired.reason


@pytest.mark.parametrize(
    "reply",
    [
        "<< SEARCH\nleg = Box(4, 4, 70)\n=======\nleg = Box(4, 4, 90)\n>> REPLACE\n",
        "### SEARCH\nleg = Box(4, 4, 70)\n-------\nleg = Box(4, 4, 90)\n### REPLACE\n",
        "SEARCH:\nleg = Box(4, 4, 70)\nREPLACE:\nleg = Box(4, 4, 90)\n",
    ],
    ids=["two-brackets", "headings", "words"],
)
def test_a_reply_of_blocks_the_parser_cannot_read_fails_rather_than_becoming_code(
    reply, monkeypatch
):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    code = _edit(CodeGenerator(provider=_FakeProvider(reply)), "refine")
    assert isinstance(code, PatchFailed) and code == _SHOWN


def test_a_whole_script_with_a_divider_line_that_parses_is_taken_as_it_is(monkeypatch):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    script = '"""Table\n=======\n"""\nfrom build123d import *\nresult = Box(4, 4, 90)\n'
    code = _edit(CodeGenerator(provider=_FakeProvider(f"```python\n{script}```")), "refine")
    assert code == script


def test_a_reply_of_blocks_written_with_other_brackets_fails_rather_than_becoming_code(
    monkeypatch,
):
    monkeypatch.setattr(settings, "edit_patches_enabled", True)
    six = _BLOCK.replace("<<<<<<<", "<<<<<<").replace(">>>>>>>", ">>>>>>")
    code = _edit(CodeGenerator(provider=_FakeProvider(six)), "refine")
    assert isinstance(code, PatchFailed) and code == _SHOWN


def test_a_half_larger_than_the_room_is_cut_again():
    """A 200 mm half is no larger than the 210 mm bed, and still refused."""
    brief = " ".join(_assembly_rules(_SPEC).split())
    assert "Cut a half still larger than the room again the same way." in brief


def test_the_room_said_on_a_bed_given_to_hundredths_is_never_rounded_up():
    spec = AssemblySpec(
        volume=BuildVolume(width=220.06, depth=220.06, height=195.0), clearance_mm=0.2
    )
    brief = " ".join(_assembly_rules(spec).split())
    assert "fits within 206.8 x 206.8 x 194.9 mm on its own" in brief


@pytest.mark.parametrize("rules", [_assembly_rules, _assembly_edit_rules])
def test_a_large_bed_s_brief_holds_each_part_to_what_the_slicer_fills(rules):
    huge = AssemblySpec(volume=BuildVolume(2000.0, 2000.0, 195.0), clearance_mm=0.2)

    brief = " ".join(rules(huge).split())

    assert "x 194.9 mm, its corners no more than 1052 mm from its middle, on its own" in brief


@pytest.mark.parametrize("rules", [_assembly_rules, _assembly_edit_rules])
def test_an_ordinary_bed_s_brief_says_nothing_of_it(rules):
    assert "from its middle" not in " ".join(rules(_SPEC).split())
