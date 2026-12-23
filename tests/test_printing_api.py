"""The printing routes.

Neither a slicer nor a printer exists in CI, so both are replaced. What the
routes owe a caller is that each way of not being able to print is
distinguishable -- no address, no mesh, no slicer, not sliced yet -- because the
UI turns each into a different sentence, and a single generic failure would make
all four read as the tool being broken.

The other thing pinned here is who may reach them at all: the action header,
which is what puts these routes behind the CORS origin allow-list, and the
scoped store, which is what stops one person printing another's model.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import printing as printing_routes
from cadless import print_fit, printer_profile, printing, slicing, user_settings
from cadless.catalog.ledger import Ledger
from cadless.catalog.loader import load_house
from cadless.config import settings
from cadless.identity import Principal, register_principal_resolver
from cadless.identity import unregister_principal_resolver as _unregister
from cadless.store import Store
from tests.stl_boxes import box_stl

ACT = {printing_routes.ACTION_HEADER: "1"}
WHO = "X-Test-Principal"


@pytest.fixture(autouse=True)
def settings_in_tmp(monkeypatch, tmp_path):
    """Keep saved settings out of the developer's real data directory."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "cfg")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    (tmp_path / "cfg").mkdir()
    monkeypatch.setattr(user_settings, "_ENV_AT_START", frozenset())
    # Pinned rather than inherited: the mode is process-wide configuration, and
    # a test that changed it would otherwise decide what later ones see.
    monkeypatch.setattr(settings, "printing", "auto")


@pytest.fixture
def store(tmp_path):
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")


@pytest.fixture
def client(store):
    """A caller that sends the action header, as the app's own frontend does."""
    with TestClient(create_app(store=store), headers=ACT) as c:
        yield c


@pytest.fixture
def bare_client(store):
    """A caller that does not — which is what a foreign page would be."""
    with TestClient(create_app(store=store)) as c:
        yield c


@pytest.fixture
def turned_version(store):
    """A version whose offered size is only true if the model is turned.

    600 x 1100 mm against a bed that is wider than it is deep. Laid as it stands
    the slicer has to fit 1100 mm into 190; laid across, into 200. The offer
    takes the better of the two, so something has to take the turn as well.
    """

    async def go():
        project = await store.create_project("P")
        version = await store.add_version(
            project.id, "a shelf", "result=1", ok=True, bbox=(600.0, 1100.0, 450.0)
        )
        directory = Path(store.version_artifact_dir(version.id))
        (directory / "model.stl").write_bytes(b"\x00" * 84)
        await store.add_artifact(version.id, "stl", str(directory / "model.stl"))
        return version.id

    return asyncio.run(go())


@pytest.fixture
def version_with_stl(store):
    async def go():
        project = await store.create_project("P")
        version = await store.add_version(project.id, "x", "result=1", ok=True)
        directory = Path(store.version_artifact_dir(version.id))
        (directory / "model.stl").write_bytes(b"\x00" * 84)
        await store.add_artifact(version.id, "stl", str(directory / "model.stl"))
        return version.id

    return asyncio.run(go())


@pytest.fixture
def oversized_version(store):
    """A version whose bounding box will not fit any default bed.

    The numbers are the ones measured on the real failure: a 1100 x 600 x 450 mm
    desk against a 210 x 200 x 195 mm bed, which is what produced "The slicer
    reported success but wrote no G-code."
    """

    async def go():
        project = await store.create_project("P")
        version = await store.add_version(
            project.id, "a desk", "result=1", ok=True, bbox=(1100.0, 600.0, 450.0)
        )
        directory = Path(store.version_artifact_dir(version.id))
        (directory / "model.stl").write_bytes(b"\x00" * 84)
        await store.add_artifact(version.id, "stl", str(directory / "model.stl"))
        return version.id

    return asyncio.run(go())


@pytest.fixture
def version_without_stl(store):
    async def go():
        project = await store.create_project("P")
        version = await store.add_version(project.id, "x", "result=1", ok=True)
        return version.id

    return asyncio.run(go())


def _configure(address="192.168.4.4"):
    user_settings.save({"printer_address": address})


def _leave_job(out_path, text: bytes, profile) -> None:
    """Leave a finished job as the real ``slice_mesh`` does: the G-code, and the
    fingerprint of the profile it was cut under beside it."""
    Path(out_path).write_bytes(text)
    Path(out_path + slicing.PROFILE_SUFFIX).write_text(
        slicing.profile_fingerprint(profile or printer_profile.DEFAULT_PROFILE)
    )


def _slices(text: bytes = b"G28\n"):
    """A stand-in slicer that leaves a finished file where it was asked to."""

    def run(_mesh_path, out_path, *, profile=None, **_kwargs):
        _leave_job(out_path, text, profile)
        return slicing.SliceOutcome(True, "", gcode_path=out_path)

    return run


class TestTheActionHeader:
    """Without it these routes are reachable from any page the operator visits.

    A body-less POST is a CORS "simple request": no preflight, so the origin
    allow-list is never consulted. Requiring a header the browser cannot attach
    cross-site without asking first is what puts them back behind it.
    """

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("get", "/printing/capability"),
            ("post", "/printing/test"),
            ("post", "/printing/versions/1/slice"),
            ("post", "/printing/versions/1/send"),
            ("get", "/printing/versions/1/gcode"),
            ("delete", "/printing/address"),
        ],
    )
    def test_every_route_refuses_a_request_without_it(self, bare_client, method, path):
        assert getattr(bare_client, method)(path).status_code == 403

    def test_the_same_request_is_served_with_it(self, bare_client):
        assert bare_client.get("/printing/capability", headers=ACT).status_code == 200


class TestCapability:
    def test_it_reports_a_missing_slicer_with_the_hint(self, client, monkeypatch):
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        body = client.get("/printing/capability").json()
        assert body["slicer_available"] is False
        assert body["slicer_hint"] == slicing.INSTALL_HINT

    def test_it_reports_a_present_slicer_without_a_hint(self, client, monkeypatch):
        monkeypatch.setattr(slicing, "find_slicer", lambda: "/usr/bin/prusa-slicer")
        body = client.get("/printing/capability").json()
        assert body["slicer_available"] is True
        assert body["slicer_hint"] == ""

    def test_it_reports_whether_an_address_is_configured(self, client, monkeypatch):
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        assert client.get("/printing/capability").json()["printer_configured"] is False
        _configure()
        assert client.get("/printing/capability").json()["printer_configured"] is True

    @pytest.mark.parametrize("switch", ["forge_enabled", "assembly_enabled"])
    @pytest.mark.parametrize("on", [True, False])
    def test_it_reports_each_chat_switch_as_the_server_holds_it(
        self, client, monkeypatch, switch, on
    ):
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        monkeypatch.setattr(settings, switch, on)
        assert client.get("/printing/capability").json()[switch] is on

    @pytest.mark.parametrize("switch", ["forge_enabled", "assembly_enabled"])
    def test_a_build_that_cannot_be_configured_still_reports_its_switches(
        self, store, monkeypatch, switch
    ):
        """A hosted build answers `can_configure` false, and its front door may
        refuse every settings route, so this route is where its chat learns that
        an option is on."""
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        monkeypatch.setattr(settings, "require_identity", True)
        monkeypatch.setattr(settings, switch, True)
        register_principal_resolver(lambda _request: Principal("someone"))
        try:
            with TestClient(create_app(store=store), headers=ACT) as hosted:
                body = hosted.get("/printing/capability").json()
        finally:
            _unregister()
        assert body["can_configure"] is False
        assert body[switch] is True


class TestConnectionTest:
    def test_no_address_anywhere_is_a_400(self, client):
        assert client.post("/printing/test", json={}).status_code == 400

    def test_an_address_in_the_body_is_used(self, client, monkeypatch):
        seen = {}

        def probe(address, **_kwargs):
            seen["address"] = address
            return printing.PrintOutcome(True, "open")

        monkeypatch.setattr(printing, "probe", probe)
        monkeypatch.setattr(
            printing, "fetch_status", lambda *a, **k: printing.StatusOutcome(False, "no")
        )
        body = client.post("/printing/test", json={"address": "192.168.9.9"}).json()
        assert seen["address"] == "192.168.9.9"
        assert body["ok"] is True

    def test_a_refusal_keeps_its_reason(self, client, monkeypatch):
        monkeypatch.setattr(
            printing,
            "probe",
            lambda *a, **k: printing.PrintOutcome(False, "refused: nobody home"),
        )
        body = client.post("/printing/test", json={"address": "192.168.9.9"}).json()
        assert body["ok"] is False
        assert body["reason"] == "refused"

    def test_a_closed_port_is_not_followed_by_a_status_read(self, client, monkeypatch):
        """Waiting out a second timeout to ask a device that did not answer."""
        asked = []
        monkeypatch.setattr(
            printing, "probe", lambda *a, **k: printing.PrintOutcome(False, "refused: no")
        )
        monkeypatch.setattr(
            printing,
            "fetch_status",
            lambda *a, **k: asked.append(1) or printing.StatusOutcome(True, "", {}),
        )
        client.post("/printing/test", json={"address": "192.168.9.9"})
        assert asked == []

    def test_the_printers_own_state_is_passed_through(self, client, monkeypatch):
        monkeypatch.setattr(printing, "probe", lambda *a, **k: printing.PrintOutcome(True, "open"))
        monkeypatch.setattr(
            printing,
            "fetch_status",
            lambda *a, **k: printing.StatusOutcome(True, "", {"idle": True, "percent": 0}),
        )
        body = client.post("/printing/test", json={"address": "192.168.9.9"}).json()
        assert body["status"]["idle"] is True


class TestSlicing:
    def test_a_version_without_a_mesh_is_a_404(self, client, version_without_stl):
        response = client.post(f"/printing/versions/{version_without_stl}/slice")
        assert response.status_code == 404

    def test_a_missing_slicer_is_reported_not_raised(self, client, version_with_stl, monkeypatch):
        """A 500 would read as the tool being broken; this is an install step."""
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        response = client.post(f"/printing/versions/{version_with_stl}/slice")
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is False
        assert body["slicer_missing"] is True
        assert body["detail"] == slicing.INSTALL_HINT

    def test_a_sliced_job_returns_its_stats(self, client, version_with_stl, monkeypatch):
        def fake(_mesh, out_path, **_kwargs):
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(
                True, "", gcode_path=out_path, stats={"estimated_time": "1h 2m"}
            )

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        body = client.post(f"/printing/versions/{version_with_stl}/slice").json()
        assert body["ok"] is True
        assert body["stats"]["estimated_time"] == "1h 2m"

    def test_a_model_too_big_for_the_bed_is_refused_before_the_slicer_runs(
        self, client, oversized_version, monkeypatch
    ):
        """The measured bug, at the level the user meets it.

        The bounding box is already known, so spending a slicer run to be told
        "All objects are outside of the print volume" -- which names neither the
        model nor the bed -- is a wait for a worse answer.
        """

        def never(*_a, **_k):
            raise AssertionError("the slicer must not run for a model that cannot fit")

        monkeypatch.setattr(slicing, "slice_mesh", never)
        body = client.post(f"/printing/versions/{oversized_version}/slice").json()

        assert body["ok"] is False
        assert body["slicer_missing"] is False
        # Both sizes: one of them is the thing the reader can change.
        assert "1100 x 600 x 450" in body["detail"]
        assert "210 x 200 x 195" in body["detail"]

    def test_the_same_model_is_sliced_once_the_printer_is_big_enough(
        self, client, oversized_version, monkeypatch
    ):
        # The other half of the rule: the refusal is about this printer, not
        # about this model, so saying you own a bigger one changes the answer.
        user_settings.save(
            {
                "printer_bed_width": 1500.0,
                "printer_bed_depth": 1000.0,
                "printer_max_height": 800.0,
            }
        )

        def fake(_mesh, out_path, **_kwargs):
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        assert client.post(f"/printing/versions/{oversized_version}/slice").json()["ok"] is True

    def test_the_saved_printer_reaches_the_slicer(self, client, version_with_stl, monkeypatch):
        # The seam the whole change exists for: a profile nothing passes along
        # is a setting that does nothing.
        user_settings.save({"printer_bed_width": 300.0, "printer_nozzle_diameter": 0.6})
        seen = {}

        def fake(_mesh, out_path, *, profile=None, **_kwargs):
            seen["profile"] = profile
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        client.post(f"/printing/versions/{version_with_stl}/slice")

        assert seen["profile"]["bed-shape"] == "0x0,300x0,300x200,0x200"
        assert seen["profile"]["nozzle-diameter"] == "0.6"

    def test_a_model_is_centred_on_the_saved_bed(self, client, version_with_stl, monkeypatch):
        """Left to arrange, the slicer put a model with a side over 1000 mm at
        the corner of a 1200 mm bed, its skirt 6.6 mm off the bed."""
        user_settings.save({"printer_bed_width": 1200.0, "printer_bed_depth": 900.0})
        seen = {}

        def fake(_mesh, out_path, *, center=None, **_kwargs):
            seen["center"] = center
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        client.post(f"/printing/versions/{version_with_stl}/slice")

        assert seen["center"] == (600.0, 450.0)

    def test_the_gcode_lands_beside_the_mesh(self, client, version_with_stl, monkeypatch):
        seen = {}

        def fake(mesh_path, out_path, **_kwargs):
            seen["mesh"], seen["out"] = mesh_path, out_path
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        client.post(f"/printing/versions/{version_with_stl}/slice")
        assert Path(seen["out"]).parent == Path(seen["mesh"]).parent
        assert Path(seen["out"]).name == printing_routes.GCODE_NAME


class TestOfferingToScaleItDown:
    """The refusal, turned into a question.

    Nothing is sliced until the question comes back answered -- which is the
    difference between offering a scale and quietly deciding on one.
    """

    def test_the_refusal_carries_an_offer(self, client, oversized_version, monkeypatch):
        def never(*_a, **_k):
            raise AssertionError("nothing is sliced until the offer is accepted")

        monkeypatch.setattr(slicing, "slice_mesh", never)
        body = client.post(f"/printing/versions/{oversized_version}/slice").json()

        assert body["ok"] is False
        offer = body["scale_offer"]
        assert offer is not None
        assert 0 < offer["percent"] < 100
        assert len(offer["size"]) == 3

    def test_the_refusal_also_says_what_splitting_it_would_take(self, client, store, monkeypatch):
        """The third thing said about a model that will not fit, beside the scale
        offer and the quarter turn. It goes in `detail` because that is the one
        part of this reply a panel is certain to show, and what is asserted is
        that the route appends exactly what the module produced -- the wording
        itself is pinned where it is written, in `tests/test_print_fit.py`.
        """
        model = (300.0, 250.0, 200.0)

        async def go():
            project = await store.create_project("P")
            version = await store.add_version(
                project.id, "a cabinet", "result=1", ok=True, bbox=model
            )
            directory = Path(store.version_artifact_dir(version.id))
            (directory / "model.stl").write_bytes(b"\x00" * 84)
            await store.add_artifact(version.id, "stl", str(directory / "model.stl"))
            return version.id

        vid = asyncio.run(go())

        def never(*_a, **_k):
            raise AssertionError("nothing is sliced until the offer is accepted")

        monkeypatch.setattr(slicing, "slice_mesh", never)
        body = client.post(f"/printing/versions/{vid}/slice").json()

        assert body["ok"] is False
        expected = print_fit.split_sentence(
            print_fit.split_offer(model, printer_profile.build_volume({}))
        )
        assert body["detail"].endswith(expected)
        # The other two remedies are still there, unchanged in shape.
        assert body["scale_offer"] is not None

    def test_a_model_far_past_the_bed_is_told_nothing_about_splitting(
        self, client, oversized_version, monkeypatch
    ):
        """The desk lands far above the cap on the default bed. Past it the count
        stops being said, so the refusal reads exactly as it did before any of
        this existed and the scale offer is the only remedy standing."""

        def never(*_a, **_k):
            raise AssertionError("nothing is sliced until the offer is accepted")

        monkeypatch.setattr(slicing, "slice_mesh", never)
        body = client.post(f"/printing/versions/{oversized_version}/slice").json()

        assert body["ok"] is False
        assert "assembly" not in body["detail"].lower()
        assert body["scale_offer"] is not None

    def test_accepting_it_scales_the_job(self, client, oversized_version, monkeypatch):
        seen = {}

        def fake(_mesh, out_path, *, fit_to=None, rotate_degrees=0.0, **_kwargs):
            seen["fit_to"] = fit_to
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        body = client.post(f"/printing/versions/{oversized_version}/slice?scale_to_fit=true").json()

        assert body["ok"] is True
        assert body["scaled"] is True
        # Inside the bed, with room left for a skirt.
        volume = printer_profile.build_volume({})
        assert seen["fit_to"] == print_fit.scaled_target(volume)

    def test_a_scale_the_slicer_s_reach_limits_aims_at_the_model_s_own_box(
        self, client, store, monkeypatch
    ):
        """Aimed at the room of a 2000 mm bed, the slicer would scale this model as
        far as the room allows, which is past what it can fill."""
        user_settings.save({"printer_bed_width": 2000.0, "printer_bed_depth": 2000.0})

        async def go():
            project = await store.create_project("deck")
            version = await store.add_version(
                project.id, "a deck", "result=1", ok=True, bbox=(1600.0, 1400.0, 10.0)
            )
            directory = Path(store.version_artifact_dir(version.id))
            (directory / "model.stl").write_bytes(b"\x00" * 84)
            await store.add_artifact(version.id, "stl", str(directory / "model.stl"))
            return version.id

        version_id = asyncio.run(go())
        seen = {}

        def fake(_mesh, out_path, *, fit_to=None, **_kwargs):
            seen["fit_to"] = fit_to
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        body = client.post(f"/printing/versions/{version_id}/slice?scale_to_fit=true").json()

        assert body["scaled"] is True
        box = seen["fit_to"]
        assert math.hypot(box.width, box.depth) / 2 <= 1052
        assert box.width / box.depth == pytest.approx(1600 / 1400)

    def test_a_scale_asked_of_a_bed_with_no_room_is_refused_unsliced(
        self, client, oversized_version, monkeypatch
    ):
        # The skirt leaves a 10 mm bed nothing, so there is no size to scale to,
        # and the slicer would only be handed a target with a side of nothing.
        user_settings.save({"printer_bed_width": 10.0, "printer_bed_depth": 10.0})

        def never(*_a, **_k):
            raise AssertionError("nothing is sliced without a size to scale to")

        monkeypatch.setattr(slicing, "slice_mesh", never)
        body = client.post(f"/printing/versions/{oversized_version}/slice?scale_to_fit=true").json()

        assert body["ok"] is False
        assert body["scale_offer"] is None
        assert "at most 0 x 0 mm" in body["detail"]

    def test_the_turn_the_offer_assumed_is_the_turn_that_is_taken(
        self, client, turned_version, monkeypatch
    ):
        # The offered size is only true in one orientation. Without the turn the
        # slicer lays it the other way and fits each axis against the matching
        # one, so the print comes out smaller than the size that was agreed to.
        seen = {}

        def fake(_mesh, out_path, *, fit_to=None, rotate_degrees=0.0, **_kwargs):
            seen["fit_to"] = fit_to
            seen["rotate"] = rotate_degrees
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        offer = client.post(f"/printing/versions/{turned_version}/slice").json()["scale_offer"]
        client.post(f"/printing/versions/{turned_version}/slice?scale_to_fit=true")

        assert offer is not None
        assert seen["rotate"] == print_fit.QUARTER_TURN
        assert seen["fit_to"] == print_fit.scaled_target(printer_profile.build_volume({}))

    def test_a_model_that_fits_is_never_scaled(self, client, version_with_stl, monkeypatch):
        # Even when the flag is sent: the offer is what makes scaling legitimate,
        # and a model that fits was never offered one.
        seen = {}

        def fake(_mesh, out_path, *, fit_to=None, **_kwargs):
            seen["fit_to"] = fit_to
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        body = client.post(f"/printing/versions/{version_with_stl}/slice?scale_to_fit=true").json()

        assert body["ok"] is True
        assert body["scaled"] is False
        assert seen["fit_to"] is None

    def test_the_slicers_advice_reaches_the_caller(self, client, version_with_stl, monkeypatch):
        # It matters most on a scaled model, where the tool proposed the shape
        # that is now hard to print.
        def fake(_mesh, out_path, **_kwargs):
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(
                True, "", gcode_path=out_path, warning="print warning: Low bed adhesion"
            )

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        body = client.post(f"/printing/versions/{version_with_stl}/slice").json()
        assert "Low bed adhesion" in body["warning"]


class TestWhatTheMachineHasLeft:
    """One extra fact on the way into a confirmation dialog.

    Everything here is about it never becoming more than that: a printer that is
    off, absent or empty answers, and the print is still offered.
    """

    def test_no_address_is_an_answer_rather_than_an_error(self, client):
        body = client.get("/printing/filament").json()
        assert body["ok"] is False
        assert body["percent"] is None

    def test_a_printer_that_will_not_answer_is_reported_not_raised(self, client, monkeypatch):
        _configure()
        monkeypatch.setattr(
            printing,
            "fetch_status",
            lambda *a, **k: printing.StatusOutcome(False, "timeout: no answer"),
        )
        answer = client.get("/printing/filament")
        assert answer.status_code == 200
        assert answer.json()["ok"] is False

    def test_the_figure_comes_back_when_the_printer_gives_one(self, client, monkeypatch):
        _configure()
        monkeypatch.setattr(
            printing,
            "fetch_status",
            lambda *a, **k: printing.StatusOutcome(
                True,
                "",
                {"filament_percent": 98, "filament_loaded": True, "filament_colour": "#000000"},
            ),
        )
        body = client.get("/printing/filament").json()
        assert body["ok"] is True
        assert body["percent"] == 98
        assert body["colour"] == "#000000"
        # No capacity saved, so there is no honest way to say it in grams.
        assert body["grams_left"] is None

    def test_a_saved_capacity_turns_the_proportion_into_grams(self, client, monkeypatch):
        _configure()
        user_settings.save({"printer_cartridge_grams": 700.0})
        monkeypatch.setattr(
            printing,
            "fetch_status",
            lambda *a, **k: printing.StatusOutcome(
                True, "", {"filament_percent": 50, "filament_loaded": True}
            ),
        )
        body = client.get("/printing/filament").json()
        assert body["grams_left"] == 350.0
        assert body["cartridge_grams"] == 700.0

    def test_an_empty_machine_reports_no_figure(self, client, monkeypatch):
        # The printer keeps showing the last cartridge's number here, and it is
        # `parse_status` that refuses it -- this asserts the route carries the
        # refusal through rather than filling it back in.
        _configure()
        monkeypatch.setattr(
            printing,
            "fetch_status",
            lambda *a, **k: printing.StatusOutcome(
                True, "", {"filament_percent": None, "filament_loaded": False}
            ),
        )
        body = client.get("/printing/filament").json()
        assert body["percent"] is None
        assert body["loaded"] is False
        assert body["grams_left"] is None


class TestAJobIsForThePrinterItWasCutFor:
    """A job sliced under one profile must not be handed out under another.

    Before the profile was configurable this could not happen: "the mesh has not
    changed" implied "this job was built for this printer". It is the user's
    now, and the refusal for an oversized model ends by telling them to go and
    change it -- so correcting the bed and then sending is a sequence the
    product actively invites.
    """

    def _slice_it(self, client, version_id, monkeypatch):
        def fake(_mesh, out_path, *, profile=None, **_kwargs):
            Path(out_path).write_text("G28\n")
            # The real `slice_mesh` records this beside the job; the fake has to
            # as well, or this tests the fake rather than the rule.
            Path(out_path + slicing.PROFILE_SUFFIX).write_text(
                slicing.profile_fingerprint(profile or printer_profile.DEFAULT_PROFILE)
            )
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        assert client.post(f"/printing/versions/{version_id}/slice").json()["ok"] is True

    def test_the_download_refuses_a_job_cut_for_another_bed(
        self, client, version_with_stl, monkeypatch
    ):
        self._slice_it(client, version_with_stl, monkeypatch)
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 200

        user_settings.save({"printer_bed_width": 50.0, "printer_bed_depth": 50.0})

        answer = client.get(f"/printing/versions/{version_with_stl}/gcode")
        assert answer.status_code == 409
        assert "different printer" in answer.json()["detail"]

    def test_sending_refuses_it_too(self, client, version_with_stl, monkeypatch):
        # The route where it matters: those moves would run off the new bed.
        _configure()
        self._slice_it(client, version_with_stl, monkeypatch)
        user_settings.save({"printer_bed_width": 50.0, "printer_bed_depth": 50.0})

        sent = []
        monkeypatch.setattr(printing, "send_gcode", lambda *a, **k: sent.append(a))
        answer = client.post(f"/printing/versions/{version_with_stl}/send")

        assert answer.status_code == 409
        assert sent == []

    def test_re_slicing_makes_it_servable_again(self, client, version_with_stl, monkeypatch):
        self._slice_it(client, version_with_stl, monkeypatch)
        user_settings.save({"printer_bed_width": 50.0, "printer_bed_depth": 50.0})
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 409

        self._slice_it(client, version_with_stl, monkeypatch)
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 200

    def test_a_job_from_a_build_that_recorded_nothing_is_still_served(
        self, client, version_with_stl, monkeypatch
    ):
        # An upgrade must not re-slice everything for a mismatch nobody has
        # evidence of. An absent fingerprint is absence of evidence.
        def fake(_mesh, out_path, **_kwargs):
            Path(out_path).write_text("G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", fake)
        client.post(f"/printing/versions/{version_with_stl}/slice")
        user_settings.save({"printer_bed_width": 50.0, "printer_bed_depth": 50.0})

        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 200


class TestSending:
    def test_no_address_is_a_400(self, client, version_with_stl):
        assert client.post(f"/printing/versions/{version_with_stl}/send").status_code == 400

    def test_sending_before_slicing_is_a_409(self, client, version_with_stl):
        _configure()
        assert client.post(f"/printing/versions/{version_with_stl}/send").status_code == 409

    def test_the_sliced_file_is_what_is_sent(self, client, version_with_stl, monkeypatch):
        _configure()
        sent = {}

        def fake_send(address, gcode_path, **kwargs):
            sent["address"] = address
            sent["body"] = Path(gcode_path).read_bytes()
            sent["name"] = kwargs.get("name")
            return printing.PrintOutcome(True, "sent", bytes_sent=len(sent["body"]))

        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"G28\nG1 X1\n"))
        monkeypatch.setattr(printing, "send_gcode", fake_send)

        client.post(f"/printing/versions/{version_with_stl}/slice")
        body = client.post(f"/printing/versions/{version_with_stl}/send").json()

        assert body["ok"] is True
        assert sent["body"] == b"G28\nG1 X1\n"
        assert sent["address"] == "192.168.4.4"
        assert str(version_with_stl) in sent["name"]

    def test_an_unreachable_printer_keeps_its_reason(self, client, version_with_stl, monkeypatch):
        _configure()
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        monkeypatch.setattr(
            printing,
            "send_gcode",
            lambda *a, **k: printing.PrintOutcome(False, "unreachable: no route"),
        )
        client.post(f"/printing/versions/{version_with_stl}/slice")
        body = client.post(f"/printing/versions/{version_with_stl}/send").json()
        assert body["ok"] is False
        assert body["reason"] == "unreachable"


class TestWhatEachDeploymentOffers:
    """The capability answer is what the UI draws its buttons from."""

    def test_a_machine_with_a_printer_is_offered_both(self, client, monkeypatch):
        monkeypatch.setattr(slicing, "find_slicer", lambda: "/usr/bin/prusa-slicer")
        _configure()
        body = client.get("/printing/capability").json()
        assert (body["can_send"], body["can_download"]) == (True, True)
        assert body["mode"] == "auto"

    def test_a_deployment_with_no_address_is_offered_the_download(self, client, monkeypatch):
        """Which is every visitor to a build in a datacentre: it can slice, and
        it has no route to the network the printer is on."""
        monkeypatch.setattr(slicing, "find_slicer", lambda: "/usr/bin/prusa-slicer")
        body = client.get("/printing/capability").json()
        assert (body["can_send"], body["can_download"]) == (False, True)

    def test_no_slicer_is_offered_neither(self, client, monkeypatch):
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        _configure()
        body = client.get("/printing/capability").json()
        assert (body["can_send"], body["can_download"]) == (False, False)

    def test_download_mode_withholds_the_send(self, client, monkeypatch):
        monkeypatch.setattr(slicing, "find_slicer", lambda: "/usr/bin/prusa-slicer")
        monkeypatch.setattr(settings, "printing", "download")
        _configure()
        body = client.get("/printing/capability").json()
        assert (body["can_send"], body["can_download"]) == (False, True)


class TestTheModeIsEnforcedNotJustDisplayed:
    """Hiding a button is not a rule. Anything that can reach the port is told no."""

    def test_send_is_refused_in_download_mode(self, client, version_with_stl, monkeypatch):
        _configure()
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_with_stl}/slice")
        monkeypatch.setattr(settings, "printing", "download")
        response = client.post(f"/printing/versions/{version_with_stl}/send")
        assert response.status_code == 409
        assert "download" in response.json()["detail"].lower()

    def test_send_is_refused_when_printing_is_off(self, client, version_with_stl, monkeypatch):
        _configure()
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_with_stl}/slice")
        monkeypatch.setattr(settings, "printing", "off")
        response = client.post(f"/printing/versions/{version_with_stl}/send")
        assert response.status_code == 409
        assert "switched off" in response.json()["detail"]

    @pytest.mark.parametrize("configured", ["off", "download"])
    def test_the_connection_test_is_refused_outside_auto(self, client, monkeypatch, configured):
        """The only route that dials an address the *caller* supplies.

        Left ungated it is a way to open TCP connections across the deployment's
        own private network one address at a time, and to tell refused apart
        from timed out — on a build whose operator has switched printing off.
        """
        dialled = []
        monkeypatch.setattr(
            printing, "probe", lambda *a, **k: dialled.append(1) or printing.PrintOutcome(True, "")
        )
        monkeypatch.setattr(settings, "printing", configured)
        response = client.post("/printing/test", json={"address": "192.168.9.9"})
        assert response.status_code == 409
        assert dialled == []

    def test_the_connection_test_is_refused_where_no_address_can_be_saved(
        self, client, monkeypatch
    ):
        """Testing before saving is the point of the route; without saving there
        is no point left, only the dialling."""
        dialled = []
        monkeypatch.setattr(
            printing, "probe", lambda *a, **k: dialled.append(1) or printing.PrintOutcome(True, "")
        )
        monkeypatch.setattr(settings, "require_identity", True)
        response = client.post("/printing/test", json={"address": "192.168.9.9"})
        assert response.status_code == 409
        assert dialled == []

    def test_slicing_is_refused_when_printing_is_off(self, client, version_with_stl, monkeypatch):
        monkeypatch.setattr(settings, "printing", "off")
        assert client.post(f"/printing/versions/{version_with_stl}/slice").status_code == 409

    def test_the_download_is_refused_when_printing_is_off(
        self, client, version_with_stl, monkeypatch
    ):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_with_stl}/slice")
        monkeypatch.setattr(settings, "printing", "off")
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 409


class TestDownloadingTheJob:
    """The half that works from anywhere, including from a datacentre."""

    def test_it_serves_the_file_the_slice_produced(self, client, version_with_stl, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"G28\nG1 X1 Y1\n"))
        client.post(f"/printing/versions/{version_with_stl}/slice")
        response = client.get(f"/printing/versions/{version_with_stl}/gcode")
        assert response.status_code == 200
        # The same bytes `/send` would have sent, so what is downloaded and what
        # would be printed cannot drift apart.
        assert response.content == b"G28\nG1 X1 Y1\n"

    def test_it_arrives_as_a_named_attachment(self, client, version_with_stl, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_with_stl}/slice")
        response = client.get(f"/printing/versions/{version_with_stl}/gcode")
        assert "attachment" in response.headers["content-disposition"]
        assert f"model_{version_with_stl}.gcode" in response.headers["content-disposition"]

    def test_downloading_before_slicing_is_a_409(self, client, version_with_stl):
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 409

    def test_it_needs_no_printer_address(self, client, version_with_stl, monkeypatch):
        """The point of it: there is no address on a hosted build and never will be."""
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_with_stl}/slice")
        assert not user_settings.load().get("printer_address")
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 200

    def test_a_version_without_a_mesh_is_a_404(self, client, version_without_stl):
        assert client.get(f"/printing/versions/{version_without_stl}/gcode").status_code == 404


class TestAnAddressLeftOverFromALocalLaunch:
    """`require_identity` refuses a settings *write*; it does not remove one.

    It is a launch decision, so one data directory can be started locally, have
    a printer saved into it, and then be started hosted. The address is then a
    device on whoever ran it locally's network — and the people using the hosted
    build are not on that network. Sending to it is the one outcome nobody
    wants, and "a settings write is refused" does not prevent it.
    """

    @pytest.fixture
    def hosted(self, tmp_path, monkeypatch):
        store = Store(db_path=tmp_path / "h.sqlite", artifacts_dir=tmp_path / "h-artifacts")

        async def seed():
            await store.init()
            project = await store.create_project("P", owner="someone")
            version = await store.add_version(project.id, "x", "code", True, owner="someone")
            directory = Path(store.version_artifact_dir(version.id))
            (directory / "model.stl").write_bytes(b"\x00" * 84)
            await store.add_artifact(
                version.id, "stl", str(directory / "model.stl"), owner="someone"
            )
            return version.id

        version_id = asyncio.run(seed())
        # Saved while the build was still local. This is how it gets there.
        _configure()
        monkeypatch.setattr(settings, "require_identity", True)
        monkeypatch.setattr(slicing, "find_slicer", lambda: "/usr/bin/prusa-slicer")
        register_principal_resolver(lambda _request: Principal("someone"))
        try:
            with TestClient(create_app(store=store), headers=ACT) as client:
                yield client, version_id
        finally:
            _unregister()

    def test_the_capability_reports_the_address_and_still_refuses_to_send(self, hosted):
        client, _ = hosted
        body = client.get("/printing/capability").json()
        assert body["printer_configured"] is True, "the address really is on disk"
        assert body["can_send"] is False
        assert body["can_download"] is True
        # Without this the UI cannot tell a hosted build from somebody's laptop
        # before they have set an address: the other fields are identical, and
        # only one of those readers has something to go and fix.
        assert body["can_configure"] is False

    def test_a_build_that_accepts_settings_says_an_address_can_be_recorded(self, client):
        assert client.get("/printing/capability").json()["can_configure"] is True

    def test_the_send_route_says_the_same_thing(self, hosted, monkeypatch):
        """The gates must not disagree inside one process.

        An earlier shape of this had `/test` consulting `require_identity` while
        the capability answer and `/send` did not, so one build told a visitor
        both that no address was stored and that it would send to one.
        """
        client, version_id = hosted
        sent = []
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        monkeypatch.setattr(
            printing,
            "send_gcode",
            lambda *a, **k: sent.append(1) or printing.PrintOutcome(True, "sent"),
        )
        client.post(f"/printing/versions/{version_id}/slice")
        response = client.post(f"/printing/versions/{version_id}/send")
        assert response.status_code == 409
        assert sent == [], "nothing may reach a printer on somebody else's network"

    def test_the_download_still_works(self, hosted, monkeypatch):
        """The half that was the point of this: a visitor still gets their job."""
        client, version_id = hosted
        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"G28\n"))
        client.post(f"/printing/versions/{version_id}/slice")
        assert client.get(f"/printing/versions/{version_id}/gcode").status_code == 200

    def test_forgetting_the_address_answers_rather_than_erroring(self, hosted):
        """The recovery path from exactly this situation must not be a 500."""
        client, _ = hosted
        response = client.delete("/printing/address")
        assert response.status_code == 409
        assert response.json()["detail"]


class TestTheJobMustMatchTheModel:
    """A file being present is not the same as it being a file for this shape."""

    def test_a_fresh_job_is_served(self, client, version_with_stl, monkeypatch):
        """The control: the check must not refuse a job that is current."""
        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"; current\nG28\n"))
        client.post(f"/printing/versions/{version_with_stl}/slice")
        assert client.get(f"/printing/versions/{version_with_stl}/gcode").status_code == 200

    def test_gcode_older_than_the_mesh_is_refused(self, client, store, version_with_stl):
        """A rerun rewrites the mesh in place and never touches the sliced job."""
        artifact = asyncio.run(store.get_artifact(version_with_stl, "stl"))
        directory = Path(artifact.path).parent
        gcode = directory / printing_routes.GCODE_NAME
        gcode.write_bytes(b"; sliced from the previous shape\nG28\n")
        os.utime(gcode, (1, 1))  # older than the mesh beside it

        response = client.get(f"/printing/versions/{version_with_stl}/gcode")
        assert response.status_code == 409
        assert "changed since it was sliced" in response.json()["detail"]

    def test_send_refuses_a_stale_job_too(self, client, store, version_with_stl, monkeypatch):
        _configure()
        sent = []
        monkeypatch.setattr(
            printing,
            "send_gcode",
            lambda *a, **k: sent.append(1) or printing.PrintOutcome(True, "sent"),
        )
        artifact = asyncio.run(store.get_artifact(version_with_stl, "stl"))
        gcode = Path(artifact.path).parent / printing_routes.GCODE_NAME
        gcode.write_bytes(b"; sliced from the previous shape\nG28\n")
        os.utime(gcode, (1, 1))

        assert client.post(f"/printing/versions/{version_with_stl}/send").status_code == 409
        assert sent == []


class TestForgettingTheAddress:
    def test_it_removes_the_saved_value(self, client):
        _configure()
        assert client.delete("/printing/address").status_code == 200
        assert not user_settings.load().get("printer_address")

    def test_forgetting_when_there_is_nothing_saved_is_not_an_error(self, client):
        assert client.delete("/printing/address").status_code == 200


class TestOwnership:
    """The scoped store is this router's only gate on whose model gets printed."""

    @pytest.fixture
    def hosted(self, tmp_path):
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

        async def seed():
            await store.init()
            project = await store.create_project("A's part", owner="user-a")
            version = await store.add_version(project.id, "make it", "code", True, owner="user-a")
            directory = Path(store.version_artifact_dir(version.id))
            (directory / "model.stl").write_bytes(b"\x00" * 84)
            await store.add_artifact(
                version.id, "stl", str(directory / "model.stl"), owner="user-a"
            )
            return version.id

        version_id = asyncio.run(seed())
        register_principal_resolver(lambda request: Principal(request.headers.get(WHO, "nobody")))
        try:
            with TestClient(create_app(store=store), headers=ACT) as client:
                yield client, version_id
        finally:
            _unregister()

    def test_the_owner_can_slice_their_own_version(self, hosted, monkeypatch):
        client, version_id = hosted
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        response = client.post(f"/printing/versions/{version_id}/slice", headers={WHO: "user-a"})
        assert response.status_code == 200
        assert response.json()["ok"] is True

    def test_someone_else_cannot_slice_it(self, hosted, monkeypatch):
        client, version_id = hosted
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        response = client.post(f"/printing/versions/{version_id}/slice", headers={WHO: "user-b"})
        assert response.status_code == 404

    def test_someone_else_cannot_download_its_gcode(self, hosted, monkeypatch):
        """The download needs no address, so the scoped lookup is its only gate."""
        client, version_id = hosted
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_id}/slice", headers={WHO: "user-a"})
        assert (
            client.get(
                f"/printing/versions/{version_id}/gcode", headers={WHO: "user-a"}
            ).status_code
            == 200
        )
        assert (
            client.get(
                f"/printing/versions/{version_id}/gcode", headers={WHO: "user-b"}
            ).status_code
            == 404
        )

    def test_someone_else_cannot_send_it(self, hosted, monkeypatch):
        client, version_id = hosted
        _configure()
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        monkeypatch.setattr(
            printing, "send_gcode", lambda *a, **k: printing.PrintOutcome(True, "sent")
        )
        client.post(f"/printing/versions/{version_id}/slice", headers={WHO: "user-a"})
        # Sliced and on disk -- the only thing standing between user-b and it is
        # the scoped lookup, which is the point of the test.
        response = client.post(f"/printing/versions/{version_id}/send", headers={WHO: "user-b"})
        assert response.status_code == 404


def _version_in_pieces(store, sizes, names=None):
    """A version built in parts, each part's STL a box of the size given.

    Its assembled box is past the default bed on purpose: a model built in
    parts is assembled at full size, and that box says nothing about whether
    its parts share one plate.
    """

    async def go():
        project = await store.create_project("P")
        parts = None
        if names is not None:
            parts = [{"index": i, "name": n, "path": [n]} for i, n in enumerate(names)]
        version = await store.add_version(
            project.id, "a shelf", "result=1", ok=True, bbox=(1100.0, 600.0, 450.0), parts=parts
        )
        directory = Path(store.version_artifact_dir(version.id))
        for n, size in enumerate(sizes):
            piece = box_stl(directory / f"model_p{n}.stl", (n * 400.0, 0.0, 0.0), size)
            await store.add_artifact(version.id, "stl", piece)
        return version.id

    return asyncio.run(go())


@pytest.fixture
def version_in_two_pieces(store):
    return _version_in_pieces(store, [(80, 60, 30), (50, 40, 10)], names=["base", "lid"])


def _pieces(store, version_id) -> list[Path]:
    artifacts = asyncio.run(store.list_artifacts(version_id))
    return [Path(a.path) for a in sorted(artifacts, key=lambda a: a.part) if a.kind == "stl"]


def _plate_objects(plate: str) -> list[str]:
    with zipfile.ZipFile(plate) as archive:
        root = ElementTree.fromstring(archive.read("3D/3dmodel.model"))
    return [o.get("name") for o in root.iter() if o.tag.endswith("}object")]


def _must_not_run(*args, **kwargs):
    raise AssertionError("the slicer was reached")


class TestAModelInParts:
    """A version built in parts prints as a plate holding one of each part."""

    def test_it_slices_once_as_a_plate_kept_where_it_was_laid_out(
        self, client, store, version_in_two_pieces, monkeypatch
    ):
        seen = []

        def run(mesh_path, out_path, **kwargs):
            seen.append((Path(mesh_path).suffix, _plate_objects(mesh_path), kwargs))
            Path(out_path).write_bytes(b"; plate\nG28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)
        response = client.post(f"/printing/versions/{version_in_two_pieces}/slice")

        assert response.status_code == 200 and response.json()["ok"] is True
        assert response.json()["scaled"] is False
        [(suffix, objects, kwargs)] = seen
        assert (suffix, objects) == (".3mf", ["base", "lid"])
        assert kwargs["arrange"] is False
        assert kwargs.get("fit_to") is None and not kwargs.get("rotate_degrees")
        assert kwargs.get("center") is None
        gcode = _pieces(store, version_in_two_pieces)[0].parent / printing_routes.GCODE_NAME
        assert gcode.read_bytes() == b"; plate\nG28\n"

    def test_its_job_downloads(self, client, version_in_two_pieces, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"; plate\nG28\n"))
        client.post(f"/printing/versions/{version_in_two_pieces}/slice")

        response = client.get(f"/printing/versions/{version_in_two_pieces}/gcode")
        assert response.status_code == 200
        assert response.content == b"; plate\nG28\n"

    def test_parts_without_names_are_numbered(self, client, store, monkeypatch):
        version_id = _version_in_pieces(store, [(80, 60, 30), (50, 40, 10)])
        seen = []

        def run(mesh_path, out_path, **_kwargs):
            seen.append(_plate_objects(mesh_path))
            Path(out_path).write_bytes(b"G28\n")
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)
        client.post(f"/printing/versions/{version_id}/slice")
        assert seen == [["part 1", "part 2"]]

    def test_a_part_the_build_did_not_label_is_named_by_its_number_from_one(
        self, client, store, monkeypatch
    ):
        """An unlabelled part is recorded counting from zero, so passing the recorded
        name through would name the part before the one that does not fit."""
        version_id = _version_in_pieces(
            store, [(80, 60, 30), (50, 40, 250)], names=["part0", "part1"]
        )
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        detail = client.post(f"/printing/versions/{version_id}/slice").json()["detail"]

        assert detail.startswith("part 2 is 250 mm tall")

    def test_parts_that_cannot_share_a_plate_never_reach_the_slicer(
        self, client, store, monkeypatch
    ):
        version_id = _version_in_pieces(
            store, [(80, 60, 30), (300, 250, 10)], names=["base", "top"]
        )
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is False and body["slicer_missing"] is False
        assert "top" in body["detail"] and "300" in body["detail"]

    def test_a_plate_is_not_scaled(self, client, version_in_two_pieces, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)
        response = client.post(
            f"/printing/versions/{version_in_two_pieces}/slice", params={"scale_to_fit": "true"}
        )
        assert response.status_code == 409
        assert "real size" in response.json()["detail"]

    def test_a_part_missing_from_disk_is_not_printed_without_it(
        self, client, store, version_in_two_pieces, monkeypatch
    ):
        _pieces(store, version_in_two_pieces)[1].unlink()
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)
        response = client.post(f"/printing/versions/{version_in_two_pieces}/slice")
        assert response.status_code == 404

    def test_a_part_missing_from_disk_is_named_with_a_way_forward(
        self, client, store, version_in_two_pieces, monkeypatch
    ):
        """Re-running a model in parts is refused, so the refusal cannot send
        anyone there."""
        _pieces(store, version_in_two_pieces)[1].unlink()
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        detail = client.post(f"/printing/versions/{version_in_two_pieces}/slice").json()["detail"]

        assert "lid" in detail and "Building it again" in detail
        assert "Re-run" not in detail

    def test_a_model_in_parts_with_no_stl_files_is_not_sent_to_re_run(self, client, store):
        """A build can be asked for without STL files; it is still in parts."""

        async def go():
            project = await store.create_project("P")
            version = await store.add_version(project.id, "a shelf", "result=1", ok=True)
            directory = Path(store.version_artifact_dir(version.id))
            for n in range(2):
                (directory / f"model_p{n}.glb").write_bytes(b"glb")
                await store.add_artifact(version.id, "glb", str(directory / f"model_p{n}.glb"))
            return version.id

        version_id = asyncio.run(go())

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 404
        assert "Building it again" in response.json()["detail"]
        assert "Re-run" not in response.json()["detail"]

    def test_a_model_only_its_record_says_is_in_parts_is_sent_to_build_again(self, client, store):
        """Two parts named, no STL file, and one file of another kind: only the
        names say it is in parts, which re-running is refused for."""

        async def go():
            project = await store.create_project("P")
            parts = [{"index": i, "name": n, "path": [n]} for i, n in enumerate(["base", "lid"])]
            version = await store.add_version(project.id, "a box", "result=1", ok=True, parts=parts)
            glb = Path(store.version_artifact_dir(version.id)) / "model.glb"
            glb.write_bytes(b"glb")
            await store.add_artifact(version.id, "glb", str(glb))
            return version.id

        version_id = asyncio.run(go())

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 404
        assert "Building it again" in response.json()["detail"]

    def test_it_is_laid_out_on_the_saved_bed(self, client, version_in_two_pieces, monkeypatch):
        """Both parts fit the default bed side by side and the saved one only in
        two rows, which overrun it. Not asked for plates, so refused as before."""
        user_settings.save({"printer_bed_width": 100.0, "printer_bed_depth": 100.0})
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        body = client.post(f"/printing/versions/{version_in_two_pieces}/slice").json()

        assert body["ok"] is False
        assert "100 x 100 mm" in body["detail"] and "plates" not in body

    def test_a_print_on_one_plate_answers_as_it_always_did(
        self, client, version_in_two_pieces, monkeypatch
    ):
        """Regression guard: a caller reading one plate's answer -- the platform's
        print panel among them -- sees no field it did not see before, asked for
        plates or not."""
        monkeypatch.setattr(slicing, "slice_mesh", _slices())

        for params in ({}, {"plates": "true"}):
            body = client.post(
                f"/printing/versions/{version_in_two_pieces}/slice", params=params
            ).json()
            assert set(body) == {"ok", "detail", "slicer_missing", "stats", "warning", "scaled"}

    def _sliced_then_one_part_changed(self, client, store, version_id, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{version_id}/slice")
        first, second = _pieces(store, version_id)
        gcode = first.parent / printing_routes.GCODE_NAME
        # The job is newer than the first part and older than the second.
        os.utime(first, (1000, 1000))
        os.utime(gcode, (2000, 2000))
        os.utime(second, (3000, 3000))

    def test_a_job_older_than_any_part_is_refused(
        self, client, store, version_in_two_pieces, monkeypatch
    ):
        self._sliced_then_one_part_changed(client, store, version_in_two_pieces, monkeypatch)
        response = client.get(f"/printing/versions/{version_in_two_pieces}/gcode")
        assert response.status_code == 409
        assert "changed since it was sliced" in response.json()["detail"]

    def test_send_refuses_it_too(self, client, store, version_in_two_pieces, monkeypatch):
        self._sliced_then_one_part_changed(client, store, version_in_two_pieces, monkeypatch)
        _configure()
        sent = []
        monkeypatch.setattr(
            printing,
            "send_gcode",
            lambda *a, **k: sent.append(1) or printing.PrintOutcome(True, "sent"),
        )
        response = client.post(f"/printing/versions/{version_in_two_pieces}/send")
        assert response.status_code == 409
        assert "changed since it was sliced" in response.json()["detail"]
        assert sent == []


PLATES = {"plates": "true"}


def _plate_jobs(store, version_id) -> list[str]:
    folder = _pieces(store, version_id)[0].parent
    return sorted(p.name for p in folder.glob("print*.gcode"))


class TestAKitOnSeveralPlates:
    """Parts that overflow one plate print as several, each a job of its own."""

    @pytest.fixture
    def kit(self, store):
        """Two parts that share the default bed but not a 100 mm one."""
        user_settings.save({"printer_bed_width": 100.0, "printer_bed_depth": 100.0})
        return _version_in_pieces(store, [(80, 60, 30), (50, 40, 10)], names=["base", "lid"])

    @staticmethod
    def _numbered(seen):
        def run(mesh_path, out_path, **kwargs):
            seen.append((Path(mesh_path).suffix, _plate_objects(mesh_path), kwargs))
            _leave_job(out_path, f"; plate {len(seen)}\n".encode(), kwargs.get("profile"))
            return slicing.SliceOutcome(True, "", gcode_path=out_path, stats={"n": len(seen)})

        return run

    def test_each_plate_is_sliced_and_together_they_hold_every_part_once(
        self, client, store, kit, monkeypatch
    ):
        seen = []
        monkeypatch.setattr(slicing, "slice_mesh", self._numbered(seen))

        body = client.post(f"/printing/versions/{kit}/slice", params=PLATES).json()

        assert body["ok"] is True and body["stats"] == {} and body["scaled"] is False
        assert "2 plates" in body["detail"]
        assert [(s, objects) for s, objects, _ in seen] == [(".3mf", ["base"]), (".3mf", ["lid"])]
        assert all(kwargs["arrange"] is False for _, _, kwargs in seen)
        assert [(p["plate"], p["parts"], p["stats"]) for p in body["plates"]] == [
            (1, ["base"], {"n": 1}),
            (2, ["lid"], {"n": 2}),
        ]
        assert _plate_jobs(store, kit) == ["print-plate-1-of-2.gcode", "print-plate-2-of-2.gcode"]

    def test_each_plate_downloads_when_asked_for_by_number(self, client, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", self._numbered([]))
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)

        second = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 2})
        unasked = client.get(f"/printing/versions/{kit}/gcode")
        past = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 3})

        assert second.status_code == 200 and second.content == b"; plate 2\n"
        assert "plate_2_of_2" in second.headers["content-disposition"]
        assert unasked.status_code == 409 and "2 plates" in unasked.json()["detail"]
        assert "plate=1" in unasked.json()["detail"]
        assert past.status_code == 404 and "no plate 3" in past.json()["detail"]

    def test_the_plate_asked_for_is_the_one_sent(self, client, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", self._numbered([]))
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        _configure()
        sent = []

        def send(_address, path, name):
            sent.append((Path(path).read_bytes(), name))
            return printing.PrintOutcome(True, "sent")

        monkeypatch.setattr(printing, "send_gcode", send)

        unasked = client.post(f"/printing/versions/{kit}/send")
        asked = client.post(f"/printing/versions/{kit}/send", params={"plate": 1})

        assert unasked.status_code == 409
        assert asked.status_code == 200
        assert sent == [(b"; plate 1\n", f"cadless-{kit}-plate-1")]

    def test_a_plate_the_slicer_refuses_keeps_the_earlier_print(
        self, client, store, kit, monkeypatch
    ):
        user_settings.save({"printer_bed_width": 210.0, "printer_bed_depth": 200.0})
        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"; one plate\n"))
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        user_settings.save({"printer_bed_width": 100.0, "printer_bed_depth": 100.0})
        calls = []

        def second_refused(mesh_path, out_path, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                return slicing.SliceOutcome(False, "The slicer refused this model: no.")
            _leave_job(out_path, b"; new\n", kwargs.get("profile"))
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", second_refused)

        body = client.post(f"/printing/versions/{kit}/slice", params=PLATES).json()

        assert body["ok"] is False and body["detail"].startswith("Plate 2 of 2 was not sliced")
        assert _plate_jobs(store, kit) == [printing_routes.GCODE_NAME]

    def test_a_print_replaces_the_other_kind_whole(self, client, store, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        assert len(_plate_jobs(store, kit)) == 2

        user_settings.save({"printer_bed_width": 210.0, "printer_bed_depth": 200.0})
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        assert _plate_jobs(store, kit) == [printing_routes.GCODE_NAME]

        user_settings.save({"printer_bed_width": 100.0, "printer_bed_depth": 100.0})
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        assert _plate_jobs(store, kit) == ["print-plate-1-of-2.gcode", "print-plate-2-of-2.gcode"]

    def test_a_set_short_of_a_plate_is_not_handed_over(self, client, store, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        (_pieces(store, kit)[0].parent / "print-plate-2-of-2.gcode").unlink()

        response = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1})

        assert response.status_code == 409 and "Slice it again" in response.json()["detail"]

    def test_a_plate_older_than_a_part_is_refused(self, client, store, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        folder = _pieces(store, kit)[0].parent
        os.utime(folder / "print-plate-2-of-2.gcode", (1000, 1000))

        response = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 2})

        assert response.status_code == 409
        assert "changed since it was sliced" in response.json()["detail"]

    def test_a_caller_not_asking_for_plates_is_refused_as_before(
        self, client, store, kit, monkeypatch
    ):
        """The platform's panel and older callers know of one job only."""
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        body = client.post(f"/printing/versions/{kit}/slice").json()

        assert body["ok"] is False and "need more than one plate" in body["detail"]
        assert "plates" not in body
        assert _plate_jobs(store, kit) == []

    def test_plates_cut_for_another_printer_are_refused(self, client, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        assert client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1}).status_code == 200

        user_settings.save({"printer_bed_width": 100.0, "printer_bed_depth": 99.0})

        answer = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1})
        assert answer.status_code == 409 and "different printer" in answer.json()["detail"]

    def test_a_one_plate_job_beside_a_set_is_not_handed_over(self, client, store, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        (_pieces(store, kit)[0].parent / printing_routes.GCODE_NAME).write_bytes(b"G28\n")

        stray = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1})
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        again = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1})

        assert stray.status_code == 409 and "Slice it again" in stray.json()["detail"]
        assert again.status_code == 200

    def test_a_link_in_place_of_a_plate_is_not_a_plate(self, client, store, kit, monkeypatch):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        folder = _pieces(store, kit)[0].parent
        elsewhere = folder / "elsewhere.gcode"
        (folder / "print-plate-2-of-2.gcode").replace(elsewhere)
        (folder / "print-plate-2-of-2.gcode").symlink_to(elsewhere)

        response = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1})

        assert response.status_code == 409 and "Slice it again" in response.json()["detail"]

    def test_the_plates_share_one_byte_cap(self, client, store, kit, monkeypatch):
        monkeypatch.setattr(settings, "slicer_max_bytes", 100)
        given = []

        def run(_mesh, out_path, *, profile=None, max_bytes=None, timeout=None, **_kwargs):
            given.append((max_bytes, timeout))
            _leave_job(out_path, b"x" * 60, profile)
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)

        body = client.post(f"/printing/versions/{kit}/slice", params=PLATES).json()

        assert [cap for cap, _ in given] == [100, 40]
        assert all(t <= slicing.DEFAULT_TIMEOUT for _, t in given)
        assert body["ok"] is True

    def test_a_print_past_the_byte_cap_stops_and_keeps_nothing(
        self, client, store, kit, monkeypatch
    ):
        monkeypatch.setattr(settings, "slicer_max_bytes", 50)
        calls = []

        def run(_mesh, out_path, *, profile=None, **_kwargs):
            calls.append(1)
            _leave_job(out_path, b"x" * 60, profile)
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)

        body = client.post(f"/printing/versions/{kit}/slice", params=PLATES).json()

        assert calls == [1]
        assert body["ok"] is False and body["detail"].startswith("Plate 2 of 2 was not sliced")
        assert "together passed the 50-byte cap" in body["detail"]
        assert _plate_jobs(store, kit) == []

    def test_the_plates_share_one_deadline(self, client, kit, monkeypatch):
        monkeypatch.setattr(printing_routes, "PLATES_DEADLINE_SECS", 50.0)
        given = []

        def run(_mesh, out_path, *, profile=None, timeout=None, **_kwargs):
            given.append(timeout)
            _leave_job(out_path, b"G28\n", profile)
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)

        client.post(f"/printing/versions/{kit}/slice", params=PLATES)

        assert len(given) == 2 and all(0 < t <= 50.0 for t in given)

    def test_a_slice_kept_waiting_for_the_gate_is_told_to_come_back(self, client, kit, monkeypatch):
        class Held(asyncio.Lock):
            async def acquire(self):
                # Bounded, so a wait the route does not bound fails rather than hangs.
                await asyncio.wait_for(asyncio.Event().wait(), 5.0)

        monkeypatch.setattr(printing_routes, "GATE_WAIT_SECS", 0.05)
        client.app.state.slice_gate = Held()
        # What a print of several plates marks while it holds the gate.
        client.app.state.slicing_plates = True
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{kit}/slice", params=PLATES)

        assert response.status_code == 503 and "busy" in response.json()["detail"]

    def test_a_slice_behind_one_that_is_not_a_print_of_plates_queues(
        self, client, version_in_two_pieces, monkeypatch
    ):
        """Held past the bounded wait by an ordinary slice, it waits its turn."""

        class Slow(asyncio.Lock):
            async def acquire(self):
                await asyncio.sleep(0.3)
                return await super().acquire()

        monkeypatch.setattr(printing_routes, "GATE_WAIT_SECS", 0.05)
        client.app.state.slice_gate = Slow()
        monkeypatch.setattr(slicing, "slice_mesh", _slices())

        response = client.post(f"/printing/versions/{version_in_two_pieces}/slice", params=PLATES)

        assert response.status_code == 200 and response.json()["ok"] is True

    def test_a_plate_that_cannot_be_moved_in_keeps_the_earlier_print(
        self, client, store, kit, monkeypatch
    ):
        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"; earlier\n"))
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        folder = _pieces(store, kit)[0].parent
        earlier = {name: (folder / name).read_bytes() for name in _plate_jobs(store, kit)}
        assert len(earlier) == 2
        real = os.replace

        def second_fails(src, dst, *args, **kwargs):
            if str(src).endswith("plate-2.gcode"):
                raise OSError("the disk refused")
            return real(src, dst, *args, **kwargs)

        monkeypatch.setattr(slicing, "slice_mesh", _slices(b"; new\n"))
        monkeypatch.setattr(printing_routes.os, "replace", second_fails)

        body = client.post(f"/printing/versions/{kit}/slice", params=PLATES).json()

        assert body["ok"] is False
        assert {name: (folder / name).read_bytes() for name in _plate_jobs(store, kit)} == earlier

    def test_the_plates_are_cut_inside_the_version_s_directory(
        self, client, store, kit, monkeypatch
    ):
        # So the jobs are moved into place by a rename on one filesystem.
        homes = []

        def run(mesh_path, out_path, **kwargs):
            homes.append(Path(mesh_path).parent.parent)
            _leave_job(out_path, b"G28\n", kwargs.get("profile"))
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        assert homes == [_pieces(store, kit)[0].parent] * 2

    def test_a_print_of_plates_marks_the_gate_while_it_holds_it(self, client, kit, monkeypatch):
        seen = []

        def run(_mesh, out_path, *, profile=None, **_kwargs):
            seen.append(client.app.state.slicing_plates)
            _leave_job(out_path, b"G28\n", profile)
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)

        client.post(f"/printing/versions/{kit}/slice", params=PLATES)

        assert seen == [True, True]
        assert client.app.state.slicing_plates is False

    def test_a_plate_stopped_at_what_is_left_of_the_cap_names_the_print_s_cap(
        self, client, kit, monkeypatch
    ):
        monkeypatch.setattr(settings, "slicer_max_bytes", 100)

        def run(_mesh, out_path, *, profile=None, max_bytes=None, **_kwargs):
            if max_bytes < 100:
                return slicing.SliceOutcome(
                    False,
                    f"The slicer stopped: its G-code passed the {max_bytes}-byte cap this "
                    "deployment holds it to (CADLESS_SLICER_MAX_BYTES).",
                )
            _leave_job(out_path, b"x" * 60, profile)
            return slicing.SliceOutcome(True, "", gcode_path=out_path)

        monkeypatch.setattr(slicing, "slice_mesh", run)

        detail = client.post(f"/printing/versions/{kit}/slice", params=PLATES).json()["detail"]

        assert "together passed the 100-byte cap" in detail and "40-byte" not in detail

    def test_a_plate_removed_while_it_is_read_is_sliced_again(
        self, client, store, kit, monkeypatch
    ):
        monkeypatch.setattr(slicing, "slice_mesh", _slices())
        client.post(f"/printing/versions/{kit}/slice", params=PLATES)
        listed = printing_routes._jobs

        def listed_then_gone(directory):
            paths = listed(directory)
            os.remove(paths[0])
            return paths

        monkeypatch.setattr(printing_routes, "_jobs", listed_then_gone)

        response = client.get(f"/printing/versions/{kit}/gcode", params={"plate": 1})

        assert response.status_code == 409 and "replaced" in response.json()["detail"]


def test_only_old_plate_scratch_directories_are_removed(tmp_path):
    version = tmp_path / "7"
    old, fresh, other = (version / n for n in (".cadless-plate-a", ".cadless-plate-b", "keep"))
    for d in (old, fresh, other):
        d.mkdir(parents=True)
        (d / "plate-1.3mf").write_bytes(b"x")
    target = tmp_path / "target"
    target.mkdir()
    link = version / ".cadless-plate-link"
    link.symlink_to(target)
    os.utime(link, (1000, 1000), follow_symlinks=False)
    os.utime(target, (1000, 1000))
    os.utime(old, (1000, 1000))
    os.utime(other, (1000, 1000))

    removed = printing_routes.remove_plate_leftovers(str(tmp_path), 3600)

    assert removed == [str(old)]
    assert not old.exists() and fresh.exists() and other.exists() and target.exists()


def _cut_before(store, version_id) -> None:
    """A job on disk, newer than every part: one a slice before this check left."""
    pieces = _pieces(store, version_id)
    gcode = pieces[0].parent / printing_routes.GCODE_NAME
    gcode.write_bytes(b"G28\n")
    for piece in pieces:
        os.utime(piece, (1000, 1000))
    os.utime(gcode, (2000, 2000))


def _catalog_step(store, root: Path, stl: int, glb: int, names: list[str] | None) -> int:
    """Load a catalog item of one step holding ``stl`` STL and ``glb`` glb files
    and return its version's id.

    Written under the root the build loads at startup, as an item shipped with
    it is: one that root does not hold is shown only as an unverified preview,
    and refused printing before its files are counted. The loader refuses a
    step whose formats hold files for unequal numbers of parts, so it loads as
    many of each as the shorter holds, and the rest are recorded after it, as an
    earlier release, which loaded such a step, left them."""
    house = settings.catalog_root / "parts" / "parts-item"
    (house / "steps").mkdir(parents=True)
    (house / "artifacts").mkdir()
    (house / "steps" / "01.py").write_text("result = 1\n")
    loaded = min(stl, glb)
    artifacts = {}
    for kind in ("stl", "glb"):
        for n in range(loaded):
            rel = f"artifacts/{kind}{n}.{kind}"
            if kind == "stl":
                box_stl(house / rel, (n * 100.0, 0.0, 0.0), (40, 30, 20))
            else:
                (house / rel).write_bytes(b"glb")
            artifacts[kind if n == 0 else f"{kind}:{n}"] = rel
    step = {"index": 1, "instruction": "parts", "code": "steps/01.py", "artifacts": artifacts}
    if names is not None:
        step["parts"] = names
    (house / "manifest.json").write_text(
        json.dumps({"id": "parts-item", "name": "Parts", "steps": [step]})
    )

    async def go():
        await store.init()
        project_id = await load_house(store, Ledger(root / "ledger.json"), house)
        (version,) = await store.list_versions(project_id)
        kept = Path(store.version_artifact_dir(version.id))
        for kind, count in (("stl", stl), ("glb", glb)):
            for n in range(loaded, count):
                later = kept / f"later_{kind}{n}.{kind}"
                if kind == "stl":
                    box_stl(later, (n * 100.0, 0.0, 0.0), (40, 30, 20))
                else:
                    later.write_bytes(b"glb")
                await store.add_artifact(version.id, kind, str(later))
        return version.id

    return asyncio.run(go())


class TestEveryPartOrNone:
    """A version whose parts are not one STL file each is not printed at all.

    Its record and its files can disagree. A clone that lost an STL file kept
    every part's name and only the files it found, and a package can carry
    fewer STL files than its other files hold parts.
    """

    def _three_parts_two_files(self, store):
        # What such a clone left: three parts named, the lost part's file not copied.
        return _version_in_pieces(
            store, [(80, 60, 30), (50, 40, 10)], names=["base", "lid", "hinge"]
        )

    def test_a_clone_that_lost_a_part_file_is_not_sliced(self, client, store, monkeypatch):
        version_id = self._three_parts_two_files(store)
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 409
        assert "only 2 of them" in response.json()["detail"]

    def test_a_job_cut_from_it_earlier_is_not_downloaded(self, client, store):
        version_id = self._three_parts_two_files(store)
        _cut_before(store, version_id)

        response = client.get(f"/printing/versions/{version_id}/gcode")

        assert response.status_code == 409
        assert "only 2 of them" in response.json()["detail"]

    def test_a_job_cut_from_it_earlier_is_not_sent(self, client, store, monkeypatch):
        version_id = self._three_parts_two_files(store)
        _cut_before(store, version_id)
        _configure()
        sent = []
        monkeypatch.setattr(
            printing,
            "send_gcode",
            lambda *a, **k: sent.append(1) or printing.PrintOutcome(True, "sent"),
        )

        response = client.post(f"/printing/versions/{version_id}/send")

        assert response.status_code == 409
        assert "only 2 of them" in response.json()["detail"]
        assert sent == []

    def test_one_file_for_a_model_recorded_in_parts_is_not_printed_as_the_model(
        self, client, store, monkeypatch
    ):
        version_id = _version_in_pieces(store, [(80, 60, 30)], names=["base", "lid"])
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 409
        assert "only 1 of them has" in response.json()["detail"]

    def test_more_files_than_the_record_names_is_refused_too(self, client, store, monkeypatch):
        """Which files are the parts cannot be told, so none of them is printed."""
        version_id = _version_in_pieces(
            store, [(80, 60, 30), (50, 40, 10), (30, 30, 10)], names=["base", "lid"]
        )
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 409
        assert "cannot be told" in response.json()["detail"]

    def test_a_package_step_with_fewer_stl_files_than_parts_is_not_sliced(
        self, client, store, tmp_path, monkeypatch
    ):
        """Unnamed, as every bundled step is: only its other files count its parts."""
        version_id = _catalog_step(store, tmp_path / "cat", stl=2, glb=3, names=None)
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 409
        assert "only 2 of them" in response.json()["detail"]

    def test_a_catalog_item_is_pointed_at_a_clone_rather_than_at_building_it(
        self, client, store, tmp_path, monkeypatch
    ):
        """Building a catalog item again is refused, since it is read-only."""
        version_id = _catalog_step(store, tmp_path / "cat", stl=2, glb=3, names=None)
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        detail = client.post(f"/printing/versions/{version_id}/slice").json()["detail"]

        assert "clone" in detail and "Building it again" not in detail

    def test_a_part_file_gone_from_a_version_short_of_files_is_not_named_by_its_place(
        self, client, store, monkeypatch
    ):
        """Its record names base, lid and hinge, and it has files for two of them;
        numbered by its place among those, a gone file would be named wrongly."""
        version_id = self._three_parts_two_files(store)
        _pieces(store, version_id)[1].unlink()
        monkeypatch.setattr(slicing, "slice_mesh", _must_not_run)

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 409
        assert "only 2 of them" in response.json()["detail"]

    def test_a_package_step_with_a_file_of_each_kind_per_part_still_slices(
        self, client, store, tmp_path, monkeypatch
    ):
        version_id = _catalog_step(store, tmp_path / "cat", stl=3, glb=3, names=None)
        monkeypatch.setattr(slicing, "slice_mesh", _slices())

        response = client.post(f"/printing/versions/{version_id}/slice")

        assert response.status_code == 200 and response.json()["ok"] is True


def test_a_model_in_one_piece_still_slices(client, version_with_stl, monkeypatch):
    """A model in one piece takes the path it always has."""
    monkeypatch.setattr(
        slicing,
        "slice_mesh",
        lambda *a, **k: slicing.SliceOutcome(ok=True, stats={"time": "1h"}),
    )
    response = client.post(f"/printing/versions/{version_with_stl}/slice")
    assert response.status_code == 200 and response.json()["ok"] is True


def test_a_stopping_server_ends_a_slice_in_flight_within_its_graceful_timeout(
    client, store, version_with_stl, monkeypatch, tmp_path, no_bundled_catalog
):
    # Served as the entry point and the image serve it. A slice runs in a thread
    # no request can cut short, and uvicorn runs the lifespan's shutdown, which
    # ends it, only once the requests in flight are done or cancelled.
    import http.client
    import sys
    import threading
    import time

    from backend.app import GRACEFUL_SHUTDOWN_SECS
    from tests.live_server import LiveServer

    slicer = tmp_path / "sleeping-slicer"
    slicer.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    slicer.chmod(0o755)

    def slow(_mesh, out_path, **_kwargs):
        done = slicing._run_bounded([str(slicer)], timeout=60, preexec_fn=None)
        return slicing.SliceOutcome(False, f"ended with {done.returncode}")

    monkeypatch.setattr(slicing, "slice_mesh", slow)
    live = LiveServer(create_app(store=store), graceful_shutdown_s=GRACEFUL_SHUTDOWN_SECS)
    try:
        live.start()

        def post():
            connection = http.client.HTTPConnection("127.0.0.1", live.port, timeout=30)
            try:
                connection.request(
                    "POST", f"/printing/versions/{version_with_stl}/slice", headers=ACT
                )
                connection.getresponse().read()
            except OSError:
                pass
            finally:
                connection.close()

        threading.Thread(target=post, daemon=True).start()
        until = time.monotonic() + 30
        while not slicing._running:
            assert time.monotonic() < until, "the slice never started"
            time.sleep(0.01)

        began = time.monotonic()
        live.stop()
        took = time.monotonic() - began

        assert live.stopped and took < GRACEFUL_SHUTDOWN_SECS + 5, f"stopped in {took:.1f}s"
    finally:
        slicing.end_running()
        if not live.stopped:
            live.stop()


def test_the_entry_point_and_the_image_serve_with_the_graceful_timeout(tmp_path):
    import subprocess
    import sys

    from backend.app import GRACEFUL_SHUTDOWN_SECS

    root = Path(__file__).resolve().parents[1]
    probe = (
        "import uvicorn\n"
        "uvicorn.run = lambda app, **kw: print(kw['timeout_graceful_shutdown'])\n"
        "import backend.main\nbackend.main.main()\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        "CADLESS_DATA_DIR": str(tmp_path / "data"),
        "CADLESS_CATALOG_ROOT": str(tmp_path / "no-catalog"),
    }
    done = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == str(GRACEFUL_SHUTDOWN_SECS)

    command = (root / "backend" / "Dockerfile").read_text().split("\nCMD ")[-1]
    argv = json.loads(command.replace("\\\n", " "))
    assert argv[argv.index("--timeout-graceful-shutdown") + 1] == str(GRACEFUL_SHUTDOWN_SECS)


def _gate_request(plates: bool = False):
    from types import SimpleNamespace

    state = SimpleNamespace(slice_gate=asyncio.Lock(), slicing_plates=plates)
    return SimpleNamespace(app=SimpleNamespace(state=state))


def test_slices_waiting_for_the_gate_are_served_in_the_order_they_came(monkeypatch):
    monkeypatch.setattr(printing_routes, "_GATE_LOOK_SECS", 0.05)

    async def scenario():
        request = _gate_request()
        gate = request.app.state.slice_gate
        await gate.acquire()
        served = []

        async def wait(name, after):
            await asyncio.sleep(after)
            async with printing_routes._slice_gate(request):
                served.append(name)

        waiting = [
            asyncio.create_task(wait("first", 0.0)),
            asyncio.create_task(wait("second", 0.03)),
        ]
        await asyncio.sleep(0.12)
        gate.release()
        await asyncio.wait_for(asyncio.gather(*waiting), 5.0)
        return served

    assert asyncio.run(scenario()) == ["first", "second"]


def test_a_slice_behind_an_ordinary_one_after_a_print_of_plates_is_not_turned_away(monkeypatch):
    monkeypatch.setattr(printing_routes, "_GATE_LOOK_SECS", 0.05)
    monkeypatch.setattr(printing_routes, "GATE_WAIT_SECS", 0.2)

    async def scenario():
        request = _gate_request(plates=True)
        state = request.app.state
        await state.slice_gate.acquire()

        async def holders():
            await asyncio.sleep(0.1)
            # The print of plates is done; an ordinary slice holds the gate on.
            state.slicing_plates = False
            await asyncio.sleep(0.3)
            state.slice_gate.release()

        held = asyncio.create_task(holders())
        async with printing_routes._slice_gate(request):
            pass
        await held

    asyncio.run(asyncio.wait_for(scenario(), 5.0))


# --------------------------------------------------------------------------- #
# A version kept in solids prints from the meshes it keeps
# --------------------------------------------------------------------------- #

_PEGGED = (
    "from build123d import *\n"
    "peg = Box(6, 4, 10)\n"
    "peg.label = 'peg'\n"
    "base = Box(30, 20, 4)\n"
    "base.label = 'base'\n"
    "result = Compound(children=[base, Pos(8, 0, 7) * Rot(0, 0, 90) * peg,"
    " Pos(-8, 0, 7) * Rot(0, 0, 30) * peg])\n"
)


def _world_build(code: str, staging: Path):
    """A build of ``code`` that writes its parts' files in the world frame: asked
    for no glb, it cannot be kept in its solids."""
    from cadless.worker import run_code

    res = run_code(code, export_dir=str(staging), kinds=["step", "stl", "obj"])
    assert res.ok, res.error
    return res


def _built(store, tmp_path, code: str, *, kept: bool) -> int:
    """A version of ``code`` as a build files it. Kept in solids, it has no part
    file, so what prints can only be its solids; otherwise its parts say nothing
    of solids and it keeps their files, as a version built before they were kept."""
    from backend.artifact_io import copy_and_register
    from cadless.worker import run_code

    staging = tmp_path / ("kept" if kept else "world")
    res = run_code(code, export_dir=str(staging)) if kept else _world_build(code, staging)
    assert res.ok, res.error
    parts = [
        p if kept else {k: p[k] for k in ("index", "name", "path", "color")} for p in res.parts
    ]

    async def go():
        project = await store.create_project("P")
        version = await store.add_version(
            project.id, "x", code, ok=True, bbox=res.bbox, parts=parts
        )
        await copy_and_register(store, version.id, staging)
        return version.id

    return asyncio.run(go())


def _plate_meshes(plate: str) -> list[list[tuple]]:
    """Each object's corners as the plate holds them, in a stable order."""
    with zipfile.ZipFile(plate) as archive:
        root = ElementTree.fromstring(archive.read("3D/3dmodel.model"))
    objects = [o for o in root.iter() if o.tag.endswith("}object")]
    return [
        sorted(
            tuple(round(float(v.get(axis)), 3) for axis in "xyz")
            for v in o.iter()
            if v.tag.endswith("}vertex")
        )
        for o in objects
    ]


def _sliced(client, version_id: int, monkeypatch, read) -> list:
    seen = []

    def run(mesh_path, out_path, **kwargs):
        seen.append(read(mesh_path))
        Path(out_path).write_bytes(b"; job\nG28\n")
        return slicing.SliceOutcome(True, "", gcode_path=out_path)

    monkeypatch.setattr(slicing, "slice_mesh", run)
    response = client.post(f"/printing/versions/{version_id}/slice")
    assert response.status_code == 200 and response.json()["ok"] is True, response.json()
    return seen


def _corners(mesh_path: str) -> np.ndarray:
    from cadless.catalog.thumbnail import load_mesh

    corners = np.round(load_mesh(Path(mesh_path)).reshape(-1, 3), 3)
    return corners[np.lexsort(corners.T[::-1])]


@pytest.mark.build123d
def test_a_model_in_parts_kept_in_solids_prints_the_plate_its_part_files_did(
    client, store, tmp_path, monkeypatch
):
    world = _built(store, tmp_path, _PEGGED, kept=False)
    kept = _built(store, tmp_path, _PEGGED, kept=True)

    [before] = _sliced(client, world, monkeypatch, _plate_meshes)
    [after] = _sliced(client, kept, monkeypatch, _plate_meshes)

    assert len(after) == 3
    assert after == before


def _one_part_kept(store, tmp_path) -> tuple[int, Path]:
    """A version of one part kept in solids: the second part of a build of several,
    placing its own solid, and the part file it would have been printed from."""
    from cadless.worker import run_code

    staging = tmp_path / "one"
    res = run_code(_PEGGED, export_dir=str(staging))
    assert res.ok, res.error
    part = dict(res.parts[1], index=0, solid=0)
    _world_build(_PEGGED, tmp_path / "one-world")

    async def go():
        project = await store.create_project("P")
        version = await store.add_version(
            project.id, "x", _PEGGED, ok=True, bbox=res.bbox, parts=[part]
        )
        await store.add_artifact(version.id, "solid_glb", str(staging / "solid_1.glb"))
        return version.id

    return asyncio.run(go()), tmp_path / "one-world" / "model_p1.stl"


@pytest.mark.build123d
def test_a_model_in_one_part_kept_in_solids_prints_the_mesh_its_part_file_held(
    client, store, tmp_path, monkeypatch
):
    kept, part_file = _one_part_kept(store, tmp_path)

    [after] = _sliced(client, kept, monkeypatch, _corners)

    np.testing.assert_allclose(after, _corners(str(part_file)), atol=1e-3)


@pytest.mark.build123d
def test_a_model_in_one_part_kept_in_solids_is_held_to_the_triangles_a_plate_takes(
    client, store, tmp_path, monkeypatch
):
    from cadless import print_plate

    kept, _ = _one_part_kept(store, tmp_path)
    # One short of the peg box's twelve.
    monkeypatch.setattr(print_plate, "MOST_TRIANGLES", 11)
    monkeypatch.setattr(slicing, "slice_mesh", lambda *a, **k: pytest.fail("sliced"))

    response = client.post(f"/printing/versions/{kept}/slice")

    assert response.json()["ok"] is False
    assert "12 triangles together; one plate takes at most 11" in response.json()["detail"]


def _kept_with_part_files(store, tmp_path) -> int:
    """A version of ``_PEGGED`` kept in solids that also keeps every part file in the
    world frame, as one built while builds wrote both did."""
    from backend.artifact_io import copy_and_register
    from cadless.worker import run_code

    staging = tmp_path / "both"
    res = run_code(_PEGGED, export_dir=str(staging))
    assert res.ok, res.error
    _world_build(_PEGGED, tmp_path / "both-world")

    async def go():
        project = await store.create_project("P")
        version = await store.add_version(
            project.id, "x", _PEGGED, ok=True, bbox=res.bbox, parts=res.parts
        )
        await copy_and_register(store, version.id, staging)
        # Only where the build kept in solids did not write them itself.
        if not any(a.kind == "stl" for a in await store.list_artifacts(version.id)):
            for n in range(3):
                path = tmp_path / "both-world" / f"model_p{n}.stl"
                await store.add_artifact(version.id, "stl", str(path))
        return version.id

    return asyncio.run(go())


@pytest.mark.build123d
def test_solids_that_cannot_be_derived_are_not_printed_from_part_files_beside_them(
    client, store, tmp_path, monkeypatch
):
    from cadless import exporters

    kept = _kept_with_part_files(store, tmp_path)

    def refuse(*args, **kwargs):
        raise ValueError("not derived")

    monkeypatch.setattr(exporters, "derive_each", refuse)
    monkeypatch.setattr(slicing, "slice_mesh", lambda *a, **k: pytest.fail("sliced"))

    response = client.post(f"/printing/versions/{kept}/slice")

    assert response.json()["ok"] is False
    assert "could not be derived from the solids" in response.json()["detail"]


@pytest.mark.build123d
def test_solids_that_cannot_be_derived_with_no_part_files_say_so(
    client, store, tmp_path, monkeypatch
):
    kept = _built(store, tmp_path, _PEGGED, kept=True)
    solid = next(a.path for a in asyncio.run(store.list_artifacts(kept)) if a.kind == "solid_glb")
    Path(solid).write_bytes(b"glTF but no mesh at all")
    monkeypatch.setattr(slicing, "slice_mesh", lambda *a, **k: pytest.fail("sliced"))

    response = client.post(f"/printing/versions/{kept}/slice")

    assert response.json()["ok"] is False
    assert "could not be derived from the solids" in response.json()["detail"]


@pytest.mark.build123d
def test_a_model_kept_in_solids_with_a_solid_gone_is_not_printed_from_its_part_files(
    client, store, tmp_path, monkeypatch
):
    kept = _kept_with_part_files(store, tmp_path)
    solids = [a for a in asyncio.run(store.list_artifacts(kept)) if a.kind == "solid_glb"]
    os.remove(solids[1].path)
    monkeypatch.setattr(slicing, "slice_mesh", lambda *a, **k: pytest.fail("sliced"))

    response = client.post(f"/printing/versions/{kept}/slice")

    assert response.status_code == 404
    assert "mesh of a solid it places is missing" in response.json()["detail"]


@pytest.mark.build123d
def test_a_job_sliced_from_kept_solids_is_dated_against_them_and_sent_from_beside_them(
    client, store, tmp_path, monkeypatch
):
    kept = _built(store, tmp_path, _PEGGED, kept=True)
    _sliced(client, kept, monkeypatch, _plate_meshes)

    assert client.get(f"/printing/versions/{kept}/gcode").status_code == 200
    solid = next(a.path for a in asyncio.run(store.list_artifacts(kept)) if a.kind == "solid_glb")
    later = os.path.getmtime(Path(solid).parent / printing_routes.GCODE_NAME) + 10
    os.utime(solid, (later, later))

    stale = client.get(f"/printing/versions/{kept}/gcode")
    assert stale.status_code == 409 and "changed since it was sliced" in stale.json()["detail"]
