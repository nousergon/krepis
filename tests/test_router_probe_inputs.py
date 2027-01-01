"""Inputs the spend export refuses to examine: the registry, the wire names and the state directory.

Each test here pins one condition in ``krepis.router_probes._common`` whose removal would let a
probe report "ok" about a model, a name or a directory it never actually looked at.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from krepis.model_registry import Registry
from krepis.router_probes import _common


def _registry(doc: dict[str, object]) -> Registry:
    return Registry(Path(), doc)


@pytest.mark.parametrize(("doc", "message"), [
    # no models: the models refusal, not the groups one further down
    ({"models": [], "model_groups": {}}, "registry has no models or rows without a unique id"),
    # a row whose id is empty text
    ({"models": [{"id": ""}], "model_groups": {"low": [""]}},
     "registry has no models or rows without a unique id"),
    # a row whose id is a number
    ({"models": [{"id": 7}], "model_groups": {"low": [7]}},
     "registry has no models or rows without a unique id"),
    # a group whose members are not a list (a tuple would otherwise pass the subset check)
    ({"models": [{"id": "alpha"}], "model_groups": {"low": ("alpha",)}},
     "registry model_groups must be present and list known model ids"),
])
def test_checked_refuses_a_registry_that_would_leave_something_unexamined(doc, message):
    with pytest.raises(_common.Unmeasured, match=message):
        _common._checked(_registry(doc))


def test_checked_returns_a_good_registry_unchanged():
    registry = _registry({"models": [{"id": "alpha"}, {"id": "beta"}],
                          "model_groups": {"low": ["alpha", "beta"]}})
    assert _common._checked(registry) is registry


def _wire_config(model_names: tuple[str, ...] = (), aliases: tuple[str, ...] = ()) -> dict[str, object]:
    return {"model_list": [{"model_name": name} for name in model_names],
            "router_settings": {"model_group_alias": {name: name for name in aliases}}}


def test_wire_routes_refuses_a_served_name_that_is_no_model_group_or_alias(monkeypatch):
    registry = _registry({"models": [{"id": "alpha"}], "model_groups": {}})
    monkeypatch.setattr(_common, "generate", lambda path: _wire_config(model_names=("rogue",)))
    with pytest.raises(_common.Unmeasured, match="outside every model and group"):
        _common.wire_routes(registry)


def test_wire_routes_gives_only_an_api_row_a_route_of_its_own(monkeypatch):
    registry = _registry({"models": [
        {"id": "api-row", "status": "active"},
        {"id": "nat", "status": "active", "execution_transport": "native"},
    ], "model_groups": {}})
    monkeypatch.setattr(_common, "generate", lambda path: _wire_config())
    assert set(_common.wire_routes(registry)) == {"api-row"}


def test_checked_dir_accepts_the_writers_own_directory(tmp_path):
    directory = tmp_path / "state"
    directory.mkdir()
    directory.chmod(0o755)
    assert _common.checked_dir(directory, owners=[directory.stat().st_uid]) == directory


def test_checked_dir_refuses_a_file(tmp_path):
    path = tmp_path / "state-file"
    path.write_text("x")
    with pytest.raises(_common.Unmeasured):
        _common.checked_dir(path)


def test_checked_dir_refuses_a_link(tmp_path):
    target = tmp_path / "real"
    target.mkdir()
    target.chmod(0o755)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(_common.Unmeasured):
        _common.checked_dir(link)


def test_checked_dir_refuses_a_folder_others_may_write_to(tmp_path):
    directory = tmp_path / "open"
    directory.mkdir()
    directory.chmod(0o777)
    with pytest.raises(_common.Unmeasured):
        _common.checked_dir(directory)


def test_checked_dir_refuses_a_folder_of_an_owner_who_is_not_listed(tmp_path):
    directory = tmp_path / "state"
    directory.mkdir()
    directory.chmod(0o755)
    with pytest.raises(_common.Unmeasured):
        _common.checked_dir(directory, owners=[directory.stat().st_uid + 1])
