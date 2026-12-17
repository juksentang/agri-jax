"""The data-directory layout file (:mod:`agrijax.port.data_layout`): renames only, and a malformed file
is an error that names it."""

from __future__ import annotations

import json

import pytest

from agrijax.port import data_layout as dl


@pytest.fixture(autouse=True)
def _fresh_cache():
    dl._layout.cache_clear()
    yield
    dl._layout.cache_clear()


def test_no_layout_file_keeps_the_names(tmp_path):
    assert dl.data_name(tmp_path, "n/runs_plain_on") == "n/runs_plain_on"
    assert dl.data_path(tmp_path, "a/b.npz") == tmp_path / "a/b.npz"


def test_layout_renames(tmp_path):
    (tmp_path / dl.LAYOUT_FILE).write_text(json.dumps({"maize_n": "set_17"}))
    assert dl.data_name(tmp_path, "maize_n") == "set_17"
    assert dl.data_name(tmp_path, "other") == "other"
    assert dl.public_keys(tmp_path, {"set_17": 1}) == {"set_17": 1, "maize_n": 1}


def test_malformed_layout_names_the_file(tmp_path):
    (tmp_path / dl.LAYOUT_FILE).write_text('{"maize_n": "set_17",}')
    with pytest.raises(ValueError, match=r"layout\.json: not valid JSON"):
        dl.data_name(tmp_path, "maize_n")


def test_layout_of_wrong_shape_names_the_file(tmp_path):
    (tmp_path / dl.LAYOUT_FILE).write_text(json.dumps(["maize_n"]))
    with pytest.raises(ValueError, match=r"layout\.json: expected a JSON object"):
        dl.data_name(tmp_path, "maize_n")
