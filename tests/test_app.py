from unittest.mock import patch

import pytest
from geopy.exc import GeocoderTimedOut
from streamlit.testing.v1 import AppTest

from app import money
from location import clean_query
from valuation import ROOT


def india_demo():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    return ui.segmented_control(key="dashboard").set_value("India demo").run()


def test_ui_updates_and_views():
    with patch("location.lookup") as search:
        ui = india_demo()
        assert not ui.exception
        hero = next(el for el in ui.html if 'class="hero"' in el.proto.body)
        ui.number_input(key="area").set_value(1750).run()
        new = next(el for el in ui.html if 'class="hero"' in el.proto.body)
        assert "1,750 sq ft" in new.proto.body and new.proto.body != hero.proto.body
        for label in ["Price drivers", "Compare", "Growth", "Model", "Map"]:
            ui.session_state["view"] = label
            ui.run()
            assert ui.subheader and not ui.exception
        search.assert_not_called()


@pytest.mark.parametrize("query", ["", "ab", "<script>alert(1)</script>", "x" * 81])
def test_invalid_map_query(query):
    with pytest.raises(ValueError):
        clean_query(query)


def test_failed_lookup_and_recovery():
    ui = india_demo()
    ui.session_state["view"] = "Map"
    ui.run()
    with patch("location.lookup", side_effect=[GeocoderTimedOut(), None, (0.0, 0.0)]) as search:
        ui.button[0].click().run()
        assert "unavailable" in ui.warning[0].value
        ui.button[0].click().run()
        assert "No match" in ui.warning[0].value
        ui.button[0].click().run()
        assert not ui.exception and ui.session_state["point"] == (0.0, 0.0)
        ui.run()
        assert search.call_count == 3


def test_rupee_format():
    assert money(0) == "₹0"
    assert money(-12345678.1) == "−₹1,23,45,678"


def test_comparison_and_growth_survive_navigation():
    ui = india_demo()
    ui.session_state["view"] = "Compare"
    ui.run()
    ui.number_input(key="area_b").set_value(1750).run()
    ui.session_state["view"] = "Growth"
    ui.run()
    ui.slider(key="growth").set_value(-5).run()
    ui.session_state["view"] = "Compare"
    ui.run()
    assert ui.number_input(key="area_b").value == 1750
    ui.session_state["view"] = "Growth"
    ui.run()
    assert ui.slider(key="growth").value == -5
    assert not ui.exception
