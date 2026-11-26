"""Integration tests: smoke-test Streamlit landing page, role switching, and all 10 pages."""

from __future__ import annotations

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

PAGES = [
    "pages/executive_overview.py",
    "pages/emergency_map.py",
    "pages/intelligent_dispatch.py",
    "pages/driver_assistance.py",
    "pages/traffic_prediction.py",
    "pages/demand_forecasting.py",
    "pages/hospital_recommendation.py",
    "pages/scenario_simulation.py",
    "pages/model_explainability.py",
    "pages/system_information.py",
]


@pytest.mark.parametrize("page_path", PAGES)
def test_streamlit_page_renders_without_exception(page_path: str) -> None:
    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / page_path), default_timeout=45)
    at.run()
    assert not at.exception, f"Page {page_path} raised exception: {at.exception}"


def test_public_role_landing_page_and_role_selection() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. Landing page presents only Dispatcher & Driver choices (zero login/password fields)
    at_drv = AppTest.from_file(str(root / "app.py"), default_timeout=45)
    at_drv.run()
    assert not at_drv.exception
    button_labels = [b.label for b in at_drv.button]
    assert "Continue as Dispatcher" in button_labels
    assert "Continue as Driver" in button_labels
    assert len(at_drv.text_input) == 0

    # 2. Clicking Continue as Driver opens Driver workspace immediately & supports switching role back
    at_drv.button(key="btn_role_driver").click().run()
    assert not at_drv.exception
    assert at_drv.session_state["active_role"] == "Driver"

    at_drv.button(key="btn_switch_role").click().run()
    assert not at_drv.exception
    assert at_drv.session_state["active_role"] is None

    # 3. Clicking Continue as Dispatcher opens Dispatcher workspace immediately without credentials
    at_disp = AppTest.from_file(str(root / "app.py"), default_timeout=45)
    at_disp.run()
    at_disp.button(key="btn_role_dispatcher").click().run()
    assert not at_disp.exception
    assert at_disp.session_state["active_role"] == "Dispatcher"
