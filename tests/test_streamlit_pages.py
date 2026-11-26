"""Phase 7 integration tests: smoke-test Streamlit entrypoint and all 9 pages."""

from __future__ import annotations

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

PAGES = [
    "pages/executive_overview.py",
    "pages/emergency_map.py",
    "pages/intelligent_dispatch.py",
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
