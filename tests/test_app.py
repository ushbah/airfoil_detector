"""The web demo runs end to end, and bad uploads are rejected instead of crashing."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


@pytest.mark.parametrize("method", ["regressor", "knn", "classifier"])
def test_demo_section_is_identified(method):
    at = _app()
    at.sidebar.selectbox[1].set_value(method)
    next(s for s in at.selectbox if s.label.startswith("...")).set_value("2412")
    at.run()
    assert not at.exception
    assert at.success or at.warning


def test_visitors_cannot_type_a_model_path():
    at = _app()
    assert not at.text_input
    assert at.sidebar.selectbox[0].value == "final"


@pytest.mark.parametrize("data", [b"", b"hello", b"nan,nan\n" * 20, b"1,1\n" * 20])
def test_bad_upload_shows_a_message(data, monkeypatch):
    import streamlit as st

    class Upload:
        name = "x.csv"

        def getvalue(self):
            return data

    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: Upload())
    at = _app()
    assert not at.exception
    assert len(at.error) == 1
