"""
Functional test: every dashboard page renders without errors.

Uses Streamlit's AppTest to run app/streamlit_app.py headless. Needs the real
processed data and embeddings; skipped if they are missing.
"""

import os

import pytest

from tests.conftest import PROJECT_ROOT

pytestmark = pytest.mark.real_data

APP_PATH = os.path.join(PROJECT_ROOT, "app", "streamlit_app.py")


@pytest.fixture(scope="module")
def app(real_data):
    from streamlit.testing.v1 import AppTest

    embeddings_dir = os.path.join(PROJECT_ROOT, "artifacts", "embeddings")
    if not os.path.exists(os.path.join(embeddings_dir, "text_ids.npy")):
        pytest.skip("embeddings missing; run scripts/generate_embeddings.py")

    app = AppTest.from_file(APP_PATH, default_timeout=180)
    app.run()
    return app


def _problems(app):
    return [e.value for e in app.exception] + [e.value for e in app.error]


def test_dashboard_loads(app):
    assert _problems(app) == []


def test_every_dashboard_page_renders(app):
    pages = app.sidebar.radio[0].options
    failures = {}
    for page in pages:
        app.sidebar.radio[0].set_value(page).run()
        problems = _problems(app)
        if problems:
            failures[page] = problems
    assert failures == {}
