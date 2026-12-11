from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def sample_pdf() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "sample.pdf"
