"""What PyPI refuses in the package's metadata, found before the release is tagged."""

import tomllib
from pathlib import Path


def test_the_description_fits_pypis_summary_limit():
    """PyPI refuses a longer one at the upload (HTTP 400); `twine check` does not look."""
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert len(project["description"]) <= 512
