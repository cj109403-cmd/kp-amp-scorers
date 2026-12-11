"""The project metadata agrees with the code: version, console script and package layout."""

import importlib
import tomllib
from pathlib import Path

import pytest

import amp_classifier

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


@pytest.fixture(scope="module")
def project():
    if not PYPROJECT.is_file():
        pytest.skip("pyproject.toml is not next to the tests (they are run from outside the source tree)")
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_version_in_pyproject_is_the_package_version(project):
    assert project["project"]["version"] == amp_classifier.__version__


def test_console_script_points_at_a_callable_main(project):
    target = project["project"]["scripts"]["score-e1"]
    module_name, _, attribute = target.partition(":")
    assert callable(getattr(importlib.import_module(module_name), attribute))


def test_python_module_entry_point_exists():
    assert importlib.util.find_spec("amp_classifier.__main__") is not None


def test_the_package_is_found_in_the_src_layout(project):
    assert project["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert (PYPROJECT.parent / "src" / "amp_classifier" / "__init__.py").is_file()
