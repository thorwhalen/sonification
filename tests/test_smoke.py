"""Smoke tests: importing the package and its modules shouldn't blow up.

These are deliberately dependency-free so they run everywhere. They are also
the tests that would have caught the failure that kept CI red since Aug 2025:
a module inside the package importing something the package never declared.
"""

import importlib
import pkgutil

import pytest


def test_import():
    import sonification  # noqa: F401


@pytest.mark.parametrize(
    "module_name",
    ["sonification.dataframe"],
)
def test_submodules_import(module_name):
    """Every shipped submodule must import using only declared dependencies."""
    assert importlib.import_module(module_name) is not None


def test_no_shipped_module_needs_undeclared_deps():
    """Nothing directly under the package may need an undeclared dependency.

    ``scrap/`` is excluded on purpose: it is the parking spot for code that is
    kept for reference but is not part of the installed surface, and it is
    excluded from linting, testing and docs everywhere else too.
    """
    import sonification

    failures = {}
    for module_info in pkgutil.iter_modules(sonification.__path__):
        if module_info.name == "scrap":
            continue
        try:
            importlib.import_module(f"sonification.{module_info.name}")
        except Exception as exc:  # noqa: BLE001 - we want to report any failure
            failures[module_info.name] = f"{type(exc).__name__}: {exc}"

    assert not failures, f"modules failed to import: {failures}"


def test_import_is_light():
    """``import sonification`` must not load numpy; the pipeline loads on use."""
    import subprocess
    import sys

    code = "import sys, sonification; print('numpy' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_pipeline_names_are_exported_lazily():
    import sonification

    for name in sonification.__all__:
        assert callable(getattr(sonification, name)), name


def test_names_moved_to_tonal_warn_or_explain():
    """The old re-exports resolve via tonal (with a warning), or say where to go."""
    import sonification

    for name, home in {
        "chords_to_wav": "tonal.chords",
        "register_chord_render": "tonal.chords",
        "convert": "tonal.converters",
    }.items():
        with pytest.warns(DeprecationWarning, match=home):
            try:
                obj = getattr(sonification, name)
            except AttributeError as exc:
                assert "pip install tonal" in str(exc)
            else:
                assert obj.__module__ == home


def test_unknown_attribute_raises_attribute_error():
    import sonification

    with pytest.raises(AttributeError):
        sonification.no_such_name
