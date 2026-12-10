"""Test configuration for sonification.

Some tests need an environment that is not always there. They are marked and
**deselected** (not skipped) when it is absent.

Deselect rather than skip is the deliberate ecosystem convention: a skip
reports a test that "ran" and stayed permanently yellow, which trains everyone
to ignore it. A deselect states plainly that the test was never applicable to
this environment, while the same test still runs for real wherever it applies.

``requires_pandas`` marks the tests that feed a real ``pandas.DataFrame``
(pandas is a dev extra, not a dependency). ``requires_repo_checkout`` marks the
tests about ``.github/workflows/ci.yml``: meaningful in a git checkout,
meaningless in an unpacked sdist, which ships ``tests/`` but no ``.github/``.
CI always runs from a checkout, so those guards stay hard there.
"""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pandas_available() -> bool:
    """Whether pandas can be imported here."""
    return importlib.util.find_spec("pandas") is not None


def _repo_checkout_available() -> bool:
    """Whether the repo's CI workflow file is present to be inspected."""
    return (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file()


# marker name -> predicate saying the marked tests are applicable here
_AVAILABILITY = {
    "requires_pandas": _pandas_available,
    "requires_repo_checkout": _repo_checkout_available,
}


def pytest_collection_modifyitems(config, items):
    """Deselect tests whose environment prerequisites are absent."""
    unavailable = {
        marker for marker, available in _AVAILABILITY.items() if not available()
    }
    if not unavailable:
        return

    selected, deselected = [], []
    for item in items:
        if any(item.get_closest_marker(marker) for marker in unavailable):
            deselected.append(item)
        else:
            selected.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
