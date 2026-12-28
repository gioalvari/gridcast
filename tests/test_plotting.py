import subprocess
import sys

import pytest

from gridcast.plotting import load_pyplot


def test_load_pyplot_uses_non_interactive_backend() -> None:
    assert load_pyplot().get_backend().lower() == "agg"


def test_load_pyplot_explains_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    with pytest.raises(ModuleNotFoundError, match="reports extra"):
        load_pyplot()


def test_runtime_entry_points_do_not_need_report_packages() -> None:
    script = (
        "import sys\n"
        "for name in ('matplotlib', 'plotly', 'streamlit', 'PIL'):\n"
        "    sys.modules[name] = None\n"
        "import gridcast.api, gridcast.cli, gridcast.serving.app\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert completed.returncode == 0, completed.stderr
