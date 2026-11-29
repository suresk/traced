"""Every chapter's script runs, its assertions hold, and each listing prints what the book prints."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import run  # noqa: E402


@pytest.mark.parametrize("stem", run.stems())
def test_chapter(stem, monkeypatch):
    monkeypatch.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    problems = run.check(stem)
    assert not problems, "\n".join(problems)
