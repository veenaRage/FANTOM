"""Every algorithm has a file of its own, whose example is right."""

import doctest
import importlib
from pathlib import Path

import pytest

from atfpm import patterns

FORMER = {"occurrence": ["correlated", "frequent"], "cover": ["coverage"], "space": ["georeferenced", "georeferencedPeriodic"],
          "time": ["partiallyPeriodic", "periodic", "segmentPeriodic"]}


@pytest.mark.parametrize("name", patterns.__all__)
def test_every_algorithm_has_a_file_with_an_example(name):
    module = importlib.import_module(f"atfpm.patterns.{name}")
    assert callable(getattr(patterns, name)) and getattr(module, name) is getattr(patterns, name)
    examples = [test for test in doctest.DocTestFinder().find(module) if test.examples]
    assert len(examples) == 1
    assert doctest.DocTestRunner().run(examples[0]).failed == 0


def test_there_is_no_other_file_and_earlier_imports_work():
    files = {path.stem for path in Path(patterns.__file__).parent.glob("*.py")} - {"__init__"}
    assert files == {*patterns.__all__, *FORMER}
    for former, names in FORMER.items():
        module = importlib.import_module(f"atfpm.patterns.{former}")
        assert module.__all__ == names and all(getattr(module, name) is getattr(patterns, name) for name in names)
