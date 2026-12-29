"""Record what PAMI's fuzzy generators create, for tests/test_generators.py.

PYTHONPATH=<PAMI repository> python benchmarks/pami_generators.py tests/data/pami_generators.json
"""

import importlib
import json
import sys
from pathlib import Path

GRID = [-3, 0, 5, 4]
CASES = [("fuzzyDatabase", "FuzzyDatabase", "FuzzyTransactionalDatabase", [12, 9, 4]),
         ("fuzzyDatabase", "FuzzyDatabase", "FuzzyTransactionalDatabase", [0, 3, 3]),
         ("fuzzyTemporalDatabase", "FuzzyTemporalDatabase", "FuzzyTemporalDatabase", [12, 9, 4]),
         ("fuzzyTemporalDatabase", "FuzzyTemporalDatabase", "FuzzyTemporalDatabase", [15, 6, 6, 0.4, 0.5]),
         *[(name[0].lower() + name[1:], name, name, [12, 9, 4, *GRID])
           for name in ("FuzzyGeoReferentialTransactionalDatabase", "FuzzyGeoReferentialTemporalDatabase")]]


def create(module, name, arguments, seed):
    """The rows, timestamps and neighbours that PAMI creates."""
    generator = getattr(importlib.import_module(f"PAMI.extras.syntheticDataGenerator.{module}"), name)(*arguments, seed=seed)
    frame = generator.create()
    found = {"rows": [dict(zip(items, degrees)) for items, degrees in zip(frame["Transactions"], frame["fuzzyValues"])],
             "stamps": frame["TS"].tolist() if "TS" in frame else None}
    if hasattr(generator, "createNeighbours"):
        found["neighbours"] = dict(generator.createNeighbours(2.5).itertuples(index=False, name=None))
    return found


if __name__ == "__main__":
    recorded = [{"generator": ours, "arguments": arguments, "seed": seed, **create(module, name, arguments, seed)}
                for module, name, ours, arguments in CASES for seed in (0, 7)]
    Path(sys.argv[1]).write_text(json.dumps(recorded) + "\n", encoding="utf-8")
