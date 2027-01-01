"""ATFPM: Agentic Transfer Learning based Fuzzy Pattern Mining. This package holds its mining core."""

from atfpm import conf
from atfpm.data.database import FuzzyDatabase, Kind
from atfpm.data.neighbours import Neighbours
from atfpm.data.profile import parameters, profile
from atfpm.engine import coverage as _coverage
from atfpm.engine import search as _search
from atfpm.engine import topK as _topK
from atfpm.engine.execution import Execution
from atfpm.engine.patternSet import Pattern, PatternSet
from atfpm.engine.search import MiningStopped
from atfpm.feedback import feedback
from atfpm.fuzzify import Partition, fuzzifyFile, fuzzifyTable
from atfpm.learning import recommend, setTransferLearning, shared, syncTransferLearning, transferLearning

__all__ = ["Execution", "FuzzyDatabase", "Kind", "MiningStopped", "Neighbours", "Partition", "Pattern", "PatternSet", "conf",
           "feedback", "fuzzifyFile", "fuzzifyTable", "mine", "mineCoverage", "mineTopK", "parameters", "patterns", "profile",
           "recommend", "setTransferLearning", "syncTransferLearning", "transferLearning"]

# the engine itself takes no part in transfer learning; what users call does
mine, mineCoverage = shared("mine")(_search.mine), shared("mineCoverage")(_coverage.mineCoverage)
mineTopK = _topK.sharing(shared("mineTopK")(_search.mine))

from atfpm import patterns  # noqa: E402
