"""Sample-level analysis for single-cell data, using AnnData."""

from ._core import NormalizeChiSquared
from .batch import CorrectSampleComBat, cellanova_calc_BE
from .diffusion import RunDiffusionMap
from .neighbors import FindmmNN, FindsmNN
from .plotting import (
    BuildLandmarkObject,
    PlotLandmarkObject,
    RunAndProjectUMAP,
    SampleLevelDimPlot,
)
from .pls import PredictPLS, RunPLS, cppls_ondisk, kernelpls
from .sample import (
    GenerateSampleObject,
    PrepareSampleObject,
    QuickCorTest,
    SketchDataByGroup,
)
from .trajectory import TrajDETest

__version__ = "0.1.0"
__all__ = [
    "BuildLandmarkObject",
    "CorrectSampleComBat",
    "FindmmNN",
    "FindsmNN",
    "GenerateSampleObject",
    "NormalizeChiSquared",
    "PlotLandmarkObject",
    "PredictPLS",
    "PrepareSampleObject",
    "QuickCorTest",
    "RunAndProjectUMAP",
    "RunDiffusionMap",
    "RunPLS",
    "SampleLevelDimPlot",
    "SketchDataByGroup",
    "TrajDETest",
    "cellanova_calc_BE",
    "cppls_ondisk",
    "kernelpls",
]
