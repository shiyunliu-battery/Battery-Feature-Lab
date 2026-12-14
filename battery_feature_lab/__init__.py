"""Battery Feature Lab public package."""

from battery_feature_lab._version import __version__
from battery_feature_lab.analysis.schema import AnalysisResult
from battery_feature_lab.api import (
    TimeDomainResult,
    analyze,
    analyze_cycle_summary,
    analyze_eis,
    analyze_eis_time_domain,
)
from battery_feature_lab.detection import detect_tests, test_structure
from battery_feature_lab.identification import (
    Identification,
    IdentificationSettings,
    Segment,
    cell_temperature_column,
    identify,
)
from battery_feature_lab.programme import ProgrammeStep, identify_steps

__all__ = [
    "AnalysisResult",
    "Identification",
    "IdentificationSettings",
    "ProgrammeStep",
    "Segment",
    "TimeDomainResult",
    "__version__",
    "analyze",
    "analyze_cycle_summary",
    "analyze_eis",
    "analyze_eis_time_domain",
    "cell_temperature_column",
    "detect_tests",
    "identify",
    "identify_steps",
    "test_structure",
]
