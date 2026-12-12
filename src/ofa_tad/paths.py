"""Project-relative artifact locations used by the experiment entry points."""

from pathlib import Path

source_root = Path(__file__).resolve().parents[2]
PROJECT_ROOT = source_root if (source_root / 'pyproject.toml').is_file() else Path.cwd()
DATA_CSV = PROJECT_ROOT / 'data' / 'carclaims.csv'
RESULTS = PROJECT_ROOT / 'results'
FINAL_RESULTS = RESULTS / 'final'
WIDE_ABLATION_RESULTS = RESULTS / 'ablations' / 'wide'
EARLY_ABLATION_RESULTS = RESULTS / 'ablations' / 'early'
INITIAL_RESULTS = RESULTS / 'studies' / 'initial_transfer'
DIAGNOSIS_RESULTS = RESULTS / 'studies' / 'gate_diagnosis'
GEOMETRY_RESULTS = RESULTS / 'studies' / 'scale_geometry'


def display_path(path):
    """Record an in-project path relative to the checkout for portable run metadata."""
    resolved = path.resolve()
    return (resolved.relative_to(PROJECT_ROOT) if resolved.is_relative_to(PROJECT_ROOT) else resolved).as_posix()
