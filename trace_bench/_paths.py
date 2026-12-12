"""Canonical repo-root path, computed once."""
from pathlib import Path

# trace_bench/_paths.py  →  parents[0]=trace_bench  →  parents[1]=repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS_ROOT = str(REPO_ROOT / "benchmarks" / "LLM4AD" / "benchmark_tasks")
