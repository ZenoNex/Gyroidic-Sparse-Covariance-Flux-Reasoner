"""CLI and programmatic runner orchestrating the full sovereign benchmark suite."""

import sys
import os
import time
import logging
from typing import Dict, Any

# Guarantee project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.benchmarks.topobench_evaluator import TopoBenchEvaluator
from src.benchmarks.reactbench_evaluator import ReactBenchEvaluator
from src.benchmarks.narrative_yield_evaluator import NarrativeYieldEvaluator
from src.benchmarks.ai_reasoner_evaluator import AIReasonerEvaluator
from src.benchmarks.chordlock_evaluator import ChordlockEvaluator
from src.benchmarks.memory_palace_evaluator import MemoryPalaceEvaluator
from src.benchmarks.topological_singularity_evaluator import TopologicalSingularityEvaluator
from src.benchmarks.ihc_and_compute_affordance_evaluator import IHCAndComputeAffordanceEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("BenchmarkSuiteRunner")

DEFAULT_BENCHMARK_SUITES = [
    ("TopoBenchEvaluator", TopoBenchEvaluator),
    ("ReactBenchEvaluator", ReactBenchEvaluator),
    ("NarrativeYieldEvaluator", NarrativeYieldEvaluator),
    ("AIReasonerEvaluator", AIReasonerEvaluator),
    ("ChordlockEvaluator", ChordlockEvaluator),
    ("MemoryPalaceEvaluator", MemoryPalaceEvaluator),
    ("TopologicalSingularityEvaluator", TopologicalSingularityEvaluator),
    ("IHCAndComputeAffordanceEvaluator", IHCAndComputeAffordanceEvaluator),
]


class BenchmarkSuiteRunner:
    """
    Unified Orchestrator for all Gyroidic Flux Reasoner benchmarks (65 tests across 8 suites by default).
    Supports declarative extension via BenchmarkSuiteRunner.register_suite(name, evaluator_cls).
    """
    _REGISTERED_SUITES = list(DEFAULT_BENCHMARK_SUITES)

    @classmethod
    def register_suite(cls, name: str, evaluator_cls: Any) -> None:
        """Register an additional benchmark evaluator class."""
        for idx, (existing_name, _) in enumerate(cls._REGISTERED_SUITES):
            if existing_name == name:
                cls._REGISTERED_SUITES[idx] = (name, evaluator_cls)
                return
        cls._REGISTERED_SUITES.append((name, evaluator_cls))

    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.evaluators: Dict[str, Any] = {}
        for name, evaluator_cls in self._REGISTERED_SUITES:
            self.evaluators[name] = evaluator_cls(device=device)
        # Preserve backward-compatible named attributes
        self.topobench = self.evaluators.get("TopoBenchEvaluator")
        self.reactbench = self.evaluators.get("ReactBenchEvaluator")
        self.narrative = self.evaluators.get("NarrativeYieldEvaluator")
        self.aireasoner = self.evaluators.get("AIReasonerEvaluator")
        self.chordlock = self.evaluators.get("ChordlockEvaluator")
        self.memory_palace = self.evaluators.get("MemoryPalaceEvaluator")
        self.topological_singularity = self.evaluators.get("TopologicalSingularityEvaluator")
        self.ihc_affordance = self.evaluators.get("IHCAndComputeAffordanceEvaluator")

    def run_all(self, parallel: bool = False) -> Dict[str, Any]:
        """
        Executes all registered benchmark suites (sequentially or via ThreadPoolExecutor),
        prints consolidated tabular summary, and returns aggregated report dictionary.
        """
        start_time = time.time()
        total_suites = len(self.evaluators)
        logger.info(f"Initiating Comprehensive Benchmark Evaluation across all {total_suites} suites (parallel={parallel})...")

        suite_reports = {}
        if parallel and total_suites > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(4, total_suites)) as pool:
                futures = {name: pool.submit(ev.run_suite) for name, ev in self.evaluators.items()}
                for name, fut in futures.items():
                    suite_reports[name] = fut.result()
        else:
            for idx, (name, evaluator) in enumerate(self.evaluators.items(), start=1):
                logger.info(f">>> Executing Suite {idx}/{total_suites}: {name}")
                suite_reports[name] = evaluator.run_suite()
        
        elapsed = time.time() - start_time
        
        # Calculate summary metrics
        total_passed = sum(s['passed_count'] for s in suite_reports.values())
        total_tests = sum(s['total_count'] for s in suite_reports.values())
        all_passed = (total_passed == total_tests) and all(s['success'] for s in suite_reports.values())
        
        # Render ASCII Summary Table
        summary_lines = [
            "",
            "=" * 84,
            "GYROIDIC SPARSE COVARIANCE FLUX REASONER - BENCHMARK EXECUTION SUMMARY",
            "=" * 84,
            f"{'Suite Name':<36} {'Passed':<10} {'Total':<10} {'Status':<10}",
            "-" * 84
        ]
        
        for name, rep in suite_reports.items():
            status_str = "PASS" if rep['success'] else "FAIL"
            summary_lines.append(f"{name:<36} {rep['passed_count']:<10} {rep['total_count']:<10} {status_str:<10}")
            
        summary_lines.append("-" * 84)
        pass_pct = (total_passed / total_tests * 100.0) if total_tests > 0 else 0.0
        overall_status = "PASS" if all_passed else "FAIL"
        summary_lines.append(f"{'TOTAL':<36} {total_passed:<10} {total_tests:<10} {overall_status:<10} ({pass_pct:.1f}%)")
        summary_lines.append(f"Execution Duration: {elapsed:.2f} seconds")
        summary_lines.append("=" * 84)
        summary_lines.append("")
        
        for line in summary_lines:
            print(line)
            
        final_summary = {
            'timestamp': time.time(),
            'duration_seconds': elapsed,
            'total_passed': total_passed,
            'total_tests': total_tests,
            'success': all_passed,
            'suites': suite_reports
        }
        return final_summary

    async def async_run_all(self) -> Dict[str, Any]:
        """Asynchronously executes all 8 benchmark suites in a background thread."""
        import asyncio
        return await asyncio.to_thread(self.run_all)

def run_all_benchmarks(device: str = 'cpu') -> Dict[str, Any]:
    runner = BenchmarkSuiteRunner(device=device)
    return runner.run_all()

async def run_all_benchmarks_async(device: str = 'cpu') -> Dict[str, Any]:
    runner = BenchmarkSuiteRunner(device=device)
    return await runner.async_run_all()

if __name__ == "__main__":
    results = run_all_benchmarks()
    sys.exit(0 if results['success'] else 1)
