import pathlib
import re
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _read(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


class ResearchArchitectureDocsTests(unittest.TestCase):
    def test_research_notes_define_layered_ir_and_training_boundaries(self):
        text = _read("docs", "RESEARCH.md")
        for phrase in (
            "module/graph IR",
            "tensor/model IR",
            "Backend/execution plan",
            "Parameters and buffers are symbolic references",
            "Real-valued attention and softmax",
            "Outer loop: reinforcement learning over discrete structure",
            "Inner loop: optional gradient-based training",
            "conformance suite",
            "Lazy/tiled/incremental",
            "total inference memory",
        ):
            self.assertIn(phrase.lower(), text.lower())
        dsl = _read("docs", "DSL.md")
        self.assertIn("not the final model IR", dsl)
        self.assertIn("docs/RESEARCH.md", dsl)

    def test_roadmap_places_compilation_spike_before_benchmark(self):
        text = _read("project", "ROADMAP.md")
        numbers = [int(n) for n in re.findall(r"^- \[.\] \*\*(\d+) —", text, re.M)]
        self.assertEqual(numbers, list(range(11)))
        compilation = text.index("Initial transformer compilation")
        benchmark = text.index("Benchmark/curriculum")
        self.assertLess(compilation, benchmark)
        spike = text[compilation:benchmark]
        self.assertIn("Tracr", spike)
        self.assertIn("differential-test", spike)
        self.assertIn("time-boxed", spike)

    def test_decisions_record_architecture_guardrails(self):
        text = _read("project", "DECISIONS.md")
        for phrase in (
            "not the final model IR",
            "capability-limited backend",
            "symbolic parameter/buffer references",
            "softmax",
            "outer RL over discrete",
            "inner gradient training",
            "total memory accounting",
        ):
            self.assertIn(phrase, text)

    def test_compilation_spike_records_unavailable_dependency_and_harness(self):
        text = _read("docs", "TRACR_FEASIBILITY.md")
        for phrase in (
            "not installed",
            "No network install",
            "BackendUnavailableError",
            "standard_conformance_cases",
            "locally_verified=False",
            "No compiled artifact",
        ):
            self.assertIn(phrase, text)
        roadmap = _read("project", "ROADMAP.md")
        self.assertIn("docs/TRACR_FEASIBILITY.md", roadmap)


if __name__ == "__main__":
    unittest.main()