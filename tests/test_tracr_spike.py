"""Milestone 3: local Tracr capability/conformance tests.

These tests never import, install or execute Tracr.  They exercise the
fail-closed availability probe, static capability analysis, execution-plan
contract, compiler contract with an injected fake, and differential
conformance against the independent reference functions.
"""

import json
import unittest
from unittest import mock

import rasp_r1
from rasp_r1.ast import (
    BinaryFunction,
    DSLTypeError,
    Indices,
    Literal,
    Program,
    Select,
    Predicate,
    SequenceMap,
    Tokens,
)
from rasp_r1.backends import tracr_spike
from rasp_r1.backends.tracr_spike import (
    EXACT_FLOAT32_INT_LIMIT,
    TRACR_CAPABILITIES,
    CompiledArtifact,
    ConformanceCase,
    IssueSeverity,
    SupportLevel,
    TracrAdapterNotVerifiedError,
    TracrAvailability,
    TracrPlan,
    TracrUnavailableError,
    UnsupportedProgramError,
    analyze_tracr_support,
    build_tracr_plan,
    compile_tracr,
    compile_tracr_plan,
    load_tracr_compiler,
    run_tracr_conformance,
    standard_tracr_conformance_cases,
    tracr_availability,
)
from rasp_r1.interpreter import execute
from rasp_r1.parser import parse_program
from rasp_r1.reference import REFERENCE_PROGRAMS
from rasp_r1.spec import PRIMITIVES


class CapabilityInventoryTests(unittest.TestCase):
    def test_table_covers_every_dsl_primitive_exactly(self):
        self.assertEqual(
            set(TRACR_CAPABILITIES),
            {primitive.name for primitive in PRIMITIVES},
        )
        for name, capability in TRACR_CAPABILITIES.items():
            self.assertEqual(capability.name, name)
            self.assertIsInstance(capability.level, SupportLevel)
            self.assertTrue(capability.notes)

    def test_extension_and_selector_logic_are_not_enabled(self):
        for name in ("prefix_sum", "selector_and", "selector_or", "selector_not"):
            with self.subTest(name=name):
                self.assertIs(
                    TRACR_CAPABILITIES[name].level, SupportLevel.EMULATED
                )
                self.assertIn("verified", TRACR_CAPABILITIES[name].notes.lower())

    def test_documented_core_subset_is_supported(self):
        for name in (
            "literal",
            "tokens",
            "indices",
            "map",
            "sequence_map",
            "select",
            "aggregate",
            "selector_width",
        ):
            with self.subTest(name=name):
                self.assertIs(
                    TRACR_CAPABILITIES[name].level, SupportLevel.SUPPORTED
                )

    def test_package_exports(self):
        self.assertIs(rasp_r1.analyze_tracr_support, analyze_tracr_support)
        self.assertIs(rasp_r1.build_tracr_plan, build_tracr_plan)
        self.assertIs(rasp_r1.compile_tracr, compile_tracr)
        self.assertIs(rasp_r1.run_tracr_conformance, run_tracr_conformance)
        self.assertIs(rasp_r1.tracr_availability, tracr_availability)
        self.assertIs(
            rasp_r1.standard_tracr_conformance_cases,
            standard_tracr_conformance_cases,
        )


class AvailabilityTests(unittest.TestCase):
    def test_probe_reports_absent_distribution(self):
        with mock.patch.object(
            tracr_spike.importlib.util, "find_spec", return_value=None
        ):
            availability = tracr_availability()
        self.assertFalse(availability.available)
        self.assertIsNone(availability.version)
        self.assertIn("not installed", availability.detail)

    def test_probe_reports_version_when_importable(self):
        with mock.patch.object(
            tracr_spike.importlib.util, "find_spec", return_value=object()
        ), mock.patch.object(
            tracr_spike.importlib.metadata, "version", return_value="9.8.7"
        ):
            availability = tracr_availability()
        self.assertTrue(availability.available)
        self.assertEqual(availability.version, "9.8.7")
        self.assertEqual(
            availability.to_dict(),
            {
                "available": True,
                "version": "9.8.7",
                "detail": "tracr is importable",
            },
        )

    def test_probe_handles_missing_distribution_metadata(self):
        with mock.patch.object(
            tracr_spike.importlib.util, "find_spec", return_value=object()
        ), mock.patch.object(
            tracr_spike.importlib.metadata,
            "version",
            side_effect=tracr_spike.importlib.metadata.PackageNotFoundError,
        ):
            availability = tracr_availability()
        self.assertTrue(availability.available)
        self.assertIsNone(availability.version)

    def test_probe_is_consistent_with_this_environment(self):
        availability = tracr_availability()
        self.assertIsInstance(availability.available, bool)
        if not availability.available:
            self.assertIsNone(availability.version)


class CapabilityAnalysisTests(unittest.TestCase):
    def test_supported_reference_programs(self):
        for name in (
            "previous_index",
            "occurrence_count_so_far",
            "average_occurrence_index",
            "full_token_count",
            "strict_prefix_width",
        ):
            with self.subTest(name=name):
                program = parse_program(REFERENCE_PROGRAMS[name][0])
                report = analyze_tracr_support(program, max_seq_len=16)
                self.assertTrue(report.supported, report.to_dict())
                self.assertEqual(report.errors, ())
                self.assertIn("select", report.primitives_used)
                self.assertEqual(report.max_seq_len, 16)

    def test_extension_and_selector_logic_are_rejected_with_paths(self):
        expectations = {
            "prefix_index_sum": {"prefix_sum"},
            "causal_or_width": {"selector_or"},
            "causal_complement_width": {"selector_and", "selector_not"},
        }
        for name, expected in expectations.items():
            with self.subTest(name=name):
                program = parse_program(REFERENCE_PROGRAMS[name][0])
                report = analyze_tracr_support(program, max_seq_len=16)
                self.assertFalse(report.supported)
                self.assertEqual(
                    {issue.primitive for issue in report.errors}, expected
                )
                for issue in report.errors:
                    self.assertTrue(issue.path.startswith("body"))
                    self.assertIn("verified", issue.message.lower())

    def test_path_points_to_the_unsupported_node(self):
        program = parse_program(
            """(program p causal
                 (selector_width
                   (selector_or
                     (select (indices) (indices) lt :causal true)
                     (select (indices) (indices) eq :causal true))))"""
        )
        report = analyze_tracr_support(program, max_seq_len=8)
        self.assertFalse(report.supported)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.errors[0].path, "body.selector")
        self.assertEqual(report.errors[0].primitive, "selector_or")

    def test_large_integer_literal_is_a_warning_not_a_silent_pass(self):
        exact = parse_program(
            f"(program p causal (sequence_map add (indices) "
            f"{EXACT_FLOAT32_INT_LIMIT}))"
        )
        report = analyze_tracr_support(exact, max_seq_len=8)
        self.assertTrue(report.supported)
        self.assertEqual(
            [w for w in report.warnings if w.primitive == "literal"], []
        )

        risky = parse_program(
            f"(program p causal (sequence_map add (indices) "
            f"{EXACT_FLOAT32_INT_LIMIT + 1}))"
        )
        report = analyze_tracr_support(risky, max_seq_len=8)
        self.assertTrue(report.supported)
        literal_warnings = [
            w for w in report.warnings if w.primitive == "literal"
        ]
        self.assertEqual(len(literal_warnings), 1)
        self.assertIn("float32", literal_warnings[0].message)

    def test_noncausal_and_full_sequence_are_reported(self):
        program = parse_program(REFERENCE_PROGRAMS["full_token_count"][0])
        report = analyze_tracr_support(program, max_seq_len=8)
        self.assertTrue(report.supported)
        info = {issue.primitive for issue in report.issues}
        self.assertIn("select", info)
        self.assertIn("mode", info)

    def test_shape_notes_and_length_validation(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        report = analyze_tracr_support(program)
        self.assertTrue(report.supported)
        self.assertIsNone(report.max_seq_len)
        self.assertTrue(
            any(issue.primitive == "shape" for issue in report.issues)
        )
        report = analyze_tracr_support(program, max_seq_len=8)
        self.assertTrue(
            any(
                issue.severity is IssueSeverity.WARNING
                and issue.primitive == "shape"
                for issue in report.issues
            )
        )
        for bad in (0, -1, True, 1.5, "8"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_tracr_support(program, max_seq_len=bad)

    def test_invalid_programs_are_rejected_before_analysis(self):
        with self.assertRaises(TypeError):
            analyze_tracr_support(object())
        bad = Program(
            "bad",
            Select(Indices(), Indices(), Predicate.LE, causal=False),
        )
        with self.assertRaises(DSLTypeError):
            analyze_tracr_support(bad)

    def test_report_is_json_serializable(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        report = analyze_tracr_support(program, max_seq_len=8)
        payload = report.to_dict()
        self.assertEqual(payload["program"], "previous_index")
        self.assertEqual(
            payload["tracr_available"], tracr_availability().available
        )
        json.dumps(payload)


class PlanTests(unittest.TestCase):
    def test_plan_orders_children_before_parents(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        plan = build_tracr_plan(
            program, max_seq_len=8, input_vocabulary=["a", "b"]
        )
        self.assertIsInstance(plan, TracrPlan)
        self.assertEqual(
            [op.primitive for op in plan.ops],
            [
                "indices",
                "indices",
                "literal",
                "sequence_map",
                "select",
                "indices",
                "aggregate",
            ],
        )
        self.assertEqual(plan.ops[0].path, "body.selector.keys")
        self.assertEqual(plan.ops[-1].path, "body")
        self.assertEqual(plan.ops[3].detail, {"function": "sub"})
        self.assertEqual(
            plan.ops[4].detail, {"predicate": "eq", "causal": True}
        )
        self.assertEqual(plan.input_vocabulary, ("a", "b"))
        self.assertEqual(plan.mode.value, "causal")

    def test_plan_static_cost_proxies_are_explicitly_not_artifacts(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        plan = build_tracr_plan(program, max_seq_len=8)
        self.assertEqual(plan.primitive_count, 7)
        self.assertEqual(plan.selector_count, 1)
        self.assertEqual(plan.estimated_selector_cells, 64)
        payload = plan.to_dict()
        self.assertEqual(payload["static_cost_proxies"]["selector_count"], 1)
        self.assertIn(
            "not compile time",
            payload["static_cost_proxies"]["note"],
        )
        json.dumps(payload)

    def test_plan_rejects_unsupported_program_with_report(self):
        program = parse_program(REFERENCE_PROGRAMS["prefix_index_sum"][0])
        with self.assertRaises(UnsupportedProgramError) as caught:
            build_tracr_plan(program, max_seq_len=8)
        self.assertFalse(caught.exception.report.supported)
        self.assertEqual(caught.exception.report.program, "prefix_index_sum")
        self.assertIn("prefix_sum", str(caught.exception))

    def test_plan_validates_lengths_vocabulary_and_tolerances(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        for bad in (0, -1, True, 1.5, "8"):
            with self.subTest(max_seq_len=bad), self.assertRaises(ValueError):
                build_tracr_plan(program, max_seq_len=bad)
        with self.assertRaises(ValueError):
            build_tracr_plan(program, max_seq_len=8, input_vocabulary=[])
        with self.assertRaises(ValueError):
            build_tracr_plan(
                program, max_seq_len=8, input_vocabulary=["a", "a"]
            )
        with self.assertRaises(TypeError):
            build_tracr_plan(program, max_seq_len=8, input_vocabulary=["a", 1])
        with self.assertRaises(TypeError):
            build_tracr_plan(program, max_seq_len=8, input_vocabulary="ab")
        for name in ("atol", "rtol"):
            for bad in (-1.0, float("inf"), float("nan"), True, "1"):
                with self.subTest(**{name: bad}), self.assertRaises(ValueError):
                    build_tracr_plan(program, max_seq_len=8, **{name: bad})


class CompilerContractTests(unittest.TestCase):
    def setUp(self):
        self.program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        self.plan = build_tracr_plan(self.program, max_seq_len=8)

    def test_fake_compiler_measures_time_and_artifact_bytes(self):
        def compiler(plan):
            self.assertIs(plan, self.plan)
            return CompiledArtifact(
                backend="fake",
                payload=object(),
                artifact_bytes=123,
                metadata={"version": "test"},
            )

        ticks = iter([10.0, 10.25])
        result = compile_tracr_plan(self.plan, compiler, timer=lambda: next(ticks))
        self.assertEqual(result.compile_seconds, 0.25)
        self.assertEqual(result.artifact.backend, "fake")
        self.assertEqual(result.artifact.artifact_bytes, 123)
        payload = result.to_dict()
        self.assertEqual(payload["compile_seconds"], 0.25)
        self.assertEqual(payload["artifact_bytes"], 123)
        json.dumps(payload)

    def test_compiler_contract_rejects_bad_values(self):
        with self.assertRaises(TypeError):
            compile_tracr_plan(self.plan, compiler=object())
        with self.assertRaises(TypeError):
            compile_tracr_plan(self.plan, compiler=lambda plan: object())
        with self.assertRaises(TypeError):
            compile_tracr_plan(object(), compiler=lambda plan: None)

    def test_timer_validation(self):
        compiler = lambda plan: CompiledArtifact(backend="fake", payload=None)
        for ticks, expected in (
            ([0.0, -1.0], ValueError),
            ([0.0, float("inf")], ValueError),
            ([0.0, True], TypeError),
            ([0.0, "1"], TypeError),
        ):
            with self.subTest(ticks=ticks), self.assertRaises(expected):
                compile_tracr_plan(
                    self.plan, compiler, timer=lambda ticks=ticks: ticks.pop(0)
                )

    def test_fail_closed_when_tracr_is_absent(self):
        absent = TracrAvailability(False, None, "tracr is not installed")
        with mock.patch.object(tracr_spike, "tracr_availability", return_value=absent):
            with self.assertRaises(TracrUnavailableError) as caught:
                load_tracr_compiler()
            self.assertIn("no network install", str(caught.exception))
            with self.assertRaises(TracrUnavailableError):
                compile_tracr(self.program, max_seq_len=8)

    def test_fail_closed_when_tracr_is_importable_but_unverified(self):
        present = TracrAvailability(True, "1.2.3", "tracr is importable")
        with mock.patch.object(
            tracr_spike, "tracr_availability", return_value=present
        ):
            with self.assertRaises(TracrAdapterNotVerifiedError) as caught:
                load_tracr_compiler()
            self.assertIn("1.2.3", str(caught.exception))

    def test_compile_tracr_convenience_uses_supplied_compiler(self):
        result = compile_tracr(
            self.program,
            max_seq_len=8,
            compiler=lambda plan: CompiledArtifact(
                backend="fake", payload=[1, 2], artifact_bytes=2
            ),
            timer=lambda: 1.0,
        )
        self.assertEqual(result.plan.program, "previous_index")
        self.assertEqual(result.artifact.payload, [1, 2])
        self.assertEqual(result.compile_seconds, 0.0)


class ConformanceTests(unittest.TestCase):
    def test_standard_cases_cover_edges(self):
        cases = standard_tracr_conformance_cases()
        names = {case.name for case in cases}
        self.assertIn("empty", names)
        self.assertIn("singleton", names)
        self.assertIn("duplicate_pair", names)
        self.assertIn("boundary_indices", names)
        self.assertIn("longer", names)
        self.assertEqual(cases[0].tokens, ())
        for case in cases:
            self.assertIsInstance(case.tokens, tuple)
            self.assertTrue(all(isinstance(token, str) for token in case.tokens))

    def test_independent_reference_runners_pass_exact_conformance(self):
        for name, (source, reference) in REFERENCE_PROGRAMS.items():
            with self.subTest(program=name):
                program = parse_program(source)
                report = run_tracr_conformance(
                    program,
                    reference,
                    backend="independent_reference",
                    atol=0.0,
                    rtol=0.0,
                )
                self.assertTrue(report.ok, report.to_dict())
                self.assertEqual(len(report.cases), 10)
                for case in report.cases:
                    self.assertTrue(case.ok, case.to_dict())
                    self.assertIsNone(case.error)
                    self.assertIsNotNone(case.expected)
                    self.assertIsNotNone(case.actual)

    def test_numeric_tolerance_is_explicit(self):
        source, reference = REFERENCE_PROGRAMS["average_occurrence_index"]
        program = parse_program(source)

        def noisy(tokens):
            return tuple(value + 1e-9 for value in reference(tokens))

        exact = run_tracr_conformance(
            program, noisy, atol=0.0, rtol=0.0
        )
        self.assertFalse(exact.ok)
        tolerant = run_tracr_conformance(
            program, noisy, atol=1e-6, rtol=1e-6
        )
        self.assertTrue(tolerant.ok, tolerant.to_dict())
        self.assertGreater(
            max(
                case.max_abs_error or 0.0
                for case in tolerant.cases
            ),
            0.0,
        )

    def test_integer_outputs_may_use_backend_float_dtype(self):
        program = parse_program(
            REFERENCE_PROGRAMS["occurrence_count_so_far"][0]
        )
        report = run_tracr_conformance(
            program,
            lambda tokens: tuple(
                float(value) for value in execute(program, tokens).values
            ),
            atol=0.0,
            rtol=0.0,
        )
        self.assertTrue(report.ok, report.to_dict())

    def test_bool_outputs_remain_exact_with_large_tolerance(self):
        program = parse_program(
            "(program p causal (sequence_map lt (indices) 2))"
        )
        report = run_tracr_conformance(
            program,
            lambda tokens: tuple(
                int(value) for value in execute(program, tokens).values
            ),
            atol=1.0,
            rtol=1.0,
        )
        self.assertFalse(report.ok)
        self.assertTrue(
            any("expected bool" in (case.error or "") for case in report.cases)
        )

    def test_runner_exceptions_and_bad_returns_are_captured(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])

        def exploding(tokens):
            raise RuntimeError("backend exploded")

        report = run_tracr_conformance(program, exploding)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.cases), 10)
        for case in report.cases:
            self.assertFalse(case.ok)
            self.assertIn("RuntimeError: backend exploded", case.error)

        bad_returns = run_tracr_conformance(program, lambda tokens: "abc")
        self.assertFalse(bad_returns.ok)
        self.assertIn("TypeError", bad_returns.cases[0].error)

        wrong_length = run_tracr_conformance(program, lambda tokens: (1, 2, 3))
        self.assertFalse(wrong_length.ok)
        self.assertIn("length mismatch", wrong_length.cases[0].error)

    def test_custom_cases_and_metadata(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        cases = [ConformanceCase("two", ("a", "b"))]
        report = run_tracr_conformance(
            program,
            lambda tokens: (0.0,) * len(tokens),
            cases=cases,
            backend="fake",
            compile_seconds=0.5,
            artifact_bytes=10,
            notes=["fake metadata"],
        )
        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(len(report.cases), 1)
        self.assertEqual(report.compile_seconds, 0.5)
        self.assertEqual(report.artifact_bytes, 10)
        self.assertIn("fake metadata", report.notes)
        json.dumps(report.to_dict())

    def test_conformance_argument_validation(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        runner = lambda tokens: tuple(execute(program, tokens).values)
        with self.assertRaises(TypeError):
            run_tracr_conformance(object(), runner)
        with self.assertRaises(TypeError):
            run_tracr_conformance(program, runner, cases=[("a",)])
        with self.assertRaises(TypeError):
            run_tracr_conformance(program, runner=1)
        with self.assertRaises(ValueError):
            run_tracr_conformance(program, runner, backend="")
        with self.assertRaises(ValueError):
            run_tracr_conformance(program, runner, atol=-1)
        with self.assertRaises(ValueError):
            run_tracr_conformance(program, runner, rtol=float("nan"))
        with self.assertRaises(ValueError):
            run_tracr_conformance(program, runner, compile_seconds=-1)
        with self.assertRaises(ValueError):
            run_tracr_conformance(program, runner, artifact_bytes=-1)

    def test_case_validation(self):
        with self.assertRaises(ValueError):
            ConformanceCase("", ())
        with self.assertRaises(TypeError):
            ConformanceCase("bad", "abc")
        with self.assertRaises(TypeError):
            ConformanceCase("bad", ("a", 1))


if __name__ == "__main__":
    unittest.main()
