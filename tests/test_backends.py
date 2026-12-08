import math
import struct
import unittest

import rasp_r1
from rasp_r1.ast import Literal, Program
from rasp_r1.backends import (
    EXACT_TOLERANCE,
    TRACR_CANDIDATE_PRIMITIVES,
    BackendError,
    BackendUnavailableError,
    ConformanceCase,
    Tolerance,
    UnsupportedConstructError,
    analyze_program,
    compare_values,
    compile_with_tracr,
    run_conformance,
    standard_conformance_cases,
    tracr_availability,
    tracr_capability_report,
)
from rasp_r1.interpreter import execute
from rasp_r1.parser import parse_program
from rasp_r1.reference import REFERENCE_PROGRAMS


def _reference_program(name):
    return parse_program(REFERENCE_PROGRAMS[name][0])


def _oracle(program, inputs):
    return execute(program, inputs).values


def _float32(value):
    return struct.unpack("!f", struct.pack("!f", value))[0]


class CapabilityAnalysisTests(unittest.TestCase):
    def test_candidate_reference_programs_are_accepted(self):
        for name in (
            "previous_index",
            "occurrence_count_so_far",
            "average_occurrence_index",
            "full_token_count",
            "strict_prefix_width",
            "causal_or_width",
        ):
            requirements = analyze_program(_reference_program(name))
            self.assertTrue(requirements.candidate_subset, name)
            self.assertEqual(requirements.issues, (), name)
            self.assertEqual(requirements.extensions, (), name)
            self.assertTrue(requirements.output_type.startswith("seq<"))

    def test_extension_and_selector_complement_are_excluded(self):
        prefix = analyze_program(_reference_program("prefix_index_sum"))
        self.assertFalse(prefix.candidate_subset)
        self.assertEqual([issue.primitive for issue in prefix.issues], ["prefix_sum"])
        self.assertEqual(prefix.extensions, ("prefix_sum",))

        complement = analyze_program(_reference_program("causal_complement_width"))
        self.assertFalse(complement.candidate_subset)
        self.assertEqual(
            [issue.primitive for issue in complement.issues], ["selector_not"]
        )

    def test_float_literals_are_excluded_and_reported(self):
        program = parse_program(
            "(program float_literal causal (sequence_map add (indices) 0.5))"
        )
        requirements = analyze_program(program)
        self.assertFalse(requirements.candidate_subset)
        self.assertTrue(requirements.uses_float_literals)
        self.assertEqual(
            [issue.primitive for issue in requirements.issues], ["literal"]
        )

    def test_literals_and_primitive_counts_are_reported(self):
        program = parse_program(
            """(program facts causal
                 (sequence_map add
                   (sequence_map mul (indices) -3)
                   (map indicator (sequence_map eq (tokens) "tok"))))"""
        )
        requirements = analyze_program(program)
        self.assertEqual(requirements.token_literals, ("tok",))
        self.assertEqual(requirements.max_abs_int_literal, 3)
        self.assertFalse(requirements.uses_float_literals)
        counts = dict(requirements.primitive_counts)
        self.assertEqual(counts["sequence_map"], 3)
        self.assertEqual(counts["map"], 1)
        self.assertEqual(counts["tokens"], 1)
        self.assertEqual(requirements.primitives, tuple(sorted(counts)))

    def test_invalid_program_is_rejected(self):
        with self.assertRaises(rasp_r1.DSLError):
            analyze_program(Program("bad", Literal(1)))
        with self.assertRaises(BackendError):
            analyze_program("not a program")

    def test_standard_cases_cover_candidate_primitives(self):
        cases = standard_conformance_cases()
        self.assertTrue(cases)
        covered = set()
        for case in cases:
            requirements = analyze_program(case.program)
            self.assertTrue(requirements.candidate_subset, case.name)
            covered.update(requirements.primitives)
        self.assertEqual(covered, set(TRACR_CANDIDATE_PRIMITIVES))


class AvailabilityTests(unittest.TestCase):
    def test_dependency_probe_is_consistent(self):
        availability = tracr_availability()
        self.assertEqual(availability.backend, "tracr")
        self.assertEqual(
            tuple(dependency.name for dependency in availability.dependencies),
            ("tracr", "jax", "haiku", "numpy"),
        )
        self.assertEqual(
            availability.available,
            all(dependency.available for dependency in availability.dependencies),
        )
        self.assertEqual(
            availability.missing,
            tuple(
                dependency.name
                for dependency in availability.dependencies
                if not dependency.available
            ),
        )

    def test_capability_report_is_explicitly_unverified(self):
        report = tracr_capability_report()
        self.assertEqual(report.backend, "tracr")
        self.assertFalse(report.locally_verified)
        self.assertEqual(report.candidate_primitives, TRACR_CANDIDATE_PRIMITIVES)
        self.assertTrue(report.requirements)
        self.assertTrue(
            any("No compile time" in note for note in report.notes)
        )
        self.assertEqual(
            report.dependency_available, tracr_availability().available
        )
        self.assertEqual(report.missing_dependencies, tracr_availability().missing)


class CompileGateTests(unittest.TestCase):
    def test_unsupported_constructs_fail_before_dependency_check(self):
        with self.assertRaises(UnsupportedConstructError) as caught:
            compile_with_tracr(
                _reference_program("prefix_index_sum"),
                sequence_length=8,
                vocabulary=("a",),
            )
        self.assertEqual(caught.exception.backend, "tracr")
        self.assertEqual(
            [issue.primitive for issue in caught.exception.issues], ["prefix_sum"]
        )

    def test_compile_arguments_are_validated(self):
        program = _reference_program("previous_index")
        for length in (0, -1, True, 1.5):
            with self.assertRaises(BackendError):
                compile_with_tracr(
                    program, sequence_length=length, vocabulary=("a",)
                )
        with self.assertRaises(BackendError):
            compile_with_tracr(
                program,
                sequence_length=program.limits.max_sequence_length + 1,
                vocabulary=("a",),
            )
        for vocabulary in ((), ("a", "a"), ("a", 1), "abc"):
            with self.assertRaises(BackendError):
                compile_with_tracr(
                    program, sequence_length=4, vocabulary=vocabulary
                )

    def test_vocabulary_must_cover_token_literals(self):
        program = parse_program(
            '(program token_equality causal '
            '(map indicator (sequence_map eq (tokens) "a")))'
        )
        with self.assertRaises(BackendError) as caught:
            compile_with_tracr(
                program, sequence_length=4, vocabulary=("b",)
            )
        self.assertIn("missing token literals", str(caught.exception))

    def test_valid_candidate_reaches_dependency_gate(self):
        program = _reference_program("previous_index")
        availability = tracr_availability()
        if availability.available:
            with self.assertRaises(BackendError) as caught:
                compile_with_tracr(
                    program, sequence_length=8, vocabulary=("a", "b")
                )
            self.assertIn("adapter", str(caught.exception))
        else:
            with self.assertRaises(BackendUnavailableError) as caught:
                compile_with_tracr(
                    program, sequence_length=8, vocabulary=("a", "b")
                )
            self.assertIn("No network install", str(caught.exception))


class ComparisonTests(unittest.TestCase):
    def test_exact_values(self):
        comparison = compare_values(
            (True, 1, 1.5, "a"), (True, 1, 1.5, "a")
        )
        self.assertTrue(comparison.ok)
        self.assertEqual(comparison.max_abs_error, 0.0)

    def test_length_mismatch(self):
        comparison = compare_values((1, 2), (1,))
        self.assertFalse(comparison.ok)
        self.assertEqual(comparison.mismatch_index, 1)
        self.assertIn("length mismatch", comparison.message)

    def test_bool_and_int_are_not_interchangeable(self):
        comparison = compare_values((True,), (1,))
        self.assertFalse(comparison.ok)
        self.assertEqual(comparison.mismatch_index, 0)
        self.assertIn("bool", comparison.message)

    def test_int_float_policy(self):
        strict = compare_values((1,), (1.0,))
        self.assertFalse(strict.ok)
        self.assertIn("numeric type mismatch", strict.message)
        relaxed = compare_values(
            (1,), (1.0,), tolerance=Tolerance(allow_int_float=True)
        )
        self.assertTrue(relaxed.ok)

    def test_float_tolerance_and_error(self):
        exact = compare_values((1.0,), (1.0 + 1e-9,))
        self.assertFalse(exact.ok)
        self.assertGreater(exact.max_abs_error, 0.0)
        close = compare_values(
            (1.0,), (1.0 + 1e-9,), tolerance=Tolerance(atol=1e-8)
        )
        self.assertTrue(close.ok)
        self.assertAlmostEqual(close.max_abs_error, 1e-9)
        relative = compare_values(
            (100.0,), (101.0,), tolerance=Tolerance(rtol=0.02)
        )
        self.assertTrue(relative.ok)

    def test_non_finite_backend_output_is_rejected(self):
        comparison = compare_values((1.0,), (float("nan"),))
        self.assertFalse(comparison.ok)
        self.assertIn("non-finite", comparison.message)
        comparison = compare_values((1.0,), (float("inf"),))
        self.assertFalse(comparison.ok)

    def test_invalid_tolerance_and_inputs(self):
        for kwargs in (
            {"atol": -1.0},
            {"rtol": -0.5},
            {"atol": float("inf")},
            {"atol": True},
            {"allow_int_float": 1},
        ):
            with self.assertRaises(ValueError):
                Tolerance(**kwargs)
        with self.assertRaises(TypeError):
            compare_values("abc", ("a",))
        with self.assertRaises(TypeError):
            compare_values((1,), (1,), tolerance="exact")


class ConformanceHarnessTests(unittest.TestCase):
    def test_interpreter_oracle_passes_standard_cases(self):
        cases = standard_conformance_cases()
        report = run_conformance("interpreter-oracle", _oracle, cases)
        self.assertTrue(report.ok, report.failures[:1])
        self.assertEqual(report.failures, ())
        self.assertEqual(report.max_abs_error, 0.0)
        self.assertEqual(len(report.cases), len(cases))
        self.assertIsNone(report.compile_seconds)
        self.assertIsNone(report.artifact_bytes)
        self.assertTrue(all(case.seconds >= 0.0 for case in report.cases))

    def test_approximate_backend_requires_declared_tolerance(self):
        cases = standard_conformance_cases()

        def float32_runner(program, inputs):
            return tuple(
                _float32(value) if isinstance(value, float) else value
                for value in execute(program, inputs).values
            )

        exact = run_conformance("float32", float32_runner, cases)
        self.assertFalse(exact.ok)
        self.assertGreater(exact.max_abs_error, 0.0)
        self.assertTrue(
            any(
                failure.mismatch_index is not None
                for failure in exact.failures
            )
        )

        tolerant = run_conformance(
            "float32",
            float32_runner,
            cases,
            tolerance=Tolerance(atol=1e-6),
            compile_seconds=0.25,
            artifact_bytes=1234,
        )
        self.assertTrue(tolerant.ok, tolerant.failures[:1])
        self.assertEqual(tolerant.compile_seconds, 0.25)
        self.assertEqual(tolerant.artifact_bytes, 1234)

    def test_broken_backend_reports_mismatch_location(self):
        def off_by_one(program, inputs):
            values = execute(program, inputs).values
            return tuple(
                value + 1
                if isinstance(value, int) and not isinstance(value, bool)
                else value
                for value in values
            )

        cases = tuple(
            case
            for case in standard_conformance_cases()
            if case.name.startswith("smoke/indices/") and case.length == 1
        )
        self.assertTrue(cases)
        report = run_conformance("off-by-one", off_by_one, cases)
        self.assertFalse(report.ok)
        failure = report.failures[0]
        self.assertEqual(failure.mismatch_index, 0)
        self.assertEqual(failure.expected, (0,))
        self.assertEqual(failure.actual, (1,))

    def test_backend_exception_is_a_case_failure(self):
        def broken(program, inputs):
            raise RuntimeError("backend exploded")

        cases = standard_conformance_cases()[:1]
        report = run_conformance("broken", broken, cases)
        self.assertFalse(report.ok)
        self.assertIn("RuntimeError", report.failures[0].error)
        self.assertIn("backend exploded", report.failures[0].error)

    def test_harness_validates_arguments(self):
        cases = standard_conformance_cases()[:1]
        with self.assertRaises(ValueError):
            run_conformance("", _oracle, cases)
        with self.assertRaises(TypeError):
            run_conformance("x", None, cases)
        with self.assertRaises(TypeError):
            run_conformance("x", _oracle, "not cases")
        with self.assertRaises(TypeError):
            run_conformance("x", _oracle, [object()])
        with self.assertRaises(ValueError):
            run_conformance("x", _oracle, cases, compile_seconds=-1.0)
        with self.assertRaises(ValueError):
            run_conformance("x", _oracle, cases, compile_seconds=True)
        with self.assertRaises(ValueError):
            run_conformance("x", _oracle, cases, artifact_bytes=-1)
        with self.assertRaises(ValueError):
            run_conformance("x", _oracle, cases, artifact_bytes=1.5)
        empty = run_conformance("empty", _oracle, ())
        self.assertTrue(empty.ok)
        self.assertEqual(empty.cases, ())

    def test_case_validation(self):
        program = _reference_program("previous_index")
        case = ConformanceCase("list-inputs", program, ["a", "b"])
        self.assertEqual(case.inputs, ("a", "b"))
        with self.assertRaises(ValueError):
            ConformanceCase("", program, ())
        with self.assertRaises(ValueError):
            ConformanceCase("bad", "program", ())
        with self.assertRaises(ValueError):
            ConformanceCase("bad", program, "abc")
        with self.assertRaises(ValueError):
            ConformanceCase("bad", program, ("a", 1))


class StandardCaseTests(unittest.TestCase):
    def test_case_names_are_unique_and_cover_boundaries(self):
        cases = standard_conformance_cases()
        names = [case.name for case in cases]
        self.assertEqual(len(names), len(set(names)))
        lengths = {case.length for case in cases}
        self.assertIn(0, lengths)
        self.assertIn(1, lengths)
        self.assertIn(32, lengths)
        self.assertTrue(
            any(case.inputs == ("a", "b", "a", "c", "b", "a") for case in cases)
        )

    def test_candidate_filter_excludes_extension_and_complement(self):
        candidate_names = {
            case.program.name for case in standard_conformance_cases()
        }
        self.assertNotIn("prefix_index_sum", candidate_names)
        self.assertNotIn("causal_complement_width", candidate_names)

        all_names = {
            case.program.name
            for case in standard_conformance_cases(candidate_only=False)
        }
        self.assertIn("prefix_index_sum", all_names)
        self.assertIn("causal_complement_width", all_names)
        self.assertGreater(len(all_names), len(candidate_names))

    def test_package_exports(self):
        for name in (
            "analyze_program",
            "compare_values",
            "compile_with_tracr",
            "run_conformance",
            "standard_conformance_cases",
            "tracr_availability",
            "tracr_capability_report",
            "BackendUnavailableError",
            "UnsupportedConstructError",
            "Tolerance",
            "EXACT_TOLERANCE",
        ):
            self.assertTrue(hasattr(rasp_r1, name), name)
        self.assertTrue(math.isclose(EXACT_TOLERANCE.atol, 0.0))


if __name__ == "__main__":
    unittest.main()