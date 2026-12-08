import json
import unittest
from unittest import mock

import rasp_r1
from rasp_r1.ast import (
    BinaryFunction,
    DSLTypeError,
    Indices,
    Literal,
    Map,
    Program,
    SequenceMap,
    Tokens,
    UnaryFunction,
)
from rasp_r1.interpreter import execute
from rasp_r1.parser import parse_program
from rasp_r1.reference import REFERENCE_PROGRAMS
from rasp_r1.tracr_backend import (
    BackendUnavailableError,
    CapabilityReport,
    ConformanceReport,
    ConstructReport,
    SupportLevel,
    UnsupportedConstructError,
    analyze_program,
    compile_program,
    conformance_cases,
    differential_test,
    tracr_available,
)


class TracrCapabilityTests(unittest.TestCase):
    @unittest.skipIf(
        tracr_available(), "Tracr is installed in this environment"
    )
    def test_backend_is_optional_and_not_installed_here(self):
        # The development container intentionally has no Tracr/JAX/Haiku.
        self.assertFalse(tracr_available())

    def test_reference_program_classification(self):
        expected_compilable = {
            "previous_index": True,
            "occurrence_count_so_far": True,
            "prefix_index_sum": False,
            "average_occurrence_index": True,
            "full_token_count": True,
            "strict_prefix_width": True,
            "causal_or_width": True,
            "causal_complement_width": True,
        }
        self.assertEqual(set(REFERENCE_PROGRAMS), set(expected_compilable))
        for name, (source, _reference) in REFERENCE_PROGRAMS.items():
            with self.subTest(name=name):
                report = analyze_program(parse_program(source))
                self.assertIsInstance(report, CapabilityReport)
                self.assertEqual(report.program, name)
                self.assertEqual(report.backend, "tracr")
                self.assertEqual(report.compilable, expected_compilable[name])
                self.assertTrue(report.restrictions)
                json.dumps(report.to_dict())

    def test_causal_select_is_lowerable_and_grouped(self):
        source = REFERENCE_PROGRAMS["causal_complement_width"][0]
        report = analyze_program(parse_program(source))
        selects = [
            item for item in report.constructs if item.construct == "select"
        ]
        self.assertEqual(len(selects), 1)
        self.assertEqual(selects[0].level, SupportLevel.LOWERABLE)
        self.assertEqual(selects[0].count, 2)
        self.assertIn("SelectorAnd", selects[0].lowering)
        self.assertIn("LE", selects[0].lowering)
        self.assertTrue(
            any(item.construct == "selector_not" for item in report.constructs)
        )

    def test_prefix_sum_is_unsupported(self):
        report = analyze_program(
            parse_program("(program p causal (prefix_sum (indices)))")
        )
        self.assertFalse(report.compilable)
        prefix = [
            item for item in report.constructs if item.construct == "prefix_sum"
        ]
        self.assertEqual(len(prefix), 1)
        self.assertEqual(prefix[0].level, SupportLevel.UNSUPPORTED)
        self.assertIn("extension", prefix[0].reason)

    def test_map_and_sequence_map_classification(self):
        cases = [
            (
                Map(UnaryFunction.NEG, Indices()),
                SupportLevel.LOWERABLE,
                "LinearSequenceMap",
            ),
            (
                Map(
                    UnaryFunction.INDICATOR,
                    SequenceMap(BinaryFunction.GT, Indices(), Literal(0)),
                ),
                SupportLevel.LOWERABLE,
                "0/1",
            ),
            (
                Map(
                    UnaryFunction.NOT,
                    SequenceMap(BinaryFunction.GT, Indices(), Literal(0)),
                ),
                SupportLevel.SUPPORTED,
                "Boolean",
            ),
            (
                SequenceMap(BinaryFunction.ADD, Indices(), Literal(1)),
                SupportLevel.LOWERABLE,
                "x + 1",
            ),
            (
                SequenceMap(BinaryFunction.SUB, Literal(1), Indices()),
                SupportLevel.LOWERABLE,
                "1 - x",
            ),
            (
                SequenceMap(BinaryFunction.MUL, Indices(), Literal(3)),
                SupportLevel.LOWERABLE,
                "3 * x",
            ),
            (
                SequenceMap(BinaryFunction.EQ, Tokens(), Literal("a")),
                SupportLevel.SUPPORTED,
                "categorical",
            ),
            (
                SequenceMap(BinaryFunction.ADD, Indices(), Indices()),
                SupportLevel.UNSUPPORTED,
                "two sequences",
            ),
            (
                SequenceMap(BinaryFunction.LT, Indices(), Literal(1)),
                SupportLevel.UNSUPPORTED,
                "select",
            ),
            (
                SequenceMap(BinaryFunction.EQ, Indices(), Literal(1)),
                SupportLevel.UNSUPPORTED,
                "numeric equality",
            ),
        ]
        for body, expected_level, phrase in cases:
            with self.subTest(body=body):
                report = analyze_program(Program("p", body))
                item = next(
                    item
                    for item in report.constructs
                    if item.construct
                    in ("map", "sequence_map")
                )
                self.assertEqual(item.level, expected_level)
                self.assertIn(phrase, item.reason + item.lowering)

    def test_scalar_only_sequence_map_requires_constant_folding(self):
        body = SequenceMap(
            BinaryFunction.AND,
            SequenceMap(BinaryFunction.AND, Literal(True), Literal(False)),
            SequenceMap(BinaryFunction.GT, Indices(), Literal(0)),
        )
        report = analyze_program(Program("scalar_subexpr", body))
        self.assertFalse(report.compilable)
        self.assertTrue(
            any(
                item.construct == "sequence_map"
                and item.level is SupportLevel.UNSUPPORTED
                and "scalar-only" in item.reason
                for item in report.constructs
            )
        )

    def test_analyze_rejects_invalid_programs(self):
        with self.assertRaises(DSLTypeError):
            analyze_program(Program("bad", Literal(1)))
        with self.assertRaises(TypeError):
            analyze_program("not a program")

    def test_compile_fails_cleanly_without_backend(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        with mock.patch(
            "rasp_r1.tracr_backend.tracr_available", return_value=False
        ):
            with self.assertRaises(BackendUnavailableError) as caught:
                compile_program(program, max_seq_len=8)
        self.assertIn("not installed", str(caught.exception))

    def test_compile_rejects_unsupported_before_backend_check(self):
        program = parse_program("(program p causal (prefix_sum (indices)))")
        with mock.patch(
            "rasp_r1.tracr_backend.tracr_available", return_value=True
        ):
            with self.assertRaises(UnsupportedConstructError) as caught:
                compile_program(program)
        self.assertIsInstance(caught.exception.report, CapabilityReport)
        self.assertIn("prefix_sum", str(caught.exception))

    def test_compile_does_not_guess_when_backend_appears(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        with mock.patch(
            "rasp_r1.tracr_backend.tracr_available", return_value=True
        ):
            with self.assertRaises(NotImplementedError):
                compile_program(program)

    def test_compile_validates_max_seq_len(self):
        program = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        with mock.patch(
            "rasp_r1.tracr_backend.tracr_available", return_value=False
        ):
            for bad in (0, -1, True, 1.5):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    compile_program(program, max_seq_len=bad)
            with self.assertRaises(ValueError):
                compile_program(program, max_seq_len=4097)


class ConformanceHarnessTests(unittest.TestCase):
    def test_identity_compiled_callable_matches_exactly(self):
        for name, (source, _reference) in REFERENCE_PROGRAMS.items():
            program = parse_program(source)
            cases = conformance_cases((0, 1, 2, 5, 8))
            with self.subTest(name=name):
                report = differential_test(
                    program,
                    lambda tokens, program=program: execute(program, tokens).values,
                    cases,
                    rtol=0.0,
                    atol=0.0,
                )
                self.assertIsInstance(report, ConformanceReport)
                self.assertTrue(report.ok, report.mismatches)
                self.assertEqual(report.cases_run, len(cases))
                self.assertEqual(
                    report.compared_values,
                    sum(len(case) for case in cases),
                )
                self.assertEqual(report.max_abs_error, 0.0)
                self.assertEqual(report.mismatches, ())
                json.dumps(report.to_dict())

    def test_float_tolerance_is_explicit(self):
        program = parse_program(REFERENCE_PROGRAMS["average_occurrence_index"][0])
        cases = conformance_cases((1, 2, 5))

        def noisy(tokens):
            return tuple(
                value + 1e-7 for value in execute(program, tokens).values
            )

        self.assertTrue(differential_test(program, noisy, cases).ok)
        strict = differential_test(program, noisy, cases, rtol=0.0, atol=0.0)
        self.assertFalse(strict.ok)
        self.assertAlmostEqual(strict.max_abs_error, 1e-7)
        self.assertIn("abs error", strict.mismatches[0].detail)

    def test_wrong_values_and_lengths_are_mismatches(self):
        program = parse_program(REFERENCE_PROGRAMS["occurrence_count_so_far"][0])
        cases = [("a", "a")]
        wrong = differential_test(program, lambda tokens: (0,) * len(tokens), cases)
        self.assertFalse(wrong.ok)
        self.assertEqual(wrong.mismatches[0].expected, (1, 2))
        self.assertEqual(wrong.mismatches[0].actual, (0, 0))
        self.assertIn("position 0", wrong.mismatches[0].detail)

        short = differential_test(program, lambda tokens: (), cases)
        self.assertFalse(short.ok)
        self.assertIn("length", short.mismatches[0].detail)

    def test_compiled_exceptions_are_recorded(self):
        program = parse_program(REFERENCE_PROGRAMS["occurrence_count_so_far"][0])

        def broken(tokens):
            raise RuntimeError("boom")

        report = differential_test(program, broken, [("a",)])
        self.assertFalse(report.ok)
        self.assertIsNone(report.mismatches[0].actual)
        self.assertIn("RuntimeError", report.mismatches[0].detail)
        self.assertIn("boom", report.mismatches[0].detail)

    def test_bool_outputs_require_exact_types(self):
        program = Program(
            "is_a",
            SequenceMap(BinaryFunction.EQ, Tokens(), Literal("a")),
        )
        cases = [("a", "b")]
        exact = differential_test(
            program,
            lambda tokens: execute(program, tokens).values,
            cases,
            rtol=0.0,
            atol=0.0,
        )
        self.assertTrue(exact.ok)
        wrong_type = differential_test(
            program, lambda tokens: (1, 0), cases, rtol=0.0, atol=0.0
        )
        self.assertFalse(wrong_type.ok)
        self.assertIn("position 0", wrong_type.mismatches[0].detail)

    def test_mismatch_limit_bounds_work(self):
        program = parse_program(REFERENCE_PROGRAMS["occurrence_count_so_far"][0])
        cases = conformance_cases((1, 2, 3, 4))
        report = differential_test(
            program,
            lambda tokens: (99,) * len(tokens),
            cases,
            max_mismatches=2,
        )
        self.assertFalse(report.ok)
        self.assertEqual(len(report.mismatches), 2)
        self.assertLess(report.cases_run, len(cases))

    def test_argument_validation(self):
        program = parse_program(REFERENCE_PROGRAMS["occurrence_count_so_far"][0])
        with self.assertRaises(TypeError):
            differential_test(program, None, [])
        with self.assertRaises(ValueError):
            differential_test(program, lambda tokens: (), [], rtol=-1)
        with self.assertRaises(ValueError):
            differential_test(program, lambda tokens: (), [], atol=-1)
        with self.assertRaises(ValueError):
            differential_test(program, lambda tokens: (), [], max_mismatches=0)

    def test_conformance_cases_are_deterministic_and_bounded(self):
        first = conformance_cases((0, 1, 2, 5), seed=7)
        second = conformance_cases((0, 1, 2, 5), seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first[0], ())
        self.assertIn(("a",), first)
        self.assertIn(("a", "a"), first)
        self.assertEqual(len(first), len(set(first)))
        with self.assertRaises(ValueError):
            conformance_cases((-1,))
        with self.assertRaises(ValueError):
            conformance_cases((True,))
        with self.assertRaises(ValueError):
            conformance_cases((1,), alphabet="ab")
        with self.assertRaises(ValueError):
            conformance_cases((1,), alphabet=())

    def test_package_exports(self):
        self.assertIs(rasp_r1.analyze_program, analyze_program)
        self.assertIs(rasp_r1.compile_program, compile_program)
        self.assertIs(rasp_r1.differential_test, differential_test)
        self.assertIs(rasp_r1.conformance_cases, conformance_cases)
        self.assertIs(rasp_r1.tracr_available, tracr_available)
        self.assertIs(rasp_r1.BackendUnavailableError, BackendUnavailableError)
        self.assertIs(rasp_r1.UnsupportedConstructError, UnsupportedConstructError)
        self.assertIs(rasp_r1.SupportLevel, SupportLevel)
        self.assertIs(rasp_r1.ConstructReport, ConstructReport)


class TracrDocumentationTests(unittest.TestCase):
    def test_capability_report_document_exists(self):
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1]
        text = (root / "docs" / "TRACR.md").read_text(encoding="utf-8")
        for phrase in (
            "capability report",
            "not installed",
            "prefix_sum",
            "LinearSequenceMap",
            "BOS",
            "max_seq_len",
            "rtol",
            "atol",
            "compile cost",
            "artifact size",
            "conformance",
            "not the system IR",
        ):
            self.assertIn(phrase.lower(), text.lower())


if __name__ == "__main__":
    unittest.main()