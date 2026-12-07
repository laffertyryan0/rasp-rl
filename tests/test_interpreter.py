import random
import unittest

import rasp_r1
from rasp_r1.ast import (
    BinaryFunction,
    DSLTypeError,
    Indices,
    Literal,
    Map,
    Mode,
    Predicate,
    Program,
    ResourceLimits,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Tokens,
    UnaryFunction,
)
from rasp_r1.interpreter import (
    ExecutionError,
    InputError,
    NumericError,
    RuntimeLimitError,
    RuntimeLimits,
    execute,
    execute_source,
    verify_causal_prefix,
)
from rasp_r1.parser import parse_program
from rasp_r1.reference import REFERENCE_PROGRAMS


class InterpreterPrimitiveTests(unittest.TestCase):
    def test_inputs_and_literals(self):
        self.assertEqual(execute(Program("tokens", Tokens()), ["a", "b"]).values,
                         ("a", "b"))
        self.assertEqual(execute(Program("indices", Indices()), ["a", "b"]).values,
                         (0, 1))
        self.assertEqual(execute(Program("empty", Indices()), []).values, ())
        with self.assertRaises(DSLTypeError):
            execute(Program("scalar", Literal(1)), ["a"])

    def test_map_and_sequence_map(self):
        body = SequenceMap(
            BinaryFunction.ADD,
            Map(UnaryFunction.NEG, Indices()),
            Literal(1.5),
        )
        self.assertEqual(execute(Program("p", body), list("abc")).values,
                         (1.5, 0.5, -0.5))
        indicator = Map(
            UnaryFunction.INDICATOR,
            SequenceMap(BinaryFunction.GT, Indices(), Literal(0)),
        )
        self.assertEqual(execute(Program("p", indicator), list("abc")).values,
                         (0, 1, 1))
        logical = SequenceMap(
            BinaryFunction.AND,
            SequenceMap(BinaryFunction.LT, Indices(), Literal(2)),
            SequenceMap(BinaryFunction.GE, Indices(), Literal(1)),
        )
        self.assertEqual(execute(Program("p", logical), list("abc")).values,
                         (False, True, False))
        token_eq = SequenceMap(BinaryFunction.EQ, Tokens(), Literal("x"))
        self.assertEqual(execute(Program("p", token_eq), ["x", "y"]).values,
                         (True, False))

    def test_select_orientation_and_width(self):
        # selector[i, j] = (keys[j] < queries[i]); causal mask keeps j <= i.
        body = SelectorWidth(
            Select(Indices(), SequenceMap(BinaryFunction.SUB, Indices(), Literal(1)),
                   Predicate.LT, causal=True)
        )
        self.assertEqual(execute(Program("p", body), list("abcd")).values,
                         (0, 0, 1, 2))
        full = SelectorWidth(
            Select(Indices(), Indices(), Predicate.LT, causal=False)
        )
        self.assertEqual(
            execute(Program("p", full, mode=Mode.FULL_SEQUENCE), list("abcd")).values,
            (0, 1, 2, 3),
        )

    def test_selector_logic(self):
        lt = Select(Indices(), Indices(), Predicate.LT, causal=True)
        eq = Select(Indices(), Indices(), Predicate.EQ, causal=True)
        union = SelectorWidth(SelectorOr(lt, eq))
        self.assertEqual(execute(Program("p", union), list("abcd")).values,
                         (1, 2, 3, 4))
        complement = SelectorWidth(SelectorNot(lt))
        self.assertEqual(
            execute(Program("p", complement, mode=Mode.FULL_SEQUENCE),
                    list("abcd")).values,
            (4, 3, 2, 1),
        )
        masked = SelectorWidth(
            SelectorAnd(SelectorNot(lt),
                        Select(Indices(), Indices(), Predicate.LE, causal=True))
        )
        self.assertEqual(execute(Program("p", masked), list("abcd")).values,
                         (1, 1, 1, 1))

    def test_aggregate_defaults_and_numeric_result(self):
        empty = Program(
            "empty_default",
            __import__("rasp_r1").ast.Aggregate(
                Select(Indices(), SequenceMap(BinaryFunction.SUB, Indices(),
                                              Literal(1)),
                       Predicate.EQ, causal=True),
                Indices(),
            ),
        )
        self.assertEqual(execute(empty, list("ab")).values, (0.0, 0.0))
        average = REFERENCE_PROGRAMS["average_occurrence_index"][0]
        self.assertEqual(execute_source(average, ["a", "b", "a"]).values,
                         (0.0, 1.0, 1.0))

    def test_prefix_sum_preserves_type(self):
        ints = execute_source("(program p (prefix_sum (indices)))", list("abc"))
        self.assertEqual(ints.values, (0, 1, 3))
        self.assertTrue(all(type(value) is int for value in ints.values))
        floats = execute_source(
            "(program p (prefix_sum (sequence_map mul (indices) 0.5)))",
            list("abc"),
        )
        self.assertEqual(floats.values, (0.0, 0.5, 1.5))
        self.assertTrue(all(type(value) is float for value in floats.values))

    def test_execution_result_accounting(self):
        result = execute_source("(program p (prefix_sum (indices)))", list("abc"))
        self.assertEqual(result.program, "p")
        self.assertIs(result.mode, Mode.CAUSAL)
        self.assertEqual(result.extensions, ("prefix_sum",))
        self.assertGreater(result.steps, 0)
        self.assertGreater(result.workspace_cells, 0)
        self.assertEqual(
            execute_source("(program p (prefix_sum (indices)))", []).values, ()
        )


class ReferenceDifferentialTests(unittest.TestCase):
    def test_fixed_edge_cases(self):
        cases = [
            [],
            ["only"],
            ["a", "a", "a"],
            ["a", "b", "a", "b"],
            list("abracadabra"),
            [str(i % 3) for i in range(33)],
        ]
        for name, (source, reference) in REFERENCE_PROGRAMS.items():
            for tokens in cases:
                with self.subTest(program=name, tokens=tokens):
                    self.assertEqual(
                        execute_source(source, tokens).values,
                        reference(tokens),
                    )

    def test_randomized_tokens_and_held_out_lengths(self):
        rng = random.Random(20261207)
        lengths = list(range(0, 12)) + [31, 32, 33, 63, 64, 65]
        for name, (source, reference) in REFERENCE_PROGRAMS.items():
            for length in lengths:
                for _ in range(5):
                    tokens = [rng.choice(["a", "b", "c", "d"]) for _ in range(length)]
                    with self.subTest(program=name, length=length, tokens=tokens):
                        self.assertEqual(
                            execute_source(source, tokens).values,
                            reference(tokens),
                        )


class PrefixInvarianceTests(unittest.TestCase):
    def test_all_reference_causal_programs_are_prefix_invariant(self):
        rng = random.Random(7)
        for name, (source, _) in REFERENCE_PROGRAMS.items():
            program = parse_program(source)
            if program.mode is not Mode.CAUSAL:
                continue
            for length in list(range(9)) + [17, 33]:
                tokens = [rng.choice(["a", "b", "c"]) for _ in range(length)]
                with self.subTest(program=name, length=length):
                    report = verify_causal_prefix(program, tokens)
                    self.assertTrue(report.ok)
                    self.assertEqual(report.mismatch_prefix, None)

    def test_verifier_detects_full_sequence_dependence(self):
        program = parse_program(REFERENCE_PROGRAMS["full_token_count"][0])
        report = verify_causal_prefix(program, ["a", "b", "a"])
        self.assertFalse(report.ok)
        self.assertEqual(report.mismatch_prefix, 1)
        self.assertEqual(report.expected, (2,))
        self.assertEqual(report.actual, (1,))

    def test_prefix_sampling_for_long_inputs(self):
        program = parse_program(REFERENCE_PROGRAMS["occurrence_count_so_far"][0])
        tokens = [chr(97 + i % 5) for i in range(200)]
        report = verify_causal_prefix(program, tokens, max_prefix_checks=8)
        self.assertTrue(report.ok)
        self.assertLessEqual(len(report.checked_prefixes), 8)
        self.assertIn(0, report.checked_prefixes)
        self.assertIn(200, report.checked_prefixes)
        with self.assertRaises(ValueError):
            verify_causal_prefix(program, tokens, max_prefix_checks=0)
        with self.assertRaises(InputError):
            verify_causal_prefix(program, tokens, prefix_lengths=[201])


class RuntimeLimitTests(unittest.TestCase):
    def test_sequence_length_bound(self):
        program = Program(
            "p", Indices(), limits=ResourceLimits(max_sequence_length=3)
        )
        self.assertEqual(execute(program, list("abc")).values, (0, 1, 2))
        with self.assertRaises(InputError):
            execute(program, list("abcd"))

    def test_input_validation(self):
        program = Program("p", Indices())
        for bad in (None, "abc", b"abc", [1], ["a", 1], [None]):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                execute(program, bad)

    def test_invalid_program_rejected_before_execution(self):
        bad = Program(
            "bad",
            SelectorWidth(Select(Indices(), Indices(), Predicate.LE, causal=False)),
        )
        with self.assertRaises(DSLTypeError):
            execute(bad, ["a"])

    def test_step_bound(self):
        program = Program("p", SelectorWidth(Select(Tokens(), Tokens(), Predicate.EQ)))
        with self.assertRaises(RuntimeLimitError):
            execute(program, list("abcd"), runtime_limits=RuntimeLimits(max_steps=4))
        self.assertEqual(
            execute(program, list("abcd"),
                    runtime_limits=RuntimeLimits(max_steps=1000)).values,
            (1, 1, 1, 1),
        )

    def test_workspace_bound_counts_dense_selectors(self):
        program = Program("p", SelectorWidth(Select(Indices(), Indices(), Predicate.LE)))
        with self.assertRaises(RuntimeLimitError):
            execute(program, list("abcd"),
                    runtime_limits=RuntimeLimits(max_workspace_cells=27))
        result = execute(program, list("abcd"),
                         runtime_limits=RuntimeLimits(max_workspace_cells=28))
        self.assertEqual(result.values, (1, 2, 3, 4))
        self.assertGreaterEqual(result.workspace_cells, 28)

    def test_integer_overflow_is_rejected(self):
        program = Program(
            "p",
            SequenceMap(BinaryFunction.ADD, Indices(), Literal(10)),
            limits=ResourceLimits(max_abs_int=10),
        )
        with self.assertRaises(NumericError):
            execute(program, list("abc"))

    def test_float_overflow_is_rejected(self):
        program = Program(
            "p",
            SequenceMap(
                BinaryFunction.MUL,
                SequenceMap(BinaryFunction.MUL, Indices(), Literal(1e308)),
                Literal(1e308),
            ),
        )
        with self.assertRaises(NumericError):
            execute(program, list("abc"))

    def test_runtime_limit_validation(self):
        for limits in (
            RuntimeLimits(max_steps=0),
            RuntimeLimits(max_steps=True),
            RuntimeLimits(max_workspace_cells=-1),
            RuntimeLimits(max_workspace_cells=1.5),
        ):
            with self.subTest(limits=limits), self.assertRaises(Exception):
                execute(Program("p", Indices()), ["a"], runtime_limits=limits)
        with self.assertRaises(ExecutionError):
            execute(Program("p", Indices()), ["a"], runtime_limits=object())


class AdversarialVerifierTests(unittest.TestCase):
    def test_duplicate_tokens_and_boundaries(self):
        program = parse_program(REFERENCE_PROGRAMS["occurrence_count_so_far"][0])
        self.assertEqual(execute(program, list("aaaa")).values, (1, 2, 3, 4))
        previous = parse_program(REFERENCE_PROGRAMS["previous_index"][0])
        values = execute(previous, list("abcdef")).values
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 4.0)
        self.assertEqual(len(values), 6)

    def test_empty_selection_width_and_aggregate(self):
        width_source = """(program p causal
             (selector_width
               (select (indices) (sequence_map add (indices) 100) eq :causal true)))"""
        self.assertEqual(execute_source(width_source, list("abc")).values, (0, 0, 0))
        aggregate_source = """(program p causal
             (aggregate
               (select (indices) (sequence_map add (indices) 100) eq :causal true)
               (indices)))"""
        self.assertEqual(execute_source(aggregate_source, list("abc")).values,
                         (0.0, 0.0, 0.0))

    def test_empty_input_for_every_reference_program(self):
        for name, (source, reference) in REFERENCE_PROGRAMS.items():
            with self.subTest(program=name):
                self.assertEqual(execute_source(source, []).values, reference([]))

    def test_package_exports(self):
        self.assertIs(rasp_r1.execute, execute)
        self.assertIs(rasp_r1.execute_source, execute_source)
        self.assertIs(rasp_r1.verify_causal_prefix, verify_causal_prefix)
        self.assertIs(rasp_r1.RuntimeLimits, RuntimeLimits)


if __name__ == "__main__":
    unittest.main()