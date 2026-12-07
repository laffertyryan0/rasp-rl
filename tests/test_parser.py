import unittest

import rasp_r1
from rasp_r1.ast import (
    BinaryFunction,
    DSLError,
    DSLTypeError,
    Indices,
    Literal,
    Map,
    Mode,
    Predicate,
    Program,
    ResourceLimitError,
    ResourceLimits,
    Select,
    SequenceMap,
    Tokens,
    UnaryFunction,
)
from rasp_r1.parser import (
    ParseError,
    parse_expression,
    parse_program,
    tokenize,
)
from rasp_r1.types import FLOAT, INT, SequenceType


class ParserExampleTests(unittest.TestCase):
    def test_previous_index_example(self):
        program = parse_program(
            """
            (program previous_index causal
              (aggregate
                (select (indices) (sequence_map sub (indices) 1) eq :causal true)
                (indices)))
            """
        )
        self.assertEqual(program.name, "previous_index")
        self.assertIs(program.mode, Mode.CAUSAL)
        self.assertEqual(program.validate(), SequenceType(FLOAT, causal=True))
        self.assertEqual(program.extensions(), ())

    def test_occurrence_count_example(self):
        program = parse_program(
            """
            (program occurrence_count_so_far causal
              (selector_width
                (select (tokens) (tokens) eq :causal true)))
            """
        )
        self.assertEqual(program.validate(), SequenceType(INT, causal=True))

    def test_prefix_sum_example_reports_extension(self):
        program = parse_program(
            "(program prefix_index_sum causal (prefix_sum (indices)))"
        )
        self.assertEqual(program.validate(), SequenceType(INT, causal=True))
        self.assertEqual(program.extensions(), ("prefix_sum",))

    def test_explicit_full_sequence_mode(self):
        program = parse_program(
            """
            (program full_count full_sequence
              (selector_width (select (tokens) (tokens) eq :causal false)))
            """
        )
        self.assertIs(program.mode, Mode.FULL_SEQUENCE)
        self.assertEqual(program.validate(), SequenceType(INT, causal=False))

    def test_all_primitives_compose(self):
        program = parse_program(
            """
            (program everything full_sequence
              (aggregate
                (selector_and
                  (selector_or
                    (select (tokens) (tokens) eq :causal false)
                    (selector_not (select (indices) (indices) lt :causal true)))
                  (select (indices) (indices) le :causal true))
                (sequence_map add
                  (map neg (indices))
                  (map indicator (sequence_map gt (indices) 0)))))
            """
        )
        self.assertEqual(program.validate(), SequenceType(FLOAT, causal=True))
        self.assertEqual(program.extensions(), ())


class ParserExpressionTests(unittest.TestCase):
    def test_literals(self):
        cases = {
            "true": True,
            "false": False,
            "-42": -42,
            "+7": 7,
            "1.5": 1.5,
            ".5": 0.5,
            "1.": 1.0,
            "1e3": 1000.0,
            "-2.5e-2": -0.025,
            '"hello"': "hello",
            '"a\\nb"': "a\nb",
            '"quote: \\""': 'quote: "',
            '"\\u00e9"': "é",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(parse_expression(source), Literal(expected))

    def test_inputs_and_unary_map(self):
        self.assertEqual(parse_expression("(tokens)"), Tokens())
        self.assertEqual(parse_expression("(indices)"), Indices())
        self.assertEqual(
            parse_expression("(map neg (indices))"),
            Map(UnaryFunction.NEG, Indices()),
        )

    def test_select_orientation_and_causal_flag(self):
        default = parse_expression("(select (tokens) (tokens) eq)")
        self.assertIsInstance(default, Select)
        self.assertEqual(default.keys, Tokens())
        self.assertEqual(default.queries, Tokens())
        self.assertIs(default.predicate, Predicate.EQ)
        self.assertIs(default.causal, True)

        explicit = parse_expression(
            "(select (indices) (sequence_map sub (indices) 1) eq :causal false)"
        )
        self.assertIs(explicit.causal, False)
        self.assertEqual(
            explicit.queries,
            SequenceMap(
                __import__("rasp_r1").ast.BinaryFunction.SUB,
                Indices(),
                Literal(1),
            ),
        )

    def test_tokenize_reports_locations(self):
        tokens = tokenize('(program p\n  (indices))')
        self.assertEqual(
            [(token.kind, token.value, token.line, token.column) for token in tokens],
            [
                ("lparen", "(", 1, 1),
                ("atom", "program", 1, 2),
                ("atom", "p", 1, 10),
                ("lparen", "(", 2, 3),
                ("atom", "indices", 2, 4),
                ("rparen", ")", 2, 11),
                ("rparen", ")", 2, 12),
            ],
        )


class ParserValidationIntegrationTests(unittest.TestCase):
    def test_default_validation_rejects_noncausal_body(self):
        source = (
            "(program p (selector_width "
            "(select (indices) (indices) le :causal false)))"
        )
        with self.assertRaises(DSLTypeError):
            parse_program(source)
        program = parse_program(source, validate=False)
        with self.assertRaises(DSLTypeError):
            program.validate()

    def test_custom_limits_apply_after_raw_parse(self):
        parsed = parse_program(
            "(program p (sequence_map add (indices) 1))", validate=False
        )
        limited = Program(
            parsed.name,
            parsed.body,
            parsed.mode,
            ResourceLimits(max_nodes=2),
        )
        with self.assertRaises(ResourceLimitError):
            limited.validate()

    def test_integer_literal_bound_is_enforced(self):
        with self.assertRaises(ResourceLimitError):
            parse_program(
                "(program p (sequence_map add (indices) 9223372036854775808))"
            )

    def test_parse_error_is_dsl_error(self):
        self.assertTrue(issubclass(ParseError, DSLError))

    def test_package_exports(self):
        self.assertIs(rasp_r1.parse_program, parse_program)
        self.assertIs(rasp_r1.parse_expression, parse_expression)
        self.assertIs(rasp_r1.ParseError, ParseError)


class ParserErrorTests(unittest.TestCase):
    def assert_parse_error(self, source):
        with self.assertRaises(ParseError):
            parse_program(source)

    def test_empty_and_non_string_sources(self):
        self.assert_parse_error("")
        with self.assertRaises(ParseError):
            parse_program(None)

    def test_program_form_required(self):
        for source in (
            "(indices)",
            "(foo p (indices))",
            "(program)",
            "(program p)",
            "(program p (indices)",
            "(program 9bad (indices))",
        ):
            with self.subTest(source=source):
                self.assert_parse_error(source)

    def test_unknown_primitives_and_functions(self):
        for source in (
            "(program p (nope))",
            "(program p (map unknown (indices)))",
            "(program p (sequence_map unknown (indices) (indices)))",
            "(program p (select (indices) (indices) bogus))",
        ):
            with self.subTest(source=source):
                self.assert_parse_error(source)

    def test_arity_and_missing_tokens(self):
        for source in (
            "(program p (map neg))",
            "(program p (sequence_map add (indices)))",
            "(program p (select (indices) (indices)))",
            "(program p (select (indices) (indices) eq :causal))",
            "(program p (select (indices) (indices) eq :causal true extra))",
            "(program p (aggregate (indices)))",
            "(program p (selector_not))",
            "(program p (prefix_sum))",
        ):
            with self.subTest(source=source):
                self.assert_parse_error(source)

    def test_bad_boolean_and_literals(self):
        for source in (
            "(program p (select (indices) (indices) eq :causal yes))",
            "(program p nan)",
            "(program p (sequence_map add (indices) 1e999))",
            '(program p (sequence_map add (indices) "bad\\qescape"))',
        ):
            with self.subTest(source=source):
                self.assert_parse_error(source)

    def test_trailing_input_rejected(self):
        for source in (
            "(program p (indices)) trailing",
            "(program p (indices) (indices))",
        ):
            with self.subTest(source=source):
                self.assert_parse_error(source)
        with self.assertRaises(ParseError):
            parse_expression("(indices) (tokens)")

    def test_nesting_limit_fails_cleanly(self):
        source = "(map neg " * 300 + "(indices)" + ")" * 300
        with self.assertRaises(ParseError):
            parse_expression(source)
        with self.assertRaises(ValueError):
            parse_expression("(indices)", max_nesting=0)


if __name__ == "__main__":
    unittest.main()