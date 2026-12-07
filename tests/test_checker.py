"""Static typing and validation tests for the bounded RASP DSL."""

import unittest

from rasp_r1.checker import check_program, measure_ast, type_of
from rasp_r1.dsl import (
    BOOL,
    INT,
    RAT,
    SELECTOR,
    Aggregate,
    BinaryOp,
    Const,
    Expr,
    Indices,
    Map,
    Mode,
    Predicate,
    Program,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SeqType,
    SequenceMap,
    Tokens,
    TypeCheckError,
    UnaryOp,
    ValidationError,
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_INT,
    MAX_NAME_LENGTH,
    MIN_INT,
)


def selector():
    return Select(Tokens(), Tokens(), Predicate.EQ)


class LeafAndConstantTests(unittest.TestCase):
    def test_tokens_and_indices_are_int_sequences(self):
        self.assertEqual(type_of(Tokens()), SeqType(INT))
        self.assertEqual(type_of(Indices()), SeqType(INT))

    def test_integer_constant(self):
        self.assertEqual(type_of(Const(0)), SeqType(INT))
        self.assertEqual(type_of(Const(MIN_INT)), SeqType(INT))
        self.assertEqual(type_of(Const(MAX_INT)), SeqType(INT))

    def test_boolean_constant(self):
        self.assertEqual(type_of(Const(True)), SeqType(BOOL))
        self.assertEqual(type_of(Const(False)), SeqType(BOOL))

    def test_constant_out_of_range(self):
        for value in (MIN_INT - 1, MAX_INT + 1, 1 << 40):
            with self.subTest(value=value), self.assertRaises(TypeCheckError):
                type_of(Const(value))

    def test_constant_rejects_float_and_string(self):
        for value in (1.0, 1.5, "1", None):
            with self.subTest(value=value), self.assertRaises(TypeCheckError):
                type_of(Const(value))


class MapTests(unittest.TestCase):
    def test_neg_preserves_numeric_type(self):
        self.assertEqual(type_of(Map(UnaryOp.NEG, Tokens())), SeqType(INT))
        aggregate = Aggregate(selector(), Tokens())
        self.assertEqual(type_of(Map(UnaryOp.NEG, aggregate)), SeqType(RAT))

    def test_not_requires_bool(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        self.assertEqual(type_of(Map(UnaryOp.NOT, condition)), SeqType(BOOL))
        with self.assertRaises(TypeCheckError):
            type_of(Map(UnaryOp.NOT, Tokens()))

    def test_neg_rejects_bool(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        with self.assertRaises(TypeCheckError):
            type_of(Map(UnaryOp.NEG, condition))

    def test_invalid_unary_operator(self):
        with self.assertRaises(TypeCheckError):
            type_of(Map("neg", Tokens()))


class SequenceMapTests(unittest.TestCase):
    def test_integer_arithmetic(self):
        expr = SequenceMap(BinaryOp.ADD, Tokens(), Indices())
        self.assertEqual(type_of(expr), SeqType(INT))

    def test_numeric_promotion(self):
        aggregate = Aggregate(selector(), Tokens())
        for op in (BinaryOp.ADD, BinaryOp.SUB, BinaryOp.MUL, BinaryOp.MIN, BinaryOp.MAX):
            with self.subTest(op=op):
                expr = SequenceMap(op, aggregate, Const(1))
                self.assertEqual(type_of(expr), SeqType(RAT))

    def test_comparisons_return_bool_sequences(self):
        for op in (
            BinaryOp.EQ,
            BinaryOp.NE,
            BinaryOp.LT,
            BinaryOp.LE,
            BinaryOp.GT,
            BinaryOp.GE,
        ):
            with self.subTest(op=op):
                expr = SequenceMap(op, Tokens(), Const(3))
                self.assertEqual(type_of(expr), SeqType(BOOL))

    def test_boolean_equality_and_logic(self):
        left = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        right = SequenceMap(BinaryOp.LT, Tokens(), Const(9))
        self.assertEqual(type_of(SequenceMap(BinaryOp.EQ, left, right)), SeqType(BOOL))
        self.assertEqual(type_of(SequenceMap(BinaryOp.NE, left, right)), SeqType(BOOL))
        self.assertEqual(type_of(SequenceMap(BinaryOp.AND, left, right)), SeqType(BOOL))
        self.assertEqual(type_of(SequenceMap(BinaryOp.OR, left, right)), SeqType(BOOL))

    def test_arithmetic_rejects_bool(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        for op in (BinaryOp.ADD, BinaryOp.SUB, BinaryOp.MUL, BinaryOp.MIN, BinaryOp.MAX):
            with self.subTest(op=op), self.assertRaises(TypeCheckError):
                type_of(SequenceMap(op, condition, Const(1)))

    def test_logic_rejects_numeric(self):
        for op in (BinaryOp.AND, BinaryOp.OR):
            with self.subTest(op=op), self.assertRaises(TypeCheckError):
                type_of(SequenceMap(op, Tokens(), Const(1)))

    def test_ordering_rejects_bool(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        with self.assertRaises(TypeCheckError):
            type_of(SequenceMap(BinaryOp.LT, condition, condition))

    def test_equality_rejects_mixed_bool_and_numeric(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        with self.assertRaises(TypeCheckError):
            type_of(SequenceMap(BinaryOp.EQ, condition, Const(1)))

    def test_invalid_binary_operator(self):
        with self.assertRaises(TypeCheckError):
            type_of(SequenceMap("add", Tokens(), Const(1)))

    def test_operator_error_mentions_child_path(self):
        expr = SequenceMap(BinaryOp.ADD, Tokens(), Const(True))
        with self.assertRaises(TypeCheckError) as caught:
            check_program(Program(expr))
        self.assertIn("program.body.right", str(caught.exception))


class SelectTests(unittest.TestCase):
    def test_numeric_key_query_orientations(self):
        self.assertEqual(type_of(selector()), SELECTOR)
        previous = Select(
            Indices(),
            SequenceMap(BinaryOp.SUB, Indices(), Const(1)),
            Predicate.EQ,
        )
        self.assertEqual(type_of(previous), SELECTOR)
        self.assertEqual(
            type_of(Select(Tokens(), Const(5), Predicate.GE)), SELECTOR
        )

    def test_boolean_key_query_equality(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        self.assertEqual(
            type_of(Select(condition, Const(True), Predicate.EQ)), SELECTOR
        )
        self.assertEqual(
            type_of(Select(condition, condition, Predicate.NE)), SELECTOR
        )

    def test_ordering_rejects_boolean_operands(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        with self.assertRaises(TypeCheckError):
            type_of(Select(condition, Const(True), Predicate.LT))

    def test_equality_rejects_mixed_types(self):
        with self.assertRaises(TypeCheckError):
            type_of(Select(Tokens(), Const(True), Predicate.EQ))

    def test_selector_operands_must_be_sequences(self):
        with self.assertRaises(TypeCheckError):
            type_of(Select(selector(), Tokens(), Predicate.EQ))
        with self.assertRaises(TypeCheckError):
            type_of(Select(Tokens(), selector(), Predicate.EQ))

    def test_invalid_predicate(self):
        with self.assertRaises(TypeCheckError):
            type_of(Select(Tokens(), Tokens(), "eq"))


class SelectorLogicTests(unittest.TestCase):
    def test_selector_combinators(self):
        other = Select(Indices(), Const(0), Predicate.GE)
        for expr in (
            SelectorAnd(selector(), other),
            SelectorOr(selector(), other),
            SelectorNot(selector()),
        ):
            with self.subTest(expr=type(expr).__name__):
                self.assertEqual(type_of(expr), SELECTOR)

    def test_combinators_reject_sequences(self):
        with self.assertRaises(TypeCheckError):
            type_of(SelectorAnd(selector(), Tokens()))
        with self.assertRaises(TypeCheckError):
            type_of(SelectorOr(Tokens(), selector()))
        with self.assertRaises(TypeCheckError):
            type_of(SelectorNot(Tokens()))


class AggregateAndWidthTests(unittest.TestCase):
    def test_aggregate_returns_rational_sequence(self):
        self.assertEqual(
            type_of(Aggregate(selector(), Tokens())), SeqType(RAT)
        )
        self.assertEqual(
            type_of(Aggregate(selector(), Const(2))), SeqType(RAT)
        )
        rational_values = Aggregate(selector(), Tokens())
        self.assertEqual(
            type_of(Aggregate(selector(), rational_values)), SeqType(RAT)
        )

    def test_aggregate_rejects_non_selector(self):
        with self.assertRaises(TypeCheckError):
            type_of(Aggregate(Tokens(), Tokens()))

    def test_aggregate_rejects_boolean_values(self):
        condition = SequenceMap(BinaryOp.GT, Tokens(), Const(0))
        with self.assertRaises(TypeCheckError):
            type_of(Aggregate(selector(), condition))

    def test_selector_width(self):
        self.assertEqual(type_of(SelectorWidth(selector())), SeqType(INT))
        with self.assertRaises(TypeCheckError):
            type_of(SelectorWidth(Tokens()))


class ProgramValidationTests(unittest.TestCase):
    def test_valid_causal_program(self):
        previous = Aggregate(
            Select(
                Indices(),
                SequenceMap(BinaryOp.SUB, Indices(), Const(1)),
                Predicate.EQ,
            ),
            Tokens(),
        )
        result = check_program(Program(previous, name="previous-token"))
        self.assertEqual(result, SeqType(RAT))

    def test_valid_full_program(self):
        expr = SelectorWidth(selector())
        result = check_program(Program(expr, mode=Mode.FULL))
        self.assertEqual(result, SeqType(INT))

    def test_selector_body_is_not_a_task_output(self):
        with self.assertRaises(TypeCheckError):
            check_program(Program(selector()))

    def test_invalid_mode(self):
        with self.assertRaises(ValidationError):
            check_program(Program(Tokens(), mode="causal"))

    def test_invalid_name(self):
        with self.assertRaises(ValidationError):
            check_program(Program(Tokens(), name=""))
        with self.assertRaises(ValidationError):
            check_program(Program(Tokens(), name=7))
        with self.assertRaises(ValidationError):
            check_program(Program(Tokens(), name="x" * (MAX_NAME_LENGTH + 1)))

    def test_non_program_input(self):
        with self.assertRaises(ValidationError):
            check_program(Tokens())

    def test_non_expression_body(self):
        with self.assertRaises(ValidationError):
            check_program(Program(42))

    def test_unknown_expression_node(self):
        class Mystery(Expr):
            pass

        with self.assertRaises(TypeCheckError):
            type_of(Mystery())

    def test_measure_ast(self):
        expr = SequenceMap(BinaryOp.ADD, Tokens(), Indices())
        self.assertEqual(measure_ast(expr), (3, 2))
        self.assertEqual(measure_ast(Tokens()), (1, 1))

    def test_ast_depth_limit(self):
        expr = Tokens()
        for _ in range(MAX_AST_DEPTH):
            expr = Map(UnaryOp.NEG, expr)
        self.assertEqual(measure_ast(expr)[1], MAX_AST_DEPTH + 1)
        with self.assertRaises(ValidationError):
            check_program(Program(expr))

    def test_ast_node_limit_with_shallow_tree(self):
        # Reusing immutable subtrees still counts each occurrence: this would
        # be a balanced tree of depth 10 with 1023 nodes, below the depth
        # limit.  Measurement must stop at the node budget rather than expand
        # the shared DAG exponentially.
        expr = Tokens()
        for _ in range(9):
            expr = SequenceMap(BinaryOp.ADD, expr, expr)
        with self.assertRaises(ValidationError):
            measure_ast(expr)
        with self.assertRaises(ValidationError):
            check_program(Program(expr))

    def test_boundary_sizes_are_accepted(self):
        # 511 nodes, depth 9.
        expr = Tokens()
        for _ in range(8):
            expr = SequenceMap(BinaryOp.ADD, expr, expr)
        self.assertEqual(measure_ast(expr), (511, 9))
        self.assertEqual(check_program(Program(expr)), SeqType(INT))

        # Depth 64 exactly.
        expr = Tokens()
        for _ in range(MAX_AST_DEPTH - 1):
            expr = Map(UnaryOp.NEG, expr)
        self.assertEqual(measure_ast(expr)[1], MAX_AST_DEPTH)
        self.assertEqual(check_program(Program(expr)), SeqType(INT))


if __name__ == "__main__":
    unittest.main()