import unittest

from rasp_r1.ast import (
    Aggregate,
    BoolLit,
    Expr,
    Indices,
    IntLit,
    Let,
    Map,
    Program,
    Return,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    TokenLit,
    Tokens,
    Var,
)
from rasp_r1.errors import ValidationError
from rasp_r1.spec import (
    MAX_EXPRESSION_NODES,
    MAX_NESTING_DEPTH,
    MAX_STATEMENTS,
    BinaryFunc,
    CompareOp,
    Mode,
    Reduction,
    UnaryFunc,
)
from rasp_r1.types import BOOL, INT, TOKEN, SelectorType, SeqType


def make_program(body, mode=Mode.CAUSAL, name="test_program"):
    return Program(name, tuple(body), mode)


class LiteralTests(unittest.TestCase):
    def test_token_literal(self):
        self.assertEqual(TokenLit("hello").value, "hello")
        self.assertEqual(TokenLit("two words").value, "two words")

    def test_token_literal_rejects_bad_values(self):
        for bad in ("", " leading", "trailing ", "line\nbreak", "x" * 65, 3):
            with self.assertRaises(ValidationError, msg=repr(bad)):
                TokenLit(bad)  # type: ignore[arg-type]

    def test_int_literal(self):
        self.assertEqual(IntLit(0).value, 0)
        self.assertEqual(IntLit(-(2**31)).value, -(2**31))
        self.assertEqual(IntLit(2**31 - 1).value, 2**31 - 1)

    def test_int_literal_rejects_out_of_range_and_bool(self):
        for bad in (2**31, -(2**31) - 1, True, 1.5, "1"):
            with self.assertRaises(ValidationError, msg=repr(bad)):
                IntLit(bad)  # type: ignore[arg-type]

    def test_bool_literal(self):
        self.assertTrue(BoolLit(True).value)
        with self.assertRaises(ValidationError):
            BoolLit(1)  # type: ignore[arg-type]


class NameTests(unittest.TestCase):
    def test_valid_names(self):
        for name in ("x", "_x", "x1", "A_B_2"):
            self.assertEqual(Var(name).name, name)

    def test_invalid_names(self):
        for bad in ("", "1x", "has-dash", "has space", "x" * 65, 3):
            with self.assertRaises(ValidationError, msg=repr(bad)):
                Var(bad)  # type: ignore[arg-type]


class NodeShapeTests(unittest.TestCase):
    def test_map_validation(self):
        with self.assertRaises(ValidationError):
            Map("identity", Tokens())  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            Map(UnaryFunc.IDENTITY, 1)  # type: ignore[arg-type]

    def test_sequence_map_validation(self):
        with self.assertRaises(ValidationError):
            SequenceMap("add", Indices(), Indices())  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            SequenceMap(BinaryFunc.ADD, Indices(), 1)  # type: ignore[arg-type]

    def test_select_validation(self):
        with self.assertRaises(ValidationError):
            Select(Indices(), Indices(), "eq")  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            Select(Indices(), Indices(), CompareOp.EQ, causal=1)  # type: ignore[arg-type]

    def test_aggregate_validation(self):
        with self.assertRaises(ValidationError):
            Aggregate(SelectorWidth(Indices()), Indices(), "sum", IntLit(0))  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            Aggregate(SelectorWidth(Indices()), Indices(), Reduction.SUM, 0)  # type: ignore[arg-type]

    def test_selector_node_validation(self):
        with self.assertRaises(ValidationError):
            SelectorWidth(1)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            SelectorNot(1)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            SelectorAnd(Indices(), 1)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            SelectorOr(1, Indices())  # type: ignore[arg-type]

    def test_let_validation(self):
        with self.assertRaises(ValidationError):
            Let("1bad", INT, IntLit(1))
        with self.assertRaises(ValidationError):
            Let("x", "int", IntLit(1))  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            Let("x", INT, 1)  # type: ignore[arg-type]

    def test_children_walk_and_counts(self):
        expr = SequenceMap(BinaryFunc.ADD, Indices(), IntLit(1))
        self.assertEqual(expr.children(), (Indices(), IntLit(1)))
        self.assertEqual(expr.node_count(), 3)
        self.assertEqual(expr.depth(), 2)
        walked = list(expr.walk())
        self.assertEqual(walked[0], expr)
        self.assertEqual(len(walked), 3)


class ProgramStructureTests(unittest.TestCase):
    def test_minimal_program(self):
        program = make_program([Return(Tokens())])
        self.assertEqual(program.return_stmt, Return(Tokens()))
        self.assertEqual(program.lets(), ())

    def test_list_body_is_converted_to_tuple(self):
        program = Program("p", [Return(IntLit(1))])  # type: ignore[arg-type]
        self.assertIsInstance(program.body, tuple)

    def test_rejects_bad_name_and_mode(self):
        with self.assertRaises(ValidationError):
            Program("1bad", (Return(IntLit(1)),))
        with self.assertRaises(ValidationError):
            Program("p", (Return(IntLit(1)),), mode="causal")  # type: ignore[arg-type]

    def test_rejects_empty_or_non_tuple_body(self):
        with self.assertRaises(ValidationError):
            Program("p", ())
        with self.assertRaises(ValidationError):
            Program("p", "return")  # type: ignore[arg-type]

    def test_rejects_non_statement(self):
        with self.assertRaises(ValidationError):
            Program("p", (IntLit(1), Return(IntLit(1))))  # type: ignore[arg-type]

    def test_requires_final_return(self):
        with self.assertRaises(ValidationError):
            make_program([Let("x", INT, IntLit(1))])

    def test_rejects_return_before_end(self):
        with self.assertRaises(ValidationError):
            make_program([Return(IntLit(1)), Return(IntLit(2))])

    def test_rejects_non_let_before_return(self):
        with self.assertRaises(ValidationError):
            make_program([Return(IntLit(1)), Let("x", INT, IntLit(1)), Return(IntLit(2))])

    def test_rejects_duplicate_bindings(self):
        with self.assertRaises(ValidationError):
            make_program(
                [
                    Let("x", INT, IntLit(1)),
                    Let("x", INT, IntLit(2)),
                    Return(Var("x")),
                ]
            )

    def test_rejects_too_many_statements(self):
        body = [Let(f"x{i}", INT, IntLit(i)) for i in range(MAX_STATEMENTS)]
        body.append(Return(Var("x0")))
        self.assertEqual(len(body), MAX_STATEMENTS + 1)
        with self.assertRaises(ValidationError):
            make_program(body)

    def test_rejects_too_many_nodes(self):
        def wide(depth):
            if depth == 0:
                return Indices()
            return SequenceMap(BinaryFunc.ADD, wide(depth - 1), wide(depth - 1))

        expr = wide(8)
        self.assertGreater(expr.node_count(), MAX_EXPRESSION_NODES)
        with self.assertRaises(ValidationError):
            make_program([Return(expr)])

    def test_rejects_excessive_depth(self):
        expr = Tokens()
        for _ in range(MAX_NESTING_DEPTH + 2):
            expr = Map(UnaryFunc.IDENTITY, expr)
        with self.assertRaises(ValidationError):
            make_program([Return(expr)])

    def test_lets_returns_bindings_in_order(self):
        first = Let("a", INT, IntLit(1))
        second = Let("b", INT, IntLit(2))
        program = make_program([first, second, Return(Var("b"))])
        self.assertEqual(program.lets(), (first, second))


if __name__ == "__main__":
    unittest.main()