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
from rasp_r1.checker import check_program, infer_type
from rasp_r1.errors import TypeCheckError
from rasp_r1.spec import BinaryFunc, CompareOp, Mode, Reduction, UnaryFunc
from rasp_r1.types import BOOL, INT, TOKEN, SelectorType, SeqType


def check(body, mode=Mode.CAUSAL):
    return check_program(Program("test_program", tuple(body), mode))


def bool_sequence():
    return SequenceMap(BinaryFunc.EQ, Indices(), IntLit(1))


class ValidProgramTests(unittest.TestCase):
    def test_copy_tokens(self):
        checked = check(
            [
                Let("x", SeqType(TOKEN), Map(UnaryFunc.IDENTITY, Tokens())),
                Return(Var("x")),
            ]
        )
        self.assertEqual(checked.return_type, SeqType(TOKEN))
        self.assertEqual(checked.bindings["x"], SeqType(TOKEN))

    def test_previous_index_selector(self):
        checked = check(
            [
                Let(
                    "prev",
                    SeqType(INT),
                    SequenceMap(BinaryFunc.SUB, Indices(), IntLit(1)),
                ),
                Let(
                    "s",
                    SelectorType(causal=True),
                    Select(Var("prev"), Indices(), CompareOp.EQ, causal=True),
                ),
                Return(SelectorWidth(Var("s"))),
            ]
        )
        self.assertEqual(checked.return_type, SeqType(INT))
        self.assertEqual(checked.bindings["s"], SelectorType(causal=True))

    def test_induction_count(self):
        checked = check(
            [
                Let(
                    "s",
                    SelectorType(),
                    Select(Tokens(), Tokens(), CompareOp.EQ),
                ),
                Return(SelectorWidth(Var("s"))),
            ]
        )
        self.assertEqual(checked.return_type, SeqType(INT))

    def test_full_sequence_mode_allows_noncausal_select(self):
        checked = check(
            [
                Let(
                    "s",
                    SelectorType(causal=False),
                    Select(Tokens(), Tokens(), CompareOp.EQ, causal=False),
                ),
                Return(SelectorWidth(Var("s"))),
            ],
            mode=Mode.FULL_SEQUENCE,
        )
        self.assertEqual(checked.bindings["s"], SelectorType(causal=False))
        self.assertEqual(checked.return_type, SeqType(INT))

    def test_unary_functions(self):
        checked = check(
            [
                Let("b", SeqType(BOOL), bool_sequence()),
                Let("nb", SeqType(BOOL), Map(UnaryFunc.NOT, Var("b"))),
                Let("neg", SeqType(INT), Map(UnaryFunc.NEG, Indices())),
                Let("abs", SeqType(INT), Map(UnaryFunc.ABS, Indices())),
                Return(Var("nb")),
            ]
        )
        self.assertEqual(checked.return_type, SeqType(BOOL))

    def test_integer_binary_functions(self):
        for func in (
            BinaryFunc.ADD,
            BinaryFunc.SUB,
            BinaryFunc.MUL,
            BinaryFunc.MIN,
            BinaryFunc.MAX,
        ):
            checked = check([Return(SequenceMap(func, Indices(), IntLit(2)))])
            self.assertEqual(checked.return_type, SeqType(INT), func)

    def test_comparison_and_boolean_binary_functions(self):
        for func in (
            BinaryFunc.LT,
            BinaryFunc.LE,
            BinaryFunc.GT,
            BinaryFunc.GE,
            BinaryFunc.EQ,
            BinaryFunc.NE,
        ):
            checked = check([Return(SequenceMap(func, Indices(), IntLit(2)))])
            self.assertEqual(checked.return_type, SeqType(BOOL), func)
        for func in (BinaryFunc.AND, BinaryFunc.OR, BinaryFunc.XOR):
            checked = check([Return(SequenceMap(func, bool_sequence(), BoolLit(True)))])
            self.assertEqual(checked.return_type, SeqType(BOOL), func)

    def test_scalar_broadcast_on_either_side(self):
        left = check([Return(SequenceMap(BinaryFunc.ADD, Indices(), IntLit(1)))])
        right = check([Return(SequenceMap(BinaryFunc.ADD, IntLit(1), Indices()))])
        self.assertEqual(left.return_type, SeqType(INT))
        self.assertEqual(right.return_type, SeqType(INT))

    def test_equality_on_tokens_and_bools(self):
        tokens = check([Return(SequenceMap(BinaryFunc.EQ, Tokens(), TokenLit("a")))])
        bools = check([Return(SequenceMap(BinaryFunc.NE, bool_sequence(), BoolLit(False)))])
        self.assertEqual(tokens.return_type, SeqType(BOOL))
        self.assertEqual(bools.return_type, SeqType(BOOL))

    def test_integer_aggregations(self):
        for reduction in (Reduction.SUM, Reduction.MEAN, Reduction.MAX, Reduction.MIN):
            checked = check(
                [
                    Let("s", SelectorType(), Select(Indices(), Indices(), CompareOp.EQ)),
                    Return(Aggregate(Var("s"), Indices(), reduction, IntLit(0))),
                ]
            )
            self.assertEqual(checked.return_type, SeqType(INT), reduction)

    def test_first_last_aggregations_accept_tokens(self):
        for reduction in (Reduction.FIRST, Reduction.LAST):
            checked = check(
                [
                    Let("s", SelectorType(), Select(Tokens(), Tokens(), CompareOp.EQ)),
                    Return(Aggregate(Var("s"), Tokens(), reduction, TokenLit("pad"))),
                ]
            )
            self.assertEqual(checked.return_type, SeqType(TOKEN), reduction)

    def test_selector_logic_preserves_causal_flag(self):
        checked = check(
            [
                Let("a", SelectorType(), Select(Indices(), Indices(), CompareOp.EQ)),
                Let("b", SelectorType(), Select(Indices(), Indices(), CompareOp.LT)),
                Let("both", SelectorType(), SelectorAnd(Var("a"), Var("b"))),
                Let("either", SelectorType(), SelectorOr(Var("a"), Var("b"))),
                Let("not_a", SelectorType(), SelectorNot(Var("a"))),
                Return(SelectorWidth(Var("either"))),
            ]
        )
        self.assertEqual(checked.bindings["both"], SelectorType(causal=True))
        self.assertEqual(checked.bindings["not_a"], SelectorType(causal=True))

    def test_selector_logic_on_full_selectors(self):
        checked = check(
            [
                Let(
                    "a",
                    SelectorType(causal=False),
                    Select(Indices(), Indices(), CompareOp.EQ, causal=False),
                ),
                Let(
                    "b",
                    SelectorType(causal=False),
                    Select(Indices(), Indices(), CompareOp.LT, causal=False),
                ),
                Let("both", SelectorType(causal=False), SelectorAnd(Var("a"), Var("b"))),
                Return(SelectorNot(Var("both"))),
            ],
            mode=Mode.FULL_SEQUENCE,
        )
        self.assertEqual(checked.return_type, SelectorType(causal=False))

    def test_bindings_are_read_only(self):
        checked = check([Let("x", INT, IntLit(1)), Return(Var("x"))])
        with self.assertRaises(TypeError):
            checked.bindings["x"] = INT  # type: ignore[index]

    def test_infer_type_with_environment(self):
        self.assertEqual(infer_type(Var("x"), {"x": SeqType(TOKEN)}), SeqType(TOKEN))
        self.assertEqual(infer_type(IntLit(1), {}), INT)


class InvalidProgramTests(unittest.TestCase):
    def test_map_requires_sequence(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Map(UnaryFunc.IDENTITY, IntLit(1)))])

    def test_unary_type_rules(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Map(UnaryFunc.NOT, Indices()))])
        with self.assertRaises(TypeCheckError):
            check([Return(Map(UnaryFunc.NEG, Tokens()))])
        with self.assertRaises(TypeCheckError):
            check([Return(Map(UnaryFunc.ABS, bool_sequence()))])

    def test_sequence_map_requires_a_sequence(self):
        with self.assertRaises(TypeCheckError):
            check([Return(SequenceMap(BinaryFunc.ADD, IntLit(1), IntLit(2)))])

    def test_sequence_map_rejects_selectors(self):
        selector = Select(Indices(), Indices(), CompareOp.EQ)
        with self.assertRaises(TypeCheckError):
            check([Return(SequenceMap(BinaryFunc.EQ, selector, Indices()))])

    def test_binary_type_rules(self):
        with self.assertRaises(TypeCheckError):
            check([Return(SequenceMap(BinaryFunc.ADD, Tokens(), IntLit(1)))])
        with self.assertRaises(TypeCheckError):
            check([Return(SequenceMap(BinaryFunc.LT, Tokens(), TokenLit("a")))])
        with self.assertRaises(TypeCheckError):
            check([Return(SequenceMap(BinaryFunc.AND, Indices(), IntLit(1)))])
        with self.assertRaises(TypeCheckError):
            check([Return(SequenceMap(BinaryFunc.EQ, Indices(), TokenLit("a")))])

    def test_select_requires_sequences(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Select(IntLit(1), Indices(), CompareOp.EQ))])

    def test_select_requires_matching_element_types(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Select(Indices(), Tokens(), CompareOp.EQ))])

    def test_select_ordering_requires_int(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Select(Tokens(), Tokens(), CompareOp.LT))])

    def test_causal_mode_rejects_noncausal_select(self):
        with self.assertRaises(TypeCheckError):
            check(
                [
                    Return(
                        Select(Indices(), Indices(), CompareOp.EQ, causal=False)
                    )
                ]
            )

    def test_aggregate_requires_selector(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Aggregate(Indices(), Indices(), Reduction.SUM, IntLit(0)))])

    def test_aggregate_requires_sequence_values(self):
        with self.assertRaises(TypeCheckError):
            check(
                [
                    Let("s", SelectorType(), Select(Indices(), Indices(), CompareOp.EQ)),
                    Return(Aggregate(Var("s"), IntLit(1), Reduction.SUM, IntLit(0))),
                ]
            )

    def test_integer_reductions_reject_tokens(self):
        for reduction in (Reduction.SUM, Reduction.MEAN, Reduction.MAX, Reduction.MIN):
            with self.assertRaises(TypeCheckError, msg=reduction):
                check(
                    [
                        Let(
                            "s",
                            SelectorType(),
                            Select(Tokens(), Tokens(), CompareOp.EQ),
                        ),
                        Return(Aggregate(Var("s"), Tokens(), reduction, TokenLit("pad"))),
                    ]
                )

    def test_aggregate_default_must_match_values(self):
        with self.assertRaises(TypeCheckError):
            check(
                [
                    Let("s", SelectorType(), Select(Indices(), Indices(), CompareOp.EQ)),
                    Return(Aggregate(Var("s"), Indices(), Reduction.SUM, TokenLit("pad"))),
                ]
            )

    def test_selector_width_requires_selector(self):
        with self.assertRaises(TypeCheckError):
            check([Return(SelectorWidth(Indices()))])

    def test_selector_logic_requires_selectors(self):
        with self.assertRaises(TypeCheckError):
            check([Return(SelectorNot(Indices()))])
        with self.assertRaises(TypeCheckError):
            check([Return(SelectorAnd(Indices(), Indices()))])
        with self.assertRaises(TypeCheckError):
            check([Return(SelectorOr(Indices(), Indices()))])

    def test_selector_logic_rejects_mixed_causal_flags(self):
        with self.assertRaises(TypeCheckError):
            check(
                [
                    Let(
                        "a",
                        SelectorType(),
                        Select(Indices(), Indices(), CompareOp.EQ),
                    ),
                    Let(
                        "b",
                        SelectorType(causal=False),
                        Select(Indices(), Indices(), CompareOp.EQ, causal=False),
                    ),
                    Return(SelectorAnd(Var("a"), Var("b"))),
                ],
                mode=Mode.FULL_SEQUENCE,
            )

    def test_unbound_variable(self):
        with self.assertRaises(TypeCheckError):
            check([Return(Var("missing"))])

    def test_forward_reference_is_rejected(self):
        with self.assertRaises(TypeCheckError):
            check(
                [
                    Let("a", INT, Var("b")),
                    Let("b", INT, IntLit(1)),
                    Return(Var("a")),
                ]
            )

    def test_annotation_mismatch(self):
        with self.assertRaises(TypeCheckError):
            check([Let("x", BOOL, IntLit(1)), Return(Var("x"))])

    def test_selector_annotation_mismatch(self):
        with self.assertRaises(TypeCheckError):
            check(
                [
                    Let(
                        "s",
                        SelectorType(causal=False),
                        Select(Indices(), Indices(), CompareOp.EQ),
                    ),
                    Return(Var("s")),
                ]
            )

    def test_check_program_rejects_non_program(self):
        with self.assertRaises(TypeCheckError):
            check_program("not a program")  # type: ignore[arg-type]

    def test_unknown_expression_node(self):
        with self.assertRaises(TypeCheckError):
            infer_type(Expr(), {})


if __name__ == "__main__":
    unittest.main()