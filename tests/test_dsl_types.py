import math
import unittest

from rasp_r1.ast import (
    Aggregate,
    BinaryFunction,
    DSLTypeError,
    Indices,
    Literal,
    Map,
    Predicate,
    PrefixSum,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Tokens,
    UnaryFunction,
    infer_type,
)
from rasp_r1.types import BOOL, FLOAT, INT, TOKEN, SelectorType, SequenceType


def seq(element, causal=True):
    return SequenceType(element, causal=causal)


class LiteralAndInputTests(unittest.TestCase):
    def test_literal_types(self):
        self.assertEqual(infer_type(Literal(True)), BOOL)
        self.assertEqual(infer_type(Literal(3)), INT)
        self.assertEqual(infer_type(Literal(1.5)), FLOAT)
        self.assertEqual(infer_type(Literal("hello")), TOKEN)

    def test_bool_is_not_int(self):
        self.assertEqual(infer_type(Literal(False)).kind.value, "bool")

    def test_non_finite_float_literals_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(DSLTypeError):
                infer_type(Literal(value))

    def test_unsupported_literals_rejected(self):
        for value in (None, [1], {"a": 1}, 1 + 2j):
            with self.subTest(value=value), self.assertRaises(DSLTypeError):
                infer_type(Literal(value))

    def test_inputs(self):
        self.assertEqual(infer_type(Tokens()), seq(TOKEN))
        self.assertEqual(infer_type(Indices()), seq(INT))


class MapTests(unittest.TestCase):
    def test_neg(self):
        self.assertEqual(infer_type(Map(UnaryFunction.NEG, Literal(2))), INT)
        self.assertEqual(infer_type(Map(UnaryFunction.NEG, Literal(2.5))), FLOAT)
        self.assertEqual(
            infer_type(Map(UnaryFunction.NEG, Indices())), seq(INT)
        )

    def test_not(self):
        self.assertEqual(infer_type(Map(UnaryFunction.NOT, Literal(True))), BOOL)

    def test_indicator(self):
        self.assertEqual(
            infer_type(Map(UnaryFunction.INDICATOR, Literal(False))), INT
        )

    def test_invalid_unary_operands(self):
        for function, operand in (
            (UnaryFunction.NEG, Literal(True)),
            (UnaryFunction.NEG, Literal("x")),
            (UnaryFunction.NOT, Literal(1)),
            (UnaryFunction.INDICATOR, Literal(1.0)),
        ):
            with self.subTest(function=function, operand=operand), self.assertRaises(DSLTypeError):
                infer_type(Map(function, operand))

    def test_map_rejects_selector(self):
        selector = Select(Indices(), Indices(), Predicate.LE)
        with self.assertRaises(DSLTypeError):
            infer_type(Map(UnaryFunction.NEG, selector))

    def test_map_propagates_noncausal(self):
        noncausal = SelectorWidth(Select(Indices(), Indices(), Predicate.LE, causal=False))
        self.assertEqual(infer_type(Map(UnaryFunction.NEG, noncausal)), seq(INT, causal=False))


class SequenceMapTests(unittest.TestCase):
    def test_arithmetic_promotion(self):
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.ADD, Literal(1), Literal(2))), INT
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.ADD, Literal(1), Literal(2.0))), FLOAT
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.MUL, Literal(1.0), Literal(2.0))), FLOAT
        )

    def test_comparisons_and_logic(self):
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.LT, Literal(1), Literal(2.0))), BOOL
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.EQ, Literal("a"), Literal("b"))), BOOL
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.AND, Literal(True), Literal(False))), BOOL
        )

    def test_broadcasting(self):
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.ADD, Indices(), Literal(1))),
            seq(INT),
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.SUB, Literal(1.0), Indices())),
            seq(FLOAT),
        )

    def test_invalid_operands(self):
        cases = [
            (BinaryFunction.ADD, Literal(True), Literal(1)),
            (BinaryFunction.MUL, Literal("a"), Literal("b")),
            (BinaryFunction.LT, Literal("a"), Literal("b")),
            (BinaryFunction.EQ, Literal(True), Literal(1)),
            (BinaryFunction.AND, Literal(True), Literal(1)),
            (BinaryFunction.OR, Literal(1.0), Literal(2.0)),
        ]
        for function, left, right in cases:
            with self.subTest(function=function, left=left, right=right), self.assertRaises(
                DSLTypeError
            ):
                infer_type(SequenceMap(function, left, right))

    def test_causal_propagation(self):
        noncausal = SelectorWidth(Select(Indices(), Indices(), Predicate.LE, causal=False))
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.ADD, noncausal, Indices())),
            seq(INT, causal=False),
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.ADD, noncausal, Literal(1))),
            seq(INT, causal=False),
        )
        self.assertEqual(
            infer_type(SequenceMap(BinaryFunction.ADD, Literal(1), Literal(2))),
            INT,
        )

    def test_rejects_selector_operands(self):
        selector = Select(Indices(), Indices(), Predicate.LE)
        with self.assertRaises(DSLTypeError):
            infer_type(SequenceMap(BinaryFunction.ADD, selector, Literal(1)))


class SelectTests(unittest.TestCase):
    def test_causal_select(self):
        self.assertEqual(
            infer_type(Select(Tokens(), Tokens(), Predicate.EQ)),
            SelectorType(causal=True),
        )
        self.assertEqual(
            infer_type(Select(Indices(), Indices(), Predicate.LT)),
            SelectorType(causal=True),
        )

    def test_full_select_is_noncausal(self):
        self.assertEqual(
            infer_type(Select(Indices(), Indices(), Predicate.LE, causal=False)),
            SelectorType(causal=False),
        )

    def test_noncausal_keys_or_queries_taint_selector(self):
        noncausal = SelectorWidth(Select(Indices(), Indices(), Predicate.LE, causal=False))
        self.assertEqual(
            infer_type(Select(noncausal, Indices(), Predicate.EQ)),
            SelectorType(causal=False),
        )
        self.assertEqual(
            infer_type(Select(Indices(), noncausal, Predicate.EQ)),
            SelectorType(causal=False),
        )

    def test_key_query_type_mismatch(self):
        with self.assertRaises(DSLTypeError):
            infer_type(Select(Tokens(), Indices(), Predicate.EQ))
        with self.assertRaises(DSLTypeError):
            infer_type(Select(Tokens(), Tokens(), Predicate.LT))

    def test_select_requires_sequences(self):
        with self.assertRaises(DSLTypeError):
            infer_type(Select(Literal(1), Indices(), Predicate.EQ))
        with self.assertRaises(DSLTypeError):
            infer_type(Select(Indices(), Literal(1), Predicate.EQ))

    def test_bad_causal_flag(self):
        with self.assertRaises(DSLTypeError):
            infer_type(Select(Indices(), Indices(), Predicate.LE, causal=1))


class AggregateTests(unittest.TestCase):
    def test_numeric_values_return_float_sequence(self):
        selector = Select(Indices(), Indices(), Predicate.LE)
        self.assertEqual(infer_type(Aggregate(selector, Indices())), seq(FLOAT))
        float_values = SequenceMap(BinaryFunction.MUL, Indices(), Literal(1.0))
        self.assertEqual(
            infer_type(Aggregate(selector, float_values)),
            seq(FLOAT),
        )

    def test_noncausal_inputs_propagate(self):
        noncausal_selector = Select(Indices(), Indices(), Predicate.LE, causal=False)
        self.assertEqual(
            infer_type(Aggregate(noncausal_selector, Indices())), seq(FLOAT, causal=False)
        )
        noncausal_values = SelectorWidth(noncausal_selector)
        causal_selector = Select(Indices(), Indices(), Predicate.LE)
        self.assertEqual(
            infer_type(Aggregate(causal_selector, noncausal_values)),
            seq(FLOAT, causal=False),
        )

    def test_rejects_non_selector(self):
        with self.assertRaises(DSLTypeError):
            infer_type(Aggregate(Indices(), Indices()))

    def test_rejects_non_sequence_values(self):
        selector = Select(Indices(), Indices(), Predicate.LE)
        with self.assertRaises(DSLTypeError):
            infer_type(Aggregate(selector, Literal(1)))

    def test_rejects_bool_and_token_values(self):
        selector = Select(Indices(), Indices(), Predicate.LE)
        bool_values = SequenceMap(BinaryFunction.EQ, Indices(), Literal(1))
        with self.assertRaises(DSLTypeError):
            infer_type(Aggregate(selector, bool_values))
        with self.assertRaises(DSLTypeError):
            infer_type(Aggregate(selector, Tokens()))


class SelectorLogicTests(unittest.TestCase):
    def setUp(self):
        self.causal = Select(Indices(), Indices(), Predicate.LE, causal=True)
        self.noncausal = Select(Indices(), Indices(), Predicate.LE, causal=False)

    def test_width(self):
        self.assertEqual(infer_type(SelectorWidth(self.causal)), seq(INT))
        self.assertEqual(
            infer_type(SelectorWidth(self.noncausal)), seq(INT, causal=False)
        )
        with self.assertRaises(DSLTypeError):
            infer_type(SelectorWidth(Indices()))

    def test_and_is_causal_if_either_input_is_causal(self):
        self.assertEqual(
            infer_type(SelectorAnd(self.noncausal, self.causal)), SelectorType(causal=True)
        )
        self.assertEqual(
            infer_type(SelectorAnd(self.noncausal, self.noncausal)),
            SelectorType(causal=False),
        )

    def test_or_is_causal_only_if_both_inputs_are_causal(self):
        self.assertEqual(
            infer_type(SelectorOr(self.causal, self.causal)), SelectorType(causal=True)
        )
        self.assertEqual(
            infer_type(SelectorOr(self.causal, self.noncausal)), SelectorType(causal=False)
        )

    def test_not_is_noncausal(self):
        self.assertEqual(
            infer_type(SelectorNot(self.causal)), SelectorType(causal=False)
        )
        self.assertEqual(
            infer_type(SelectorNot(self.noncausal)), SelectorType(causal=False)
        )

    def test_logic_requires_selectors(self):
        for node in (
            SelectorAnd(self.causal, Indices()),
            SelectorOr(Indices(), self.causal),
            SelectorNot(Indices()),
        ):
            with self.subTest(node=node), self.assertRaises(DSLTypeError):
                infer_type(node)

    def test_causal_complement_idiom(self):
        mask = Select(Indices(), Indices(), Predicate.LE, causal=True)
        complement = SelectorAnd(SelectorNot(self.causal), mask)
        self.assertEqual(infer_type(complement), SelectorType(causal=True))


class PrefixSumTests(unittest.TestCase):
    def test_preserves_numeric_type_and_causality(self):
        self.assertEqual(infer_type(PrefixSum(Indices())), seq(INT))
        floats = SequenceMap(BinaryFunction.MUL, Indices(), Literal(1.0))
        self.assertEqual(infer_type(PrefixSum(floats)), seq(FLOAT))
        noncausal = SelectorWidth(Select(Indices(), Indices(), Predicate.LE, causal=False))
        self.assertEqual(infer_type(PrefixSum(noncausal)), seq(INT, causal=False))

    def test_rejects_non_numeric_or_non_sequence(self):
        with self.assertRaises(DSLTypeError):
            infer_type(PrefixSum(Tokens()))
        with self.assertRaises(DSLTypeError):
            infer_type(PrefixSum(Literal(1)))


if __name__ == "__main__":
    unittest.main()