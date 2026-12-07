import pathlib
import unittest

import rasp_r1
from rasp_r1.ast import (
    DEFAULT_LIMITS,
    EXTENSION_PRIMITIVES as AST_EXTENSION_PRIMITIVES,
    DSLError,
    DSLTypeError,
    Indices,
    Literal,
    Map,
    Mode,
    Predicate,
    PrefixSum,
    Program,
    ResourceLimitError,
    ResourceLimits,
    Select,
    SelectorWidth,
    SequenceMap,
    BinaryFunction,
    Tokens,
    UnaryFunction,
    depth,
    extensions_used,
    walk,
)
from rasp_r1.spec import (
    EXTENSION_PRIMITIVES,
    GRAMMAR,
    PRIMITIVES,
    PRIMITIVE_BY_NAME,
    STANDARD_PRIMITIVES,
)
from rasp_r1.types import INT, SequenceType


class ProgramValidationTests(unittest.TestCase):
    def test_causal_program(self):
        body = SelectorWidth(Select(Tokens(), Tokens(), Predicate.EQ, causal=True))
        program = Program("occurrence_count", body)
        self.assertEqual(program.validate(), SequenceType(INT, causal=True))
        self.assertEqual(program.extensions(), ())

    def test_full_sequence_program(self):
        body = SelectorWidth(Select(Tokens(), Tokens(), Predicate.EQ, causal=False))
        program = Program("full_count", body, mode=Mode.FULL_SEQUENCE)
        self.assertEqual(program.validate(), SequenceType(INT, causal=False))

    def test_causal_mode_rejects_noncausal_body(self):
        body = SelectorWidth(Select(Tokens(), Tokens(), Predicate.EQ, causal=False))
        with self.assertRaises(DSLTypeError):
            Program("bad_causal", body).validate()

    def test_body_must_be_sequence(self):
        with self.assertRaises(DSLTypeError):
            Program("scalar_body", Literal(1)).validate()

    def test_name_and_mode_validation(self):
        with self.assertRaises(DSLError):
            Program("", Indices()).validate()
        with self.assertRaises(DSLError):
            Program("bad_mode", Indices(), mode="causal").validate()

    def test_limits_must_be_valid(self):
        for limits in (
            ResourceLimits(max_nodes=0),
            ResourceLimits(max_depth=-1),
            ResourceLimits(max_sequence_length=1.5),
            ResourceLimits(max_abs_int=True),
        ):
            with self.subTest(limits=limits), self.assertRaises(ResourceLimitError):
                Program("p", Indices(), limits=limits).validate()

    def test_node_limit(self):
        body = SequenceMap(BinaryFunction.ADD, Indices(), Literal(1))
        with self.assertRaises(ResourceLimitError):
            Program("p", body, limits=ResourceLimits(max_nodes=2)).validate()
        self.assertEqual(
            Program("p", body, limits=ResourceLimits(max_nodes=3)).validate(),
            SequenceType(INT),
        )

    def test_depth_limit(self):
        body = Map(UnaryFunction.NEG, Map(UnaryFunction.NEG, Indices()))
        self.assertEqual(depth(body), 3)
        with self.assertRaises(ResourceLimitError):
            Program("p", body, limits=ResourceLimits(max_depth=2)).validate()
        self.assertEqual(
            Program("p", body, limits=ResourceLimits(max_depth=3)).validate(),
            SequenceType(INT),
        )

    def test_integer_literal_bound(self):
        body = SequenceMap(BinaryFunction.ADD, Indices(), Literal(2**63))
        with self.assertRaises(ResourceLimitError):
            Program("p", body).validate()
        self.assertEqual(
            Program(
                "p",
                body,
                limits=ResourceLimits(max_abs_int=2**63),
            ).validate(),
            SequenceType(INT),
        )

    def test_default_limits_are_shared_and_sane(self):
        self.assertEqual(Program("p", Indices()).limits, DEFAULT_LIMITS)
        self.assertGreater(DEFAULT_LIMITS.max_nodes, 0)
        self.assertGreater(DEFAULT_LIMITS.max_sequence_length, 0)


class AstUtilityTests(unittest.TestCase):
    def test_walk_and_depth(self):
        body = SequenceMap(
            BinaryFunction.ADD,
            Map(UnaryFunction.NEG, Indices()),
            Literal(1),
        )
        self.assertEqual(len(list(walk(body))), 4)
        self.assertEqual(depth(body), 3)
        self.assertEqual(depth(Literal(1)), 1)

    def test_extension_reporting(self):
        standard = SelectorWidth(Select(Tokens(), Tokens(), Predicate.EQ))
        self.assertEqual(extensions_used(standard), ())
        extended = PrefixSum(Indices())
        self.assertEqual(extensions_used(extended), ("prefix_sum",))
        self.assertEqual(Program("p", extended).extensions(), ("prefix_sum",))
        self.assertEqual(AST_EXTENSION_PRIMITIVES[PrefixSum], "prefix_sum")


class SpecTests(unittest.TestCase):
    def test_primitive_partition(self):
        self.assertEqual(
            set(STANDARD_PRIMITIVES) | set(EXTENSION_PRIMITIVES),
            {p.name for p in PRIMITIVES},
        )
        self.assertFalse(set(STANDARD_PRIMITIVES) & set(EXTENSION_PRIMITIVES))
        self.assertEqual(EXTENSION_PRIMITIVES, ("prefix_sum",))
        self.assertFalse(PRIMITIVE_BY_NAME["prefix_sum"].standard_rasp)
        self.assertTrue(PRIMITIVE_BY_NAME["select"].standard_rasp)

    def test_every_primitive_appears_in_grammar(self):
        for primitive in PRIMITIVES:
            with self.subTest(primitive=primitive.name):
                self.assertIn(primitive.name, GRAMMAR)

    def test_docs_exist_and_cover_extensions_and_limits(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        text = (root / "docs" / "DSL.md").read_text(encoding="utf-8")
        for primitive in PRIMITIVES:
            self.assertIn(primitive.name, text)
        for phrase in ("prefix_sum", "max_nodes", "max_depth", "max_sequence_length",
                       "max_abs_int", "0.0", "j <= i"):
            self.assertIn(phrase, text)

    def test_package_exports(self):
        self.assertEqual(rasp_r1.DSL_VERSION, "0.1")
        self.assertIs(rasp_r1.Program, Program)
        self.assertIn("prefix_sum", rasp_r1.EXTENSION_PRIMITIVES)


if __name__ == "__main__":
    unittest.main()