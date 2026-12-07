"""AST and type-representation tests for the bounded RASP DSL."""

import dataclasses
import pathlib
import unittest

import rasp_r1
from rasp_r1.dsl import (
    BOOL,
    INT,
    RAT,
    SELECTOR,
    Const,
    Mode,
    ScalarType,
    SelectorType,
    SeqType,
    Tokens,
)


class TypeRepresentationTests(unittest.TestCase):
    def test_scalar_type_values(self):
        self.assertEqual(INT.value, "int")
        self.assertEqual(RAT.value, "rat")
        self.assertEqual(BOOL.value, "bool")
        self.assertTrue(INT.is_numeric)
        self.assertTrue(RAT.is_numeric)
        self.assertFalse(BOOL.is_numeric)

    def test_sequence_and_selector_types(self):
        self.assertEqual(SeqType(INT), SeqType(ScalarType.INT))
        self.assertNotEqual(SeqType(INT), SeqType(RAT))
        self.assertEqual(SELECTOR, SelectorType())
        self.assertNotEqual(SeqType(BOOL), SELECTOR)

    def test_sequence_type_rejects_non_scalar_element(self):
        with self.assertRaises(TypeError):
            SeqType("int")

    def test_types_are_hashable(self):
        self.assertEqual(len({SeqType(INT), SeqType(INT), SELECTOR}), 2)

    def test_modes_are_explicit_and_distinct(self):
        self.assertEqual(Mode.CAUSAL.value, "causal")
        self.assertEqual(Mode.FULL.value, "full")
        self.assertNotEqual(Mode.CAUSAL, Mode.FULL)


class AstTests(unittest.TestCase):
    def test_ast_nodes_are_immutable_and_hashable(self):
        node = Const(7)
        self.assertEqual(node, Const(7))
        self.assertEqual(hash(node), hash(Const(7)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            node.value = 8

    def test_distinct_nodes_are_not_equal(self):
        self.assertNotEqual(Tokens(), Const(0))

    def test_spec_ships_with_package(self):
        spec = pathlib.Path(rasp_r1.__file__).resolve().with_name("SPEC.md")
        self.assertTrue(spec.is_file())
        text = spec.read_text(encoding="utf-8")
        self.assertIn("key[j], query[i]", text)
        self.assertIn("Standard RASP versus extensions", text)


if __name__ == "__main__":
    unittest.main()