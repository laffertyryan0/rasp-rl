import unittest

from rasp_r1.types import (
    BOOL,
    INT,
    TOKEN,
    ScalarType,
    ScalarKind,
    SelectorType,
    SeqType,
    is_scalar,
    is_selector,
    is_sequence,
    is_value_type,
)


class ScalarTypeTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(TOKEN.kind, ScalarKind.TOKEN)
        self.assertEqual(INT.kind, ScalarKind.INT)
        self.assertEqual(BOOL.kind, ScalarKind.BOOL)
        self.assertEqual(str(TOKEN), "token")
        self.assertEqual(str(INT), "int")
        self.assertEqual(str(BOOL), "bool")

    def test_equality_and_hash(self):
        self.assertEqual(ScalarType(ScalarKind.INT), INT)
        self.assertEqual(hash(ScalarType(ScalarKind.INT)), hash(INT))
        self.assertNotEqual(INT, BOOL)


class SeqTypeTests(unittest.TestCase):
    def test_construction(self):
        seq = SeqType(TOKEN)
        self.assertEqual(seq.element, TOKEN)
        self.assertEqual(str(seq), "Seq<token>")
        self.assertEqual(str(SeqType(INT)), "Seq<int>")

    def test_rejects_non_scalar_element(self):
        with self.assertRaises(TypeError):
            SeqType(SeqType(INT))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SeqType("int")  # type: ignore[arg-type]


class SelectorTypeTests(unittest.TestCase):
    def test_defaults_to_causal(self):
        self.assertTrue(SelectorType().causal)
        self.assertEqual(str(SelectorType()), "Selector")
        self.assertEqual(str(SelectorType(causal=False)), "Selector<full>")

    def test_rejects_non_bool_flag(self):
        with self.assertRaises(TypeError):
            SelectorType(causal=1)  # type: ignore[arg-type]


class TypePredicateTests(unittest.TestCase):
    def test_predicates(self):
        self.assertTrue(is_scalar(INT))
        self.assertFalse(is_scalar(SeqType(INT)))
        self.assertTrue(is_sequence(SeqType(BOOL)))
        self.assertFalse(is_sequence(BOOL))
        self.assertTrue(is_selector(SelectorType()))
        self.assertFalse(is_selector(INT))
        for value in (TOKEN, INT, BOOL, SeqType(TOKEN), SelectorType()):
            self.assertTrue(is_value_type(value))
        self.assertFalse(is_value_type("int"))
        self.assertFalse(is_value_type(None))


if __name__ == "__main__":
    unittest.main()