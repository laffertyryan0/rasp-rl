import pathlib
import unittest

from rasp_r1 import spec


class PrimitiveRegistryTests(unittest.TestCase):
    def test_standard_primitives_are_marked_standard(self):
        for name in (
            "tokens",
            "indices",
            "map",
            "sequence_map",
            "select",
            "aggregate_mean",
            "selector_width",
            "selector_and",
            "selector_or",
            "selector_not",
            "compare",
        ):
            self.assertTrue(spec.is_standard_rasp(name), name)

    def test_extensions_are_marked_non_standard(self):
        for name in (
            "broadcast_scalar",
            "aggregate_sum",
            "aggregate_max",
            "aggregate_min",
            "aggregate_first",
            "aggregate_last",
            "explicit_default",
            "causal_masking",
            "typed_scalars",
            "bounded_integers",
        ):
            self.assertFalse(spec.is_standard_rasp(name), name)

    def test_every_primitive_has_a_note(self):
        for name, primitive in spec.PRIMITIVES.items():
            self.assertEqual(primitive.name, name)
            self.assertTrue(primitive.note.strip(), name)

    def test_unknown_primitive_raises(self):
        with self.assertRaises(KeyError):
            spec.primitive("eval")


class LimitTests(unittest.TestCase):
    def test_limits_are_positive_and_ordered(self):
        self.assertGreater(spec.MAX_STATEMENTS, 0)
        self.assertGreater(spec.MAX_EXPRESSION_NODES, spec.MAX_STATEMENTS)
        self.assertGreater(spec.MAX_NESTING_DEPTH, 1)
        self.assertGreater(spec.MAX_SEQUENCE_LENGTH, 0)
        self.assertLess(spec.MIN_INT, 0)
        self.assertGreater(spec.MAX_INT, 0)
        self.assertEqual(spec.MAX_INT, 2**31 - 1)
        self.assertEqual(spec.MIN_INT, -(2**31))

    def test_spec_document_exists(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        doc = root / "docs" / "DSL.md"
        self.assertTrue(doc.is_file())
        text = doc.read_text(encoding="utf-8")
        for required in ("Standard RASP versus extensions", "Resource limits", "Semantics"):
            self.assertIn(required, text)


if __name__ == "__main__":
    unittest.main()