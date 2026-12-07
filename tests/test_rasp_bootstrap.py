import unittest
import rasp_r1


class RaspBootstrap(unittest.TestCase):
    def test_package_import(self):
        self.assertEqual(rasp_r1.__name__, 'rasp_r1')
