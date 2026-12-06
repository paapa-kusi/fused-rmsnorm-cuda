import unittest

import app


class EntryPointTest(unittest.TestCase):
    def test_exposes_a_callable_entry_point(self):
        self.assertTrue(callable(app.main))
