"""The structlog shim in miso_server.py forwards a logger name to factories that don't take structlog's extra
arguments. A TypeError a factory raises for its own reasons must reach the caller, not become a stdlib Logger."""

import logging
import unittest

import miso_server as srv


class CallWithNameTest(unittest.TestCase):
    def test_a_factory_bug_propagates_instead_of_returning_a_logger(self):
        def factory(name=None, **kwargs):
            raise TypeError("bug inside the factory")

        with self.assertRaisesRegex(TypeError, "bug inside the factory"):
            srv._call_with_name(factory, ("echo",), {"cache_logger_on_first_use": True})

    def test_a_one_argument_factory_gets_only_the_name(self):
        seen = []

        def factory(name):
            seen.append(name)
            return "logger"

        result = srv._call_with_name(factory, ("echo", "extra"), {"cache_logger_on_first_use": True})
        self.assertEqual(result, "logger")
        self.assertEqual(seen, ["echo"])
        self.assertNotIsInstance(result, logging.Logger)

    def test_a_factory_taking_kwargs_gets_them(self):
        def factory(name=None, **kwargs):
            return (name, kwargs)

        self.assertEqual(srv._call_with_name(factory, ("echo",), {"x": 1}), ("echo", {"x": 1}))

    def test_a_factory_keeps_the_keywords_its_signature_accepts(self):
        seen = []

        def factory(name, language=None):
            seen.append((name, language))
            return "logger"

        result = srv._call_with_name(
            factory, ("echo",), {"language": "fr", "cache_logger_on_first_use": True}
        )
        self.assertEqual(result, "logger")
        self.assertEqual(seen, [("echo", "fr")])


if __name__ == "__main__":
    unittest.main()
