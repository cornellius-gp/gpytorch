#!/usr/bin/env python3

import unittest

from gpytorch.utils.memoize import (
    _add_to_cache_ignore_args,
    _is_in_cache_ignore_all_args,
    add_to_cache,
    cached,
    get_from_cache,
    pop_from_cache,
)


class _Dummy:
    def __init__(self):
        self.calls = 0

    @cached(name="compute")
    def compute(self, x, a=1, b=2):
        self.calls += 1
        return x + a + 10 * b


class TestMemoize(unittest.TestCase):
    def test_is_in_cache_ignore_all_args_handles_string_and_tuple_keys(self):
        obj = _Dummy()
        _add_to_cache_ignore_args(obj, "foo", 42)
        add_to_cache(obj, "bar", 99, 1, k=2)

        self.assertTrue(_is_in_cache_ignore_all_args(obj, "foo"))
        self.assertFalse(_is_in_cache_ignore_all_args(obj, "f"))
        self.assertTrue(_is_in_cache_ignore_all_args(obj, "bar"))
        self.assertFalse(_is_in_cache_ignore_all_args(obj, "baz"))

    def test_kwargs_order_independence(self):
        obj = _Dummy()
        add_to_cache(obj, "entry", 123, a=1, b=2)
        self.assertEqual(get_from_cache(obj, "entry", b=2, a=1), 123)
        self.assertEqual(pop_from_cache(obj, "entry", b=2, a=1), 123)

        self.assertEqual(obj.compute(5, a=1, b=2), 26)
        self.assertEqual(obj.compute(5, b=2, a=1), 26)
        self.assertEqual(obj.calls, 1)


if __name__ == "__main__":
    unittest.main()
