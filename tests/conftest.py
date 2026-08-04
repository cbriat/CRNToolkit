"""pytest configuration for the ``crn_toolkit`` test suite.

The package's nine public analysis entry points were renamed from ``test_*``
to ``check_*`` (``check_ergodicity``, ``check_acr``, ``check_rpa``, ...)
precisely so pytest would no longer collect them. The old names survive as
deprecated ``test_*`` aliases for back-compat:

    test_ergodicity, test_acr, test_rpa, test_sign_ergodicity,
    test_interval_ergodicity, test_robust_ergodicity,
    test_structural_ergodicity, test_shinar_feinberg_acr,
    test_kms_structural_acr

Should any test module import one of these deprecated aliases at module
scope, it would put a ``test_*`` name into the module namespace, pytest would
collect it as if it were a test function, and it would error with
``fixture 'network' not found`` (the API functions take a ``network``
argument, which pytest tries to satisfy as a fixture).

Neither knob in ``pyproject.toml`` can express the exclusion:

* ``python_functions`` globs cannot separate the API names from the genuine
  tests, because they share the same naming shape -- ``test_acr`` is API but
  ``test_acr_integrator`` is a real test. Any glob narrow enough to drop the
  former also silently drops real tests, including ones not yet written.
* ``--deselect`` matches by node id *prefix* (see ``_pytest/main.py``:
  ``colitem.nodeid.startswith(deselect_prefixes)``), so deselecting
  ``::test_acr`` also drops ``test_acr_integrator``, ``test_acr_kms_*`` and
  friends.

So the filter lives here instead, and is expressed structurally rather than as
a list of names: drop a collected function only when it is *imported* into the
test module rather than *defined* in it. A genuine test is by construction
defined in the module that yields it, so this rule cannot drop one. It also
needs no maintenance when the API functions are eventually renamed.
"""
from __future__ import annotations


def pytest_collection_modifyitems(config, items):
    """Deselect ``test_*`` callables that are imported, not defined locally."""
    kept = []
    deselected = []

    for item in items:
        func = getattr(item, "function", None)
        module = getattr(item, "module", None)

        # Only consider plain module-level functions; leave classes, fixtures
        # and anything exotic untouched.
        if func is None or module is None:
            kept.append(item)
            continue

        defining_module = getattr(func, "__module__", None)
        if defining_module is not None and defining_module != module.__name__:
            deselected.append(item)
        else:
            kept.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
