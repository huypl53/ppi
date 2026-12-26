"""The built-in extensions: each module or package in here is one, with its name.

It is imported only if the user turned it on. As for any other extension, `ppi` itself is
all that it may import of ppi, which `tests/test_builtin.py` checks.

A command that one registers is also kept in `ppi._commands.OFF`, which the terminal
reads without importing anything here. `tests/test_builtin_commands.py` fails when the
two differ.
"""
