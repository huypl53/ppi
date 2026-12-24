---
name: add-dependency
description: How to add, upgrade or remove a dependency of a Python project. Use it before you change the dependencies in a pyproject.toml.
---
1. Look for another way first: the standard library, or a dependency that the project has already.
2. Use the tool of the project, which also updates its lock file: `uv add` with a `uv.lock`, `poetry add` with a `poetry.lock`. Without a lock file, edit `dependencies` in `pyproject.toml`, and install it into `.venv`.
3. Give the oldest version that works, as in `httpx>=0.27`. Set an upper limit only if a newer version is known to break something.
4. Call `check_dependencies`, and then run the tests.
