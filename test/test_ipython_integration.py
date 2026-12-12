"""End-to-end test that the ``%load_ext pipescript`` path actually instruments
user cells -- exercising the real IPython extension wiring (input transformers,
ast transformers, and per-cell filename binding) rather than driving the tracers
directly.

This guards against integration regressions like the IPython 9 cell-name
off-by-one, where the extension loaded but ``|>`` silently degraded to a plain
bitwise-or because the rewriter treated user cells as untraced.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("IPython")


def test_fast_traceback_points_at_failing_statement():
    pytest.importorskip("IPython", minversion="8.0")
    script = textwrap.dedent(
        """
        import re
        import IPython.core.ultratb as ultratb
        from IPython.core.interactiveshell import InteractiveShell

        shell = InteractiveShell.instance()
        shell.run_cell("%load_ext pipescript", store_history=True)
        shell.run_cell(
            "prefix = 0\\n\\ndef within_seed_offset(i, seed):\\n"
            "    i += 10 ** 14\\n    size = len(seed)\\n    assert False\\n"
            "    return i + size",
            store_history=True,
        )
        ultratb.get_line_number_of_frame = lambda frame: ultratb.FAST_THRESHOLD + 1
        result = shell.run_cell('within_seed_offset(1, "abc")', store_history=True)
        assert isinstance(result.error_in_exec, AssertionError)
        rendered = "\\n".join(shell.InteractiveTB.structured_traceback(
            type(result.error_in_exec), result.error_in_exec,
            result.error_in_exec.__traceback__,
        ))
        rendered = re.sub(r"\\x1b\\[[0-9;]*m", "", rendered)
        assert re.search(r"---->\\s+6\\s+assert False", rendered), rendered
        """
    )
    env = {key: value for key, value in os.environ.items() if key != "PYCCOLO_DEV_MODE"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _fresh_shell():
    from IPython.core.interactiveshell import InteractiveShell

    InteractiveShell.clear_instance()
    shell = InteractiveShell.instance()
    result = shell.run_cell("%load_ext pipescript", store_history=True)
    # An extension that fails to load leaves ``|>`` as plain Python, so every
    # assertion below would instead die of an unrelated-looking SyntaxError.
    assert result.error_in_exec is None, result.error_in_exec
    return shell


def _run(shell, code: str):
    result = shell.run_cell(code, store_history=True)
    # A cell whose syntax augmenters never ran fails *before* exec, so checking
    # only ``error_in_exec`` would let a SyntaxError through as a ``None`` value.
    assert result.error_before_exec is None, result.error_before_exec
    assert result.error_in_exec is None, result.error_in_exec
    return result.result


def test_pipe_is_instrumented_via_load_ext():
    shell = _fresh_shell()
    try:
        assert _run(shell, "(3, 4, 1, 5, 6) |> sorted |> tuple") == (1, 3, 4, 5, 6)
        # a couple more cells to ensure it keeps working across the notebook
        assert _run(shell, "range(1, 5) |> reduce[$ * $]") == 24
        assert _run(shell, "5 |> fork{ $ + 1, $ * 2 }") == (6, 10)
    finally:
        from IPython.core.interactiveshell import InteractiveShell

        InteractiveShell.clear_instance()


def test_autoctx_via_load_ext():
    shell = _fresh_shell()
    try:
        _run(
            shell,
            "from contextlib import nullcontext\nfoo = macro[do[$$]]",
        )
        assert _run(shell, "1 |> autoctx[foo] |> $ + 1 |> $ + 2") == 1
        assert _run(shell, "nullcontext(1) |> autoctx |> $ + 1 |> $ + 2") == 4
        assert _run(shell, "nullcontext(2) |> autoctx[] |> $ + 1") == 3
    finally:
        from IPython.core.interactiveshell import InteractiveShell

        InteractiveShell.clear_instance()


def test_pipe_into_placeholder_expression():
    """``1 |> $ + 1`` -- piping into an expression rather than a callable.

    On IPython < 9 the pipe used to degrade to a bitwise-or against IPython's
    ``_`` last-output variable (``1 | _ + 1``), because ``ExecutionInfo`` there
    carries no ``transformed_cell`` and pyccolo dropped the source phase's
    rewriter along with every position its augmenters had registered.
    """
    shell = _fresh_shell()
    try:
        assert _run(shell, "1 |> $ + 1") == 2
        assert _run(shell, "10 |> $ * 2 |> $ - 5") == 15
    finally:
        from IPython.core.interactiveshell import InteractiveShell

        InteractiveShell.clear_instance()


def test_context_pipeline_assigns_undefined_name(tmp_path):
    source = tmp_path / "lines.txt"
    source.write_text("first\nsecond\n")
    shell = _fresh_shell()
    try:
        assert "bar" not in shell.user_ns
        assert (
            _run(
                shell,
                f"open({str(source)!r}, 'r') |> "
                "context[$.read().strip().splitlines() |>> bar |> null]",
            )
            is None
        )
        assert shell.user_ns["bar"] == ["first", "second"]
    finally:
        from IPython.core.interactiveshell import InteractiveShell

        InteractiveShell.clear_instance()
