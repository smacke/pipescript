from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import pyccolo as pyc
import pytest

from pipescript.tracers.brace_block_tracer import BraceBlockTracer
from pipescript.tracers.macro_tracer import MacroTracer
from pipescript.tracers.pipeline_tracer import PipelineTracer


@pytest.fixture(autouse=True)
def tracers() -> Generator[None, None, None]:
    with BraceBlockTracer, PipelineTracer, MacroTracer:
        yield


@pytest.mark.parametrize("marker", ["autoctx", "autoctx[]", "autoctx[context]"])
def test_default_context(marker):
    events = []

    @contextmanager
    def manager():
        events.append("enter")
        try:
            yield 1
        finally:
            events.append("exit")

    def step(value):
        assert events == ["enter"]
        return value + 2

    assert pyc.eval(f"manager() |> {marker} |> $ + 1 |> step", locals()) == 4
    assert events == ["enter", "exit"]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("1 |> autoctx[do] |> $ + 1 |> $ + 2", 1),
        ("1 |> autoctx[f] |> $ + 1 |> $ + 2", 4),
        ("(1 |> autoctx[do] |> $ + 1) |> $ + 2", 3),
        ("[1 |> autoctx[do] |> $ + 1, 2 |> autoctx[f] |> $ + 2]", [1, 4]),
        ("1 |> autoctx[do] |> autoctx[f] |> $ + 1", 1),
        ("[1, 2] |> map[$ |> autoctx[do] |> $ + 1]", [1, 2]),
        ("(f[$] .> autoctx[do] .> f[$ + 1] .> $ + 2)(1)", 1),
        ("1 |> autoctx[f]", 1),
        ("(1, 2) |> autoctx[f] *|> $ + $", 3),
        ('"autoctx[do] |> boom" |> autoctx[f] |> str.upper', "AUTOCTX[DO] |> BOOM"),
        ("(1 |> autoctx[f]  # capture through comment\n |> $ + 1)", 2),
        ("1 |> autoctx[f] |> $ + 1 == 2", True),
        ("(1 |> autoctx[do] |> $ + 1) + (2 |> autoctx[f] |> $ + 2)", 5),
        ("(1 |> autoctx[do] |> $ + 1, 2 |> autoctx[f] |> $ + 2)", (1, 4)),
        ("(1 |> autoctx[f] |> $ + 1, 2)", (2, 2)),
        ("(1 |> autoctx[f] |> $ + 1 # trailing comment\n)", 2),
        ("(1 |> autoctx[f] |> 'answer' + str($))", "answer1"),
        ("(1 |> autoctx[f] |> 'answer#' + str($) # comment\n)", "answer#1"),
        ("(1 |> autoctx[f] |> $ + 1 if True else 0)", 2),
        ("[value |> autoctx[do] |> $ + 1 for value in [1, 2]]", [1, 2]),
        ("(1 |> autoctx[f]\n |> $ + 1\n |> $ + 2)", 4),
        ("(1 |>\n autoctx[f]\n |> $ + 1)", 2),
        ("1 |> autoctx[f] \\\n |> $ + 1", 2),
        ("1 |> \\\n autoctx[f] |> $ + 1", 2),
        ("1 |> autoctx[ # target\n f] |> $ + 1", 2),
        ("(|> 1 |> autoctx[f] |> $ + 1)()", 2),
        ("f[$ |> autoctx[f] |> $ + 1](1)", 2),
        ("None |> autoctx[f] ?> $ + 1", None),
        ("None ?> autoctx[context] |> $ + 1", None),
        ("{'left': 1, 'right': 2} |> autoctx[f] **|> $left + $right", 3),
    ],
)
def test_scope_and_pipeline_operators(source, expected):
    assert pyc.eval(source) == expected


def test_exception_exits_context():
    events = []

    @contextmanager
    def manager():
        try:
            yield 1
        finally:
            events.append("exit")

    with pytest.raises(ZeroDivisionError):
        pyc.eval("manager() |> autoctx |> $ + 1 |> $ / 0", locals())
    assert events == ["exit"]


def test_dynamic_macro_target():
    env = pyc.exec("foo = macro[do[$$]]")
    MacroTracer.dynamic_macros["foo"] = env["foo"]
    try:
        assert pyc.eval("1 |> autoctx[foo] |> $ + 1 |> $ + 2", env) == 1
    finally:
        MacroTracer.dynamic_macros.pop("foo")


@pytest.mark.parametrize(
    "target", ["foo, bar", "foo()", "42", "foo.bar", "'foo'", "if"]
)
def test_invalid_target(target):
    with pytest.raises(SyntaxError, match="autoctx"):
        pyc.eval(f"1 |> autoctx[{target}] |> $ + 1")


def test_statement_and_brace_boundaries():
    env = pyc.exec("first = 1 |> autoctx[do] |> $ + 1; second = 2 |> $ + 3")
    assert (env["first"], env["second"]) == (1, 5)
    assert pyc.eval("1 |> f{ $ |> autoctx[do] |> $ + 1 }") == 1


def test_plain_python_autoctx_name_is_untouched():
    assert pyc.eval("autoctx[0]", {"autoctx": [42]}) == 42


@pytest.mark.parametrize("marker", ["autoctx", "autoctx[]"])
def test_empty_tail_enters_and_exits_context(marker):
    events = []

    @contextmanager
    def manager():
        events.append("enter")
        try:
            yield 42
        finally:
            events.append("exit")

    assert pyc.eval(f"manager() |> {marker}", locals()) == 42
    assert events == ["enter", "exit"]


def test_nested_context_lifetimes():
    events = []

    @contextmanager
    def manager(value):
        events.append(("enter", value))
        try:
            yield value
        finally:
            events.append(("exit", value))

    def check(value):
        assert events == [("enter", 1), ("enter", 2)]
        return value + 1

    source = "manager(1) |> autoctx |> manager($ + 1) |> autoctx |> check"
    assert pyc.eval(source, locals()) == 3
    assert events == [("enter", 1), ("enter", 2), ("exit", 2), ("exit", 1)]


@pytest.mark.parametrize(
    "source",
    [
        "1 |> autoctx[f] |> $ + 17",
        "(1 |> autoctx[f]\n |> autoctx[do] |> $ + 17)",
        "(1 |>\n autoctx[f]\n |> $ + 17)",
        "1 |> autoctx[f] \\\n |> $ + 17",
    ],
)
def test_rewrite_preserves_tracked_positions(source):
    lines = source.splitlines()
    line_number = next(index for index, line in enumerate(lines, 1) if "17" in line)
    column = lines[line_number - 1].index("17")
    transformed, positions = PipelineTracer.instance().transform(
        source, positions=[(line_number, column)]
    )
    tracked_line, tracked_column = positions[0]
    assert transformed.splitlines()[tracked_line - 1][tracked_column:].startswith("17")


def test_repeated_execution_and_enclosing_locals():
    env = pyc.exec(
        "def calculate(value, increment):\n"
        "    return value |> autoctx[f] |> $ + increment |> $ * 2\n"
    )
    assert env["calculate"](1, 2) == 6
    assert env["calculate"](3, 4) == 14


@pytest.mark.parametrize(
    "source",
    [
        "(1, 2) *|> autoctx[f] |> $ + 1",
        "1 |> autoctx[f] <| str",
    ],
)
def test_unsupported_boundary_operators(source):
    with pytest.raises(SyntaxError, match="autoctx"):
        pyc.eval(source)
