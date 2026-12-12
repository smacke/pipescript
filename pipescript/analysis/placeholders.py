from __future__ import annotations

import ast
import builtins
import itertools
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from types import FrameType
from typing import cast

import pyccolo as pyc
from pyccolo import fast

from pipescript.analysis.extract_names import ExtractNames


class FreeVarTransformer(ast.NodeTransformer):
    """Rewrite each free-variable read in a synthesized lambda/block body to a
    ``_dynamic_lookup("name")`` call, resolved at runtime against the live call
    stack (see ``pipescript.api.utils._resolve_enclosing_frame``). ``frame`` is
    accepted for API symmetry with the enclosing-scope analysis but is not needed
    to resolve names -- resolution walks the stack that is live when the rewritten
    code actually runs, so it survives arbitrary synthesized-lambda nesting and
    holds no frame references."""

    def __init__(self, freevars: set[str], frame: FrameType | None = None) -> None:
        self.freevars = freevars

    def visit_BinOp(self, node: ast.BinOp) -> ast.BinOp:
        from pipescript.tracers.pipeline_tracer import PipelineTracer

        if (
            id(node)
            in pyc.BaseTracer.augmented_node_ids_by_spec[
                PipelineTracer.pipeline_op_assign_spec
            ]
        ):
            node.left = self.visit(node.left)
        else:
            self.generic_visit(node)
        return node

    @fast.location_of_arg
    def visit_Name(self, node: ast.Name) -> ast.Name | ast.Call:
        if node.id not in self.freevars:
            return node
        from pipescript.api.utils import _dynamic_lookup

        return fast.Call(
            func=fast.Name(_dynamic_lookup.__name__, ast.Load()),
            args=[fast.Constant(value=node.id)],
            keywords=[],
        )


class SingletonArgCounterMixin:
    _arg_ctr = 0

    @property
    def arg_ctr(self) -> int:
        return self._arg_ctr

    @arg_ctr.setter
    def arg_ctr(self, new_arg_ctr: int) -> None:
        SingletonArgCounterMixin._arg_ctr = new_arg_ctr

    @classmethod
    def create_placeholder_lambda(
        cls,
        placeholder_names: list[str],
        orig_ctr: int,
        lambda_body: ast.expr,
        frame: FrameType,
        created_starred_arg: bool = False,
    ) -> tuple[ast.Lambda, set[str], ast.expr | None]:
        num_lambda_args = cls._arg_ctr - orig_ctr
        lambda_args = []
        extra_defaults = ExtractNames.extract_names(lambda_body) - set(
            placeholder_names
        )
        for arg_idx in range(orig_ctr, orig_ctr + num_lambda_args):
            arg = f"_{arg_idx}"
            lambda_args.append(arg)
            extra_defaults.discard(arg)
        lambda_args.extend(placeholder_names)
        if created_starred_arg:
            lambda_args.append(f"*_{cls._arg_ctr}")
            cls._arg_ctr += 1
        modified_lambda_body: ast.expr | None = None
        if frame.f_locals is not frame.f_globals:
            # A free name that is a function local *not* also visible as a global
            # goes through the ``_dynamic_lookup`` runtime accessor rather than a
            # ``name=name`` default arg. Default-arg capture only binds correctly
            # when the lambda is ``pyc.eval``'d directly; once a macro nests this
            # lambda inside another synthesized lambda (e.g. a ``fork[...]`` branch
            # re-embedded in an outer ``lambda: fork((...), _outer)``), the default
            # is evaluated in the outer lambda's globals-only scope, where a pure
            # local is invisible -- this is the bug that kept ``fork`` branches
            # from seeing enclosing locals. ``_dynamic_lookup`` (an injected
            # builtin resolving against the live call stack) is position
            # independent, so it survives arbitrary nesting with no per-macro
            # cooperation. Names that *are* visible as globals keep the default-arg
            # path below: it resolves the local at (immediate) creation and the
            # global when the lambda is created lazily -- which the live stack
            # cannot do, since by then the defining frame may be gone (e.g.
            # ``pyc.eval("$ |> fork[$ |> o.twice, ...]", {"o": obj})(5)``).
            freevars = {
                arg
                for arg in extra_defaults
                if arg not in frame.f_globals and not hasattr(builtins, arg)
                # statement-block markers are resolved by MacroTracer when the
                # consuming subscript macro is expanded, not by name lookup.
                and not arg.startswith("__pyc_block_")
            }
            if len(freevars) > 0:
                modified_lambda_body = FreeVarTransformer(freevars, frame).visit(
                    lambda_body
                )
        # Capture as default args only names that are both a local *and* a global
        # (so the lazy-creation global fallback exists); pure locals are handled
        # above via ``_dynamic_lookup``, pure globals resolve lexically.
        extra_defaults = {
            arg
            for arg in extra_defaults
            if arg in frame.f_locals and arg in frame.f_globals
        }
        lambda_arg_str = ", ".join(
            itertools.chain(lambda_args, (f"{arg}={arg}" for arg in extra_defaults))
        )
        return (
            cast(
                ast.Lambda,
                cast(
                    ast.Expr, ast.parse(f"lambda {lambda_arg_str}: None").body[0]
                ).value,
            ),
            extra_defaults,
            modified_lambda_body,
        )


# TODO: this analysis logic is doing double duty for chain transformations and pipeline step transformations,
#  leading to some confusing logic / flags, e.g. `check_all_calls` and `allow_top_level`. Probably the common
#  functionality should be extracted and two separate classes used for each type of transformation.
#  `allow_top_level` is still probably sound as a flag.
class PlaceholderReplacer(ast.NodeVisitor, SingletonArgCounterMixin):
    def __init__(self, arg_placeholder_spec: pyc.AugmentationSpec) -> None:
        self.mutate = False
        self.allow_top_level = False
        self.check_all_calls = False
        self.placeholder_names: dict[str, None] = {}
        self.arg_placeholder_spec = arg_placeholder_spec

    @contextmanager
    def disallow_top_level(self) -> Generator[None, None, None]:
        old_allow_top_level = self.allow_top_level
        try:
            self.allow_top_level = False
            yield
        finally:
            self.allow_top_level = old_allow_top_level

    def visit_Call(self, node: ast.Call) -> None:
        if self.check_all_calls:
            with self.disallow_top_level():
                self.generic_visit(node)
            return
        if not isinstance(node.func, ast.BinOp) or not pyc.BaseTracer.get_augmentations(
            id(node.func)
        ):
            # don't want to disallow top level yet -- if node.func is a call, still want to
            # be able to visit its args and keywords
            self.visit(node.func)
        if not self.allow_top_level:
            # defer visiting nested calls
            return
        with self.disallow_top_level():
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw.value)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        from pipescript.tracers.macro_tracer import MacroTracer

        if isinstance(node.value, ast.Name) and (
            node.value.id in MacroTracer.static_macros
            or node.value.id in MacroTracer.dynamic_macros
        ):
            # defer visiting nested quick lambdas
            return
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr in MacroTracer.dynamic_method_macros
        ):
            # The macro's slice is its own scope (defer it), but the *receiver*
            # is part of the enclosing expression -- e.g. `$.foreach[...]` used
            # as a pipe stage (`xs |> $.foreach[...]`), where `$` is the piped
            # value. Visit the receiver so its placeholder gets wrapped into the
            # stage lambda; otherwise the receiver `$` evaluates as an unbound
            # name at runtime before the macro handler can fire.
            self.visit(node.value.value)
            return
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if (
            not self.allow_top_level
            and isinstance(node.op, ast.BitOr)
            and pyc.BaseTracer.get_augmentations(id(node))
        ):
            # defer visiting nested pipeline ops
            return
        with self.disallow_top_level():
            self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if (
            id(node)
            not in pyc.BaseTracer.augmented_node_ids_by_spec[self.arg_placeholder_spec]
        ):
            return
        assert node.id.startswith("_")
        arg_ctr = self.arg_ctr
        name = node.id
        if name == "_":
            self.arg_ctr += 1
        elif len(name) > 1 and name[0] == "_" and name[1].isalpha():
            name = name[1:]
            self.placeholder_names[name] = None
        if not self.mutate:
            return
        if name == "_":
            node.id = f"_{arg_ctr}"
        else:
            node.id = name
        pyc.BaseTracer.augmented_node_ids_by_spec[self.arg_placeholder_spec].discard(
            id(node)
        )

    def search(
        self,
        node: ast.AST | Sequence[ast.AST],
        allow_top_level: bool,
        check_all_calls: bool,
    ) -> bool:
        if isinstance(node, list):
            return any(
                self.search(
                    inner,
                    allow_top_level=allow_top_level,
                    check_all_calls=check_all_calls,
                )
                for inner in node
            )
        assert isinstance(node, ast.AST)
        orig_ctr = self.arg_ctr
        try:
            self.allow_top_level = allow_top_level
            self.check_all_calls = check_all_calls
            self.visit(node)
            found = self.arg_ctr > orig_ctr or len(self.placeholder_names) > 0
        finally:
            self.arg_ctr = orig_ctr
            self.placeholder_names.clear()
        return found

    def rewrite(
        self, node: ast.expr, allow_top_level: bool, check_all_calls: bool
    ) -> list[str]:
        old_mutate = self.mutate
        try:
            self.mutate = True
            self.allow_top_level = allow_top_level
            self.check_all_calls = check_all_calls
            self.visit(node)
            ret = self.placeholder_names
        finally:
            self.mutate = old_mutate
            self.placeholder_names = {}
        return list(ret.keys())
