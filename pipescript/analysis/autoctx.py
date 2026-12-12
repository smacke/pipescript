"""Lexically scope the tail of a pipeline inside a bracketed macro."""

from __future__ import annotations

import keyword
import re
import tokenize
from typing import Callable

import pyccolo as pyc
from pyccolo.syntax_augmentation import _line_starts, make_tokens_by_line, offset_of

from pipescript.analysis.pipeline_lowering import _chains, _macro_stage, _scan


class AutoctxRewrite(pyc.CustomRewrite):
    """Expand markers before placeholders and pipeline operators are lowered."""

    def rewrite(
        self, code: str, register: Callable[[int, int], None]
    ) -> tuple[str, list[tuple[int, int, int]]]:
        if "autoctx" not in code:
            return code, []
        scan = _scan(code)
        if scan is None:
            return code, []
        scan = scan._replace(blanked=re.sub(r"\\(?=\r?\n)", " ", scan.blanked))
        visible = list(code)
        starts = _line_starts(code)
        for line in make_tokens_by_line(code.splitlines(keepends=True)):
            for token in line:
                if token.type == tokenize.COMMENT:
                    start = offset_of(starts, *token.start)
                    end = offset_of(starts, *token.end)
                    visible[start:end] = " " * (end - start)
        uncommented = "".join(visible)
        replacements: list[tuple[int, int, str]] = []
        for chain in _chains(scan, len(code)):
            for index, incoming in enumerate(chain.ops):
                stage_start = incoming.end
                outgoing = chain.ops[index + 1] if index + 1 < len(chain.ops) else None
                stage_end = outgoing.start if outgoing is not None else chain.end
                stage_text = scan.blanked[stage_start:stage_end]
                stage = stage_text.strip()
                target = "context"
                if stage != "autoctx":
                    macro = _macro_stage(
                        scan, stage_start, stage_end, frozenset({"autoctx"})
                    )
                    if macro is None or macro[3] != "[":
                        continue
                    target = uncommented[macro[1] : macro[2]].strip() or target
                    if not target.isidentifier() or keyword.iskeyword(target):
                        raise SyntaxError("autoctx expects a single macro name")
                if incoming.text not in {"|>", "?>", ".>"}:
                    raise SyntaxError("autoctx requires a forward pipe or composition")
                marker_start = stage_start + len(stage_text) - len(stage_text.lstrip())
                if outgoing is None:
                    marker_end = stage_end
                    while uncommented[marker_end - 1].isspace():
                        marker_end -= 1
                    replacements.append((marker_start, marker_end, f"{target}[$]"))
                    continue
                if outgoing.text in {"|>", ".>"}:
                    replacement = f"{target}["
                elif outgoing.text in {"*|>", "**|>", "?>", "*?>", "**?>", "|>>"}:
                    replacement = f"{target}[$ {outgoing.text}"
                else:
                    raise SyntaxError("autoctx body requires a forward pipeline")
                marker_end = outgoing.end
                gap = code[marker_start:marker_end]
                replacement += "\n" * gap.count("\n")
                replacements.append((marker_start, marker_end, replacement))
                close = chain.end
                while close > marker_end and uncommented[close - 1].isspace():
                    close -= 1
                replacements.append((close, close, "]"))
        edits = []
        for start, end, replacement in sorted(replacements, reverse=True):
            code = code[:start] + replacement + code[end:]
            edits.append((start, end, len(replacement)))
        edits.sort()
        return code, edits
