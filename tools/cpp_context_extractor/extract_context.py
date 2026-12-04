#!/usr/bin/env python3
"""Prefix-causal C++20 context extractor using libclang.

Truncates source strictly at byte or token boundary t before Clang parsing,
and emits JSON conforming to docs/08_PROGRAM_REPRESENTATION.md.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
import tempfile
from ctypes import POINTER, byref, c_char_p, c_uint
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from libclang_bindings import (  # noqa: E402
    CURSOR_KINDS,
    CX_CXXPrivate,
    CX_CXXProtected,
    CX_CXXPublic,
    CXChildVisit_Continue,
    CXChildVisit_Recurse,
    CXCursor,
    CXCursorVisitor,
    CXDiagnostic_Error,
    CXDiagnostic_Fatal,
    CXDiagnostic_Ignored,
    CXDiagnostic_Note,
    CXDiagnostic_Warning,
    CXToken,
    CXTranslationUnit_CacheCompletionResults,
    CXTranslationUnit_CreatePreambleOnFirstParse,
    CXTranslationUnit_DetailedPreprocessingRecord,
    CXTranslationUnit_Incomplete,
    CXTranslationUnit_KeepGoing,
    CXTranslationUnit_PrecompiledPreamble,
    CXType,
    CXUnsavedFile,
    DECL_KINDS,
    REF_KINDS,
    SCOPE_KINDS,
    TYPE_CATEGORIES,
    cx_str,
    get_location_info,
    get_range_span,
    lib,
)

INCOMPLETE_PREFIX_MARKERS = (
    "expected '}'",
    "expected ';'",
    "expected ')'",
    "expected expression",
    "expected unqualified-id",
    "expected parameter declarator",
    "unterminated",
    "at end of declaration",
    "expected a type",
    "expected ',' or '>'",
)


def _severity_name(sev: int) -> str:
    return {
        CXDiagnostic_Ignored: "ignored",
        CXDiagnostic_Note: "note",
        CXDiagnostic_Warning: "warning",
        CXDiagnostic_Error: "error",
        CXDiagnostic_Fatal: "fatal",
    }.get(sev, "unknown")


def _visibility_name(acc: int) -> str:
    return {
        CX_CXXPublic: "public",
        CX_CXXProtected: "protected",
        CX_CXXPrivate: "private",
    }.get(acc, "not_applicable")


def _compute_token_cutoff_byte(
    source_bytes: bytes,
    token_limit: int,
    virtual_name: str,
    clang_flags: list[str],
) -> tuple[int, int]:
    """Return (cutoff_byte, actual_token_count) for token_limit using libclang lexer."""
    if token_limit <= 0:
        return 0, 0

    idx = lib.clang_createIndex(0, 0)
    try:
        args_arr = (c_char_p * len(clang_flags))(*[f.encode("utf-8") for f in clang_flags])
        unsaved = CXUnsavedFile(
            Filename=virtual_name.encode("utf-8"),
            Contents=source_bytes,
            Length=len(source_bytes),
        )
        tu = lib.clang_parseTranslationUnit(
            idx,
            virtual_name.encode("utf-8"),
            args_arr,
            len(clang_flags),
            byref(unsaved),
            1,
            CXTranslationUnit_Incomplete | CXTranslationUnit_KeepGoing,
        )
        if not tu:
            return len(source_bytes), 0
        try:
            cx_file = lib.clang_getFile(tu, virtual_name.encode("utf-8"))
            if not cx_file:
                return 0, 0
            start_loc = lib.clang_getLocationForOffset(tu, cx_file, 0)
            end_loc = lib.clang_getLocationForOffset(tu, cx_file, len(source_bytes))
            rng = lib.clang_getRange(start_loc, end_loc)
            tokens_ptr = POINTER(CXToken)()
            num_tokens = c_uint(0)
            lib.clang_tokenize(tu, rng, byref(tokens_ptr), byref(num_tokens))
            total = int(num_tokens.value)
            try:
                if total == 0:
                    return 0, 0
                if token_limit >= total:
                    span = get_range_span(lib.clang_getTokenExtent(tu, tokens_ptr[total - 1]))
                    return span["end_byte"], total
                span = get_range_span(lib.clang_getTokenExtent(tu, tokens_ptr[token_limit - 1]))
                return span["end_byte"], token_limit
            finally:
                if tokens_ptr:
                    lib.clang_disposeTokens(tu, tokens_ptr, num_tokens)
        finally:
            lib.clang_disposeTranslationUnit(tu)
    finally:
        lib.clang_disposeIndex(idx)


def _count_tokens_in_prefix(
    prefix_bytes: bytes,
    virtual_name: str,
    clang_flags: list[str],
) -> int:
    if not prefix_bytes:
        return 0
    idx = lib.clang_createIndex(0, 0)
    try:
        args_arr = (c_char_p * len(clang_flags))(*[f.encode("utf-8") for f in clang_flags])
        unsaved = CXUnsavedFile(
            Filename=virtual_name.encode("utf-8"),
            Contents=prefix_bytes,
            Length=len(prefix_bytes),
        )
        tu = lib.clang_parseTranslationUnit(
            idx,
            virtual_name.encode("utf-8"),
            args_arr,
            len(clang_flags),
            byref(unsaved),
            1,
            CXTranslationUnit_Incomplete | CXTranslationUnit_KeepGoing,
        )
        if not tu:
            return 0
        try:
            cx_file = lib.clang_getFile(tu, virtual_name.encode("utf-8"))
            if not cx_file:
                return 0
            start_loc = lib.clang_getLocationForOffset(tu, cx_file, 0)
            end_loc = lib.clang_getLocationForOffset(tu, cx_file, len(prefix_bytes))
            rng = lib.clang_getRange(start_loc, end_loc)
            tokens_ptr = POINTER(CXToken)()
            num_tokens = c_uint(0)
            lib.clang_tokenize(tu, rng, byref(tokens_ptr), byref(num_tokens))
            total = int(num_tokens.value)
            if tokens_ptr:
                lib.clang_disposeTokens(tu, tokens_ptr, num_tokens)
            return total
        finally:
            lib.clang_disposeTranslationUnit(tu)
    finally:
        lib.clang_disposeIndex(idx)


_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]', re.MULTILINE)
_CACHED_CLANG_VERSION: str | None = None


def _get_clang_version() -> str:
    global _CACHED_CLANG_VERSION
    if _CACHED_CLANG_VERSION is None:
        _CACHED_CLANG_VERSION = cx_str(lib.clang_getClangVersion())
    return _CACHED_CLANG_VERSION


def _count_tokens_in_tu(tu: Any, virtual_name: str, prefix_len: int) -> int:
    if prefix_len <= 0:
        return 0
    cx_file = lib.clang_getFile(tu, virtual_name.encode("utf-8"))
    if not cx_file:
        return 0
    start_loc = lib.clang_getLocationForOffset(tu, cx_file, 0)
    end_loc = lib.clang_getLocationForOffset(tu, cx_file, prefix_len)
    rng = lib.clang_getRange(start_loc, end_loc)
    tokens_ptr = POINTER(CXToken)()
    num_tokens = c_uint(0)
    lib.clang_tokenize(tu, rng, byref(tokens_ptr), byref(num_tokens))
    total = int(num_tokens.value)
    if tokens_ptr:
        lib.clang_disposeTokens(tu, tokens_ptr, num_tokens)
    return total


class PersistentPrefixExtractor:
    """Persistent in-process C++20 extractor supporting precompiled header preambles."""

    def __init__(self) -> None:
        self._idx = lib.clang_createIndex(0, 0)
        self._scratch_dir = tempfile.TemporaryDirectory(prefix="clang_pch_")
        self._tus: dict[tuple[str, tuple[str, ...]], tuple[Any, str]] = {}

    def close(self) -> None:
        for tu, _ in self._tus.values():
            if tu:
                lib.clang_disposeTranslationUnit(tu)
        self._tus.clear()
        if self._idx:
            lib.clang_disposeIndex(self._idx)
            self._idx = None
        self._scratch_dir.cleanup()

    def __enter__(self) -> "PersistentPrefixExtractor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _get_or_reparse_tu(
        self, vname: str, flags: list[str], prefix_bytes: bytes
    ) -> tuple[Any, str]:
        key = (vname, tuple(flags))
        entry = self._tus.get(key)
        if entry is None:
            backing = Path(self._scratch_dir.name) / Path(vname).name
            backing.parent.mkdir(parents=True, exist_ok=True)
            backing.write_bytes(b"")
            backing_str = str(backing)
            unsaved = CXUnsavedFile(
                Filename=backing_str.encode("utf-8"),
                Contents=prefix_bytes,
                Length=len(prefix_bytes),
            )
            args_arr = (c_char_p * len(flags))(*[f.encode("utf-8") for f in flags])
            tu_flags = (
                CXTranslationUnit_Incomplete
                | CXTranslationUnit_PrecompiledPreamble
                | CXTranslationUnit_CacheCompletionResults
                | CXTranslationUnit_CreatePreambleOnFirstParse
                | CXTranslationUnit_KeepGoing
            )
            tu = lib.clang_parseTranslationUnit(
                self._idx,
                backing_str.encode("utf-8"),
                args_arr,
                len(flags),
                byref(unsaved),
                1,
                tu_flags,
            )
            if not tu:
                raise RuntimeError(f"libclang failed to parse prefix of {vname}")
            self._tus[key] = (tu, backing_str)
            return tu, backing_str

        tu, backing_str = entry
        unsaved = CXUnsavedFile(
            Filename=backing_str.encode("utf-8"),
            Contents=prefix_bytes,
            Length=len(prefix_bytes),
        )
        opts = lib.clang_defaultReparseOptions(tu)
        rc = lib.clang_reparseTranslationUnit(tu, 1, byref(unsaved), opts)
        if rc != 0:
            raise RuntimeError(f"libclang failed to reparse prefix of {vname} (code={rc})")
        return tu, backing_str

    def extract_file(
        self,
        source_path: str | Path,
        boundary: int,
        boundary_mode: str = "bytes",
        source_revision: str = "rev-0",
        extra_flags: list[str] | None = None,
        stale: bool = False,
        virtual_filename: str | None = None,
    ) -> dict[str, Any]:
        path = Path(source_path)
        raw_bytes = path.read_bytes()
        vname = virtual_filename or path.name
        return self.extract_bytes(
            raw_bytes=raw_bytes,
            boundary=boundary,
            boundary_mode=boundary_mode,
            source_revision=source_revision,
            extra_flags=extra_flags,
            stale=stale,
            virtual_filename=vname,
        )

    def extract_bytes(
        self,
        raw_bytes: bytes,
        boundary: int,
        boundary_mode: str = "bytes",
        source_revision: str = "rev-0",
        extra_flags: list[str] | None = None,
        stale: bool = False,
        virtual_filename: str = "unit.cpp",
    ) -> dict[str, Any]:
        flags = ["-std=c++20", "-x", "c++"]
        if extra_flags:
            flags.extend(extra_flags)

        if boundary_mode == "bytes":
            cutoff_byte = max(0, min(boundary, len(raw_bytes)))
            prefix_bytes = raw_bytes[:cutoff_byte]
            tu, backing_str = self._get_or_reparse_tu(virtual_filename, flags, prefix_bytes)
            prefix_token_end = _count_tokens_in_tu(tu, backing_str, len(prefix_bytes))
        elif boundary_mode == "tokens":
            cutoff_byte, prefix_token_end = _compute_token_cutoff_byte(
                raw_bytes, max(0, boundary), virtual_filename, flags
            )
            prefix_bytes = raw_bytes[:cutoff_byte]
            tu, backing_str = self._get_or_reparse_tu(virtual_filename, flags, prefix_bytes)
        else:
            raise ValueError(f"Unsupported boundary_mode: {boundary_mode}")

        is_truncated = cutoff_byte < len(raw_bytes)
        return _extract_from_tu(
            tu=tu,
            vname=virtual_filename,
            backing_name=backing_str,
            flags=flags,
            prefix_bytes=prefix_bytes,
            cutoff_byte=cutoff_byte,
            prefix_token_end=prefix_token_end,
            is_truncated=is_truncated,
            boundary_mode=boundary_mode,
            boundary=boundary,
            source_revision=source_revision,
            stale=stale,
            preamble_cached=True,
        )


_CMAKE_TARGET_RE = re.compile(r"^\s*(?:add_library|add_executable)\s*\(\s*([A-Za-z0-9_.-]+)", re.MULTILINE)
_CMAKE_LINK_RE = re.compile(r"target_link_libraries\s*\(\s*([A-Za-z0-9_.-]+)\s+(?:PUBLIC|PRIVATE|INTERFACE\s+)?([^)]+)\)", re.DOTALL)


def extract_project_oop_graph(
    header_paths: list[str | Path],
    cmake_path: str | Path | None = None,
    extra_flags: list[str] | None = None,
) -> dict[str, Any]:
    """Extract the persistent Project OOP Graph from .hpp headers and CMakeLists.txt."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    cmake_targets: list[str] = []

    include_dirs = sorted({str(Path(p).resolve().parent) for p in header_paths})
    flags = [f"-I{d}" for d in include_dirs]
    if extra_flags:
        flags.extend(extra_flags)

    with PersistentPrefixExtractor() as ext:
        for hp in header_paths:
            p = Path(hp)
            raw = p.read_bytes()
            env = ext.extract_bytes(
                raw_bytes=raw,
                boundary=len(raw),
                boundary_mode="bytes",
                extra_flags=flags,
                virtual_filename=p.name,
            )
            ctx = env["context"]
            oop_rels = ctx.get("oop_relations", [])
            pure_classes = {r["target"] for r in oop_rels if r.get("edge_type") == "virtual_pure"}
            override_ids = {r["source"] for r in oop_rels if r.get("edge_type") == "overrides"}
            ownership_ids = {r["source"] for r in oop_rels if r.get("edge_type") == "ownership_wrapper"}

            local_id_map: dict[str, str] = {}
            for d in ctx.get("declarations", []):
                attrs = d.get("language_specific_attributes", {})
                kind = d.get("kind", "")
                if kind in ("ClassDecl", "StructDecl", "ClassTemplate") and d["id"] in pure_classes:
                    kind = "PureVirtualInterface"
                gid = f"{p.name}::{d['id']}"
                local_id_map[d["id"]] = gid
                nodes.append(
                    {
                        "node_id": gid,
                        "file": p.name,
                        "kind": kind,
                        "name": d.get("name", ""),
                        "resolution_status": d.get("resolution_status", "resolved"),
                        "is_template": bool(attrs.get("is_template")),
                        "is_virtual": bool(attrs.get("is_virtual")),
                        "is_pure_virtual": bool(attrs.get("is_pure_virtual")) or kind == "PureVirtualInterface",
                        "is_const_method": bool(attrs.get("is_const_method")),
                        "is_override": d["id"] in override_ids,
                        "has_ownership_wrapper": d["id"] in ownership_ids,
                    }
                )

            for r in oop_rels:
                edges.append(
                    {
                        "edge_type": r["edge_type"],
                        "source": local_id_map.get(r["source"], r["source"]),
                        "target": local_id_map.get(r["target"], r["target"]),
                    }
                )

    if cmake_path is not None and Path(cmake_path).exists():
        cmake_txt = Path(cmake_path).read_text(encoding="utf-8", errors="replace")
        for m in _CMAKE_TARGET_RE.finditer(cmake_txt):
            tgt = m.group(1)
            cmake_targets.append(tgt)
            nodes.append(
                {
                    "node_id": f"cmake::{tgt}",
                    "file": Path(cmake_path).name,
                    "kind": "CMakeTarget",
                    "name": tgt,
                    "resolution_status": "resolved",
                    "is_template": False,
                    "is_virtual": False,
                    "is_pure_virtual": False,
                    "is_const_method": False,
                    "is_override": False,
                    "has_ownership_wrapper": False,
                }
            )
        for m in _CMAKE_LINK_RE.finditer(cmake_txt):
            src_tgt = m.group(1)
            deps = [tok for tok in m.group(2).split() if tok not in ("PUBLIC", "PRIVATE", "INTERFACE")]
            for dep in deps:
                edges.append(
                    {
                        "edge_type": "links_target",
                        "source": f"cmake::{src_tgt}",
                        "target": dep,
                    }
                )

    return {"nodes": nodes, "edges": edges, "cmake_targets": cmake_targets}


def extract_prefix_context(
    source_path: str | Path,
    boundary: int,
    boundary_mode: str = "bytes",
    source_revision: str = "rev-0",
    extra_flags: list[str] | None = None,
    stale: bool = False,
    virtual_filename: str | None = None,
) -> dict[str, Any]:
    """Extract prefix-causal C++20 program context strictly up to boundary t."""
    with PersistentPrefixExtractor() as extractor:
        return extractor.extract_file(
            source_path=source_path,
            boundary=boundary,
            boundary_mode=boundary_mode,
            source_revision=source_revision,
            extra_flags=extra_flags,
            stale=stale,
            virtual_filename=virtual_filename,
        )


def _extract_from_tu(
    tu: Any,
    vname: str,
    backing_name: str,
    flags: list[str],
    prefix_bytes: bytes,
    cutoff_byte: int,
    prefix_token_end: int,
    is_truncated: bool,
    boundary_mode: str,
    boundary: int,
    source_revision: str,
    stale: bool,
    preamble_cached: bool = False,
) -> dict[str, Any]:
    """Extract structured program context from a parsed/reparsed libclang TU."""
    prefix_text = prefix_bytes.decode("utf-8", errors="replace")
    prefix_lines = prefix_text.splitlines()
    last_line = max(1, len(prefix_lines))

    clang_version = _get_clang_version()
    declarations: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    scopes: list[dict[str, Any]] = []
    types_map: dict[str, dict[str, Any]] = {}
    dependencies: list[dict[str, Any]] = []
    oop_relations: list[dict[str, Any]] = []
    for inc_match in _INCLUDE_RE.finditer(prefix_text):
        target = inc_match.group(1)
        dependencies.append(
            {
                "kind": "include",
                "target": target,
                "source_span": {"file": vname, "start_byte": inc_match.start(), "end_byte": inc_match.end()},
                "resolution_status": "stale" if stale else "resolved",
            }
        )
        oop_relations.append(
            {
                "edge_type": "include_dep",
                "source": vname,
                "target": target,
                "source_span": {"file": vname, "start_byte": inc_match.start(), "end_byte": inc_match.end()},
            }
        )
    diagnostics: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []

    decl_key_to_id: dict[tuple[str, int, int, str], str] = {}
    scope_stack: list[str] = ["scope-tu"]
    class_stack: list[str] = []
    method_stack: list[tuple[str, str]] = []

    scopes.append(
        {
            "scope_id": "scope-tu",
            "parent_scope_id": None,
            "scope_kind": "TranslationUnit",
            "declared_symbols": [],
            "source_span": {
                "file": vname,
                "start_line": 1,
                "start_column": 1,
                "start_byte": 0,
                "end_line": last_line,
                "end_column": len(prefix_lines[-1]) + 1 if prefix_lines else 1,
                "end_byte": cutoff_byte,
            },
            "visibility_status": "stale" if stale else "resolved",
        }
    )
    scope_by_id: dict[str, dict[str, Any]] = {"scope-tu": scopes[0]}

    def register_type(cx_type: CXType) -> str | None:
        if cx_type.kind == 0:
            return None
        spelling = cx_str(lib.clang_getTypeSpelling(cx_type))
        canon = lib.clang_getCanonicalType(cx_type)
        canon_spelling = cx_str(lib.clang_getTypeSpelling(canon)) or spelling
        if not canon_spelling:
            return None

        is_const = bool(lib.clang_isConstQualifiedType(cx_type))
        is_volatile = bool(lib.clang_isVolatileQualifiedType(cx_type))
        cv_quals = [q for q, flag in (("const", is_const), ("volatile", is_volatile)) if flag]
        cat = TYPE_CATEGORIES.get(cx_type.kind, f"kind_{cx_type.kind}")
        ref_kind = (
            "lvalue"
            if cx_type.kind == 103
            else ("rvalue" if cx_type.kind == 104 else "none")
        )
        is_dep = cx_type.kind == 26 or "type-parameter" in canon_spelling

        num_targs = lib.clang_Type_getNumTemplateArguments(cx_type)
        targs: list[str] = []
        if num_targs > 0:
            for i in range(num_targs):
                targ_t = lib.clang_Type_getTemplateArgumentAsType(cx_type, i)
                if targ_t.kind != 0:
                    targs.append(cx_str(lib.clang_getTypeSpelling(targ_t)))

        if stale:
            res_status = "stale"
        elif cx_type.kind in (0, 1) or is_dep:
            res_status = "unresolved"
        else:
            res_status = "resolved"

        key = f"{canon_spelling}|{cat}|{'_'.join(cv_quals)}|{ref_kind}"
        if key not in types_map:
            type_id = f"type-{len(types_map) + 1:04d}"
            types_map[key] = {
                "type_id": type_id,
                "canonical_spelling": canon_spelling,
                "type_category": cat,
                "cv_qualifiers": cv_quals,
                "reference_kind": ref_kind,
                "template_arguments": targs,
                "is_dependent": is_dep,
                "resolution_status": res_status,
            }
        return types_map[key]["type_id"]

    def cursor_key(cursor: CXCursor) -> tuple[str, int, int, str]:
        span = get_range_span(lib.clang_getCursorExtent(cursor))
        if span["file"] == backing_name:
            span["file"] = vname
        spelling = cx_str(lib.clang_getCursorSpelling(cursor))
        return (span["file"], span["start_byte"], span["end_byte"], spelling)

    def _visit(cursor: CXCursor, parent: CXCursor, client_data: Any) -> int:
        loc = lib.clang_getCursorLocation(cursor)
        if not lib.clang_Location_isFromMainFile(loc):
            return CXChildVisit_Continue

        kind_id = int(cursor.kind)
        kind_name = CURSOR_KINDS.get(kind_id, cx_str(lib.clang_getCursorKindSpelling(kind_id)))
        spelling = cx_str(lib.clang_getCursorSpelling(cursor))
        display = cx_str(lib.clang_getCursorDisplayName(cursor))
        span = get_range_span(lib.clang_getCursorExtent(cursor))
        if span["file"] == backing_name:
            span["file"] = vname

        # Inclusion directive dependency tracking
        if kind_id == 503:  # InclusionDirective
            dependencies.append(
                {
                    "kind": "include",
                    "target": spelling,
                    "source_span": span,
                    "resolution_status": "stale" if stale else "resolved",
                }
            )
            oop_relations.append(
                {
                    "edge_type": "include_dep",
                    "source": vname,
                    "target": spelling,
                    "source_span": span,
                }
            )
            return CXChildVisit_Continue

        if kind_id == 44 and class_stack:  # CXXBaseSpecifier
            base_type = cx_str(lib.clang_getTypeSpelling(lib.clang_getCursorType(cursor)))
            oop_relations.append(
                {
                    "edge_type": "inherits",
                    "source": class_stack[-1],
                    "target": base_type or spelling,
                    "source_span": span,
                }
            )

        if kind_id == 405 and method_stack:  # CXXOverrideAttr
            m_id, m_name = method_stack[-1]
            oop_relations.append(
                {
                    "edge_type": "overrides",
                    "source": m_id,
                    "target": m_name,
                    "source_span": span,
                }
            )

        current_scope = scope_stack[-1]
        pushed_class = False
        pushed_method = False

        if kind_id in DECL_KINDS:
            decl_id = f"decl-{len(declarations) + 1:04d}"
            ck = cursor_key(cursor)
            decl_key_to_id[ck] = decl_id
            cx_type = lib.clang_getCursorType(cursor)
            type_id = register_type(cx_type)
            is_def = bool(lib.clang_isCursorDefinition(cursor))
            vis = _visibility_name(int(lib.clang_getCXXAccessSpecifier(cursor)))
            is_virtual = bool(lib.clang_CXXMethod_isVirtual(cursor)) if kind_id == 21 else False
            is_pure = bool(lib.clang_CXXMethod_isPureVirtual(cursor)) if kind_id == 21 else False
            is_const_method = bool(lib.clang_CXXMethod_isConst(cursor)) if kind_id == 21 else False

            if stale:
                res_status = "stale"
            elif type_id is None and kind_id not in (22, 27):  # Namespace/TemplateTypeParam
                res_status = "partially_resolved"
            else:
                res_status = "resolved"

            # Build qualified name from scope stack + spelling
            qual = "::".join([s for s in scope_stack[1:] if not s.startswith("scope-stmt")] + ([spelling] if spelling else []))
            declarations.append(
                {
                    "id": decl_id,
                    "kind": kind_name,
                    "name": spelling,
                    "qualified_name": display or qual or spelling,
                    "source_span": span,
                    "scope_id": current_scope,
                    "type_id": type_id,
                    "visibility": vis,
                    "definition_status": "definition" if is_def else "declaration",
                    "resolution_status": res_status,
                    "language_specific_attributes": {
                        "is_template": kind_id in (30, 31),
                        "is_virtual": is_virtual,
                        "is_pure_virtual": is_pure,
                        "is_const_method": is_const_method,
                        "is_incomplete_at_boundary": is_truncated and span["end_byte"] >= cutoff_byte,
                    },
                }
            )
            scope_by_id[current_scope]["declared_symbols"].append(decl_id)

            if kind_id in (2, 4, 31):  # StructDecl, ClassDecl, ClassTemplate
                class_stack.append(decl_id)
                pushed_class = True
            elif kind_id == 21:  # CXXMethod
                method_stack.append((decl_id, spelling))
                pushed_method = True
                if is_pure and class_stack:
                    oop_relations.append(
                        {
                            "edge_type": "virtual_pure",
                            "source": decl_id,
                            "target": class_stack[-1],
                            "source_span": span,
                        }
                    )
            elif kind_id == 6 and class_stack:  # FieldDecl
                oop_relations.append(
                    {
                        "edge_type": "member_field",
                        "source": class_stack[-1],
                        "target": decl_id,
                        "source_span": span,
                    }
                )
                field_type_sp = cx_str(lib.clang_getTypeSpelling(cx_type))
                for wrapper in ("unique_ptr", "shared_ptr", "weak_ptr"):
                    if wrapper in field_type_sp:
                        oop_relations.append(
                            {
                                "edge_type": "ownership_wrapper",
                                "source": decl_id,
                                "target": wrapper,
                                "type_spelling": field_type_sp,
                                "source_span": span,
                            }
                        )
                        break

        elif kind_id in REF_KINDS:
            ref_target = lib.clang_getCursorReferenced(cursor)
            is_null_ref = bool(lib.clang_Cursor_isNull(ref_target))
            resolved_id = None
            if not is_null_ref:
                rk = cursor_key(ref_target)
                resolved_id = decl_key_to_id.get(rk)
                if resolved_id is None:
                    # Referenced target may be from a system/included header
                    ref_loc = lib.clang_getCursorLocation(ref_target)
                    if not lib.clang_Location_isFromMainFile(ref_loc):
                        resolved_id = f"external::{cx_str(lib.clang_getCursorDisplayName(ref_target)) or cx_str(lib.clang_getCursorSpelling(ref_target))}"

            if stale:
                ref_status = "stale"
            elif resolved_id is not None:
                ref_status = "resolved"
            else:
                ref_status = "unresolved"
                unknowns.append(
                    {
                        "fact": f"reference_target:{spelling or kind_name}",
                        "reason_unknown": "Unresolved reference in current prefix",
                        "dependencies": [vname],
                        "retry_condition": "Additional declarations or header context",
                        "confidence": 0.0,
                        "status": "unresolved",
                    }
                )

            references.append(
                {
                    "source_span": span,
                    "spelling": spelling or display,
                    "resolved_declaration_id": resolved_id,
                    "candidate_declaration_ids": [resolved_id] if resolved_id else [],
                    "resolution_status": ref_status,
                    "reference_kind": kind_name,
                }
            )

        # Recurse into children, pushing a scope if applicable
        entered_scope = False
        if kind_id in SCOPE_KINDS:
            new_scope_id = (
                f"scope-{len(scopes) + 1:04d}"
                if kind_id not in (202, 205, 206, 207, 208, 209, 224)
                else f"scope-stmt-{len(scopes) + 1:04d}"
            )
            scope_rec = {
                "scope_id": new_scope_id,
                "parent_scope_id": current_scope,
                "scope_kind": kind_name,
                "declared_symbols": [],
                "source_span": span,
                "visibility_status": "stale" if stale else ("partially_resolved" if is_truncated and span["end_byte"] >= cutoff_byte else "resolved"),
            }
            scopes.append(scope_rec)
            scope_by_id[new_scope_id] = scope_rec
            scope_stack.append(new_scope_id)
            entered_scope = True

        lib.clang_visitChildren(cursor, visitor_cb, None)

        if entered_scope:
            scope_stack.pop()
        if pushed_method:
            method_stack.pop()
        if pushed_class:
            class_stack.pop()
        return CXChildVisit_Continue

    visitor_cb = CXCursorVisitor(_visit)

    root = lib.clang_getTranslationUnitCursor(tu)
    lib.clang_visitChildren(root, visitor_cb, None)

    num_diags = int(lib.clang_getNumDiagnostics(tu))
    for i in range(num_diags):
        d = lib.clang_getDiagnostic(tu, i)
        try:
            sev = int(lib.clang_getDiagnosticSeverity(d))
            msg = cx_str(lib.clang_getDiagnosticSpelling(d))
            cat = cx_str(lib.clang_getDiagnosticCategoryText(d))
            loc = lib.clang_getDiagnosticLocation(d)
            dfile, dline, dcol, doff = get_location_info(loc)
            msg_lower = msg.lower()
            is_incomplete_artifact = bool(
                is_truncated
                and (
                    dline >= last_line
                    or any(marker in msg_lower for marker in INCOMPLETE_PREFIX_MARKERS)
                )
            )
            diag_status = (
                "stale"
                if stale
                else ("incomplete_prefix_artifact" if is_incomplete_artifact else "resolved")
            )
            diagnostics.append(
                {
                    "diagnostic_id": f"diag-{i + 1:04d}",
                    "severity": _severity_name(sev),
                    "category": cat or "general",
                    "message": msg,
                    "source_span": {
                        "file": vname if (not dfile or dfile == backing_name) else dfile,
                        "start_line": dline,
                        "start_column": dcol,
                        "start_byte": doff,
                        "end_line": dline,
                        "end_column": dcol,
                        "end_byte": doff,
                    },
                    "related_spans": [],
                    "compiler_id": "clang",
                    "compiler_version": clang_version,
                    "is_confirmed": not is_incomplete_artifact,
                    "is_incomplete_prefix_artifact": is_incomplete_artifact,
                    "status": diag_status,
                }
            )
            if is_incomplete_artifact:
                unknowns.append(
                    {
                        "fact": f"diagnostic:{msg}",
                        "reason_unknown": "Diagnostic may be caused by truncated prefix",
                        "dependencies": [vname],
                        "retry_condition": "Complete enclosing syntactic construct",
                        "confidence": 0.0,
                        "status": "incomplete_prefix_artifact",
                    }
                )
        finally:
            lib.clang_disposeDiagnostic(d)

    prefix_sha256 = hashlib.sha256(prefix_bytes).hexdigest()
    has_errors = any(d["severity"] in ("error", "fatal") and not d["is_incomplete_prefix_artifact"] for d in diagnostics)
    completeness = "stale" if stale else ("partial" if is_truncated else ("partial" if has_errors else "complete"))

    return {
        "source_revision": source_revision,
        "prefix_byte_end": cutoff_byte,
        "prefix_token_end": prefix_token_end,
        "analysis_timestamp": "experiment-controlled",
        "is_stale": stale,
        "analysis_completeness": completeness,
        "context": {
            "schema_version": "0.1",
            "language": "cpp",
            "language_version": "c++20",
            "toolchain": {
                "compiler": "clang",
                "compiler_version": clang_version,
                "target": "x86_64-pc-linux-gnu",
                "flags": flags,
            },
            "program_revision": source_revision,
            "analysis_stage": "partial_translation_unit" if is_truncated else "full_translation_unit",
            "source_regions": [
                {
                    "region_id": "prefix-0",
                    "file": vname,
                    "start_byte": 0,
                    "end_byte": cutoff_byte,
                }
            ],
            "declarations": declarations,
            "references": references,
            "scopes": scopes,
            "types": list(types_map.values()),
            "control_flow": [],
            "data_flow": [],
            "dependencies": dependencies,
            "oop_relations": oop_relations,
            "diagnostics": diagnostics,
            "unknowns": unknowns,
            "provenance": [
                {
                    "extractor": "cpp_context_extractor",
                    "prefix_sha256": prefix_sha256,
                    "boundary_mode": boundary_mode,
                    "boundary_value": boundary,
                }
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prefix-causal C++20 context extractor (libclang)"
    )
    parser.add_argument("source_file", help="Path to C++20 source file")
    parser.add_argument(
        "-t",
        "--boundary",
        type=int,
        required=True,
        help="Prefix boundary t (byte offset or token count)",
    )
    parser.add_argument(
        "--boundary-mode",
        choices=["bytes", "tokens"],
        default="bytes",
        help="Interpret boundary t as byte offset or token count (default: bytes)",
    )
    parser.add_argument("--revision", default="rev-0", help="Source revision label")
    parser.add_argument("--stale", action="store_true", help="Mark snapshot as stale")
    parser.add_argument(
        "--flag",
        action="append",
        default=[],
        help="Extra compiler flag passed to libclang (repeatable)",
    )
    parser.add_argument("-o", "--output", help="Write JSON output to file instead of stdout")

    args = parser.parse_args(argv)
    result = extract_prefix_context(
        source_path=args.source_file,
        boundary=args.boundary,
        boundary_mode=args.boundary_mode,
        source_revision=args.revision,
        extra_flags=args.flag,
        stale=args.stale,
    )
    rendered = json.dumps(result, indent=2, sort_keys=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
