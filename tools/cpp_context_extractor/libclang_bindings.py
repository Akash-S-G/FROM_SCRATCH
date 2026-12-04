"""Minimal ctypes bindings to libclang-18 for prefix-causal C++20 AST/type/diagnostic extraction."""

from __future__ import annotations

import ctypes
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_uint,
    c_ulong,
    c_void_p,
)


def _load_libclang() -> ctypes.CDLL:
    for name in ("libclang-18.so.18", "libclang-17.so.17", "libclang.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("Could not load libclang (tried libclang-18.so.18, libclang-17.so.17, libclang.so)")


lib = _load_libclang()


class CXString(Structure):
    _fields_ = [("data", c_void_p), ("private_flags", c_uint)]


class CXUnsavedFile(Structure):
    _fields_ = [
        ("Filename", c_char_p),
        ("Contents", c_char_p),
        ("Length", c_ulong),
    ]


class CXSourceLocation(Structure):
    _fields_ = [("ptr_data", c_void_p * 2), ("int_data", c_uint)]


class CXSourceRange(Structure):
    _fields_ = [("ptr_data", c_void_p * 2), ("begin_int_data", c_uint), ("end_int_data", c_uint)]


class CXCursor(Structure):
    _fields_ = [("kind", c_int), ("xdata", c_int), ("data", c_void_p * 3)]


class CXType(Structure):
    _fields_ = [("kind", c_int), ("data", c_void_p * 2)]


class CXToken(Structure):
    _fields_ = [("int_data", c_uint * 4), ("ptr_data", c_void_p)]


# Cursor visitor callback: enum CXChildVisitResult (*)(CXCursor cursor, CXCursor parent, CXClientData client_data)
CXCursorVisitor = CFUNCTYPE(c_int, CXCursor, CXCursor, c_void_p)

# CXChildVisitResult
CXChildVisit_Break = 0
CXChildVisit_Continue = 1
CXChildVisit_Recurse = 2

# CXDiagnosticSeverity
CXDiagnostic_Ignored = 0
CXDiagnostic_Note = 1
CXDiagnostic_Warning = 2
CXDiagnostic_Error = 3
CXDiagnostic_Fatal = 4

# CXTranslationUnit_Flags
CXTranslationUnit_None = 0x0
CXTranslationUnit_DetailedPreprocessingRecord = 0x01
CXTranslationUnit_Incomplete = 0x02
CXTranslationUnit_PrecompiledPreamble = 0x04
CXTranslationUnit_CacheCompletionResults = 0x08
CXTranslationUnit_CreatePreambleOnFirstParse = 0x100
CXTranslationUnit_KeepGoing = 0x200

# CX_CXXAccessSpecifier
CX_CXXInvalidAccessSpecifier = 0
CX_CXXPublic = 1
CX_CXXProtected = 2
CX_CXXPrivate = 3

# Common CXCursorKind values (libclang stable C API)
CURSOR_KINDS = {
    1: "UnexposedDecl",
    2: "StructDecl",
    3: "UnionDecl",
    4: "ClassDecl",
    5: "EnumDecl",
    6: "FieldDecl",
    7: "EnumConstantDecl",
    8: "FunctionDecl",
    9: "VarDecl",
    10: "ParmDecl",
    20: "TypedefDecl",
    21: "CXXMethod",
    22: "Namespace",
    24: "Constructor",
    25: "Destructor",
    26: "ConversionFunction",
    27: "TemplateTypeParameter",
    28: "NonTypeTemplateParameter",
    29: "TemplateTemplateParameter",
    30: "FunctionTemplate",
    31: "ClassTemplate",
    33: "UsingDirective",
    34: "UsingDeclaration",
    36: "TypeAliasDecl",
    43: "TypeRef",
    44: "CXXBaseSpecifier",
    45: "TemplateRef",
    46: "NamespaceRef",
    47: "MemberRef",
    49: "OverloadedDeclRef",
    50: "VariableRef",
    100: "UnexposedExpr",
    101: "DeclRefExpr",
    102: "MemberRefExpr",
    103: "CallExpr",
    200: "UnexposedStmt",
    202: "CompoundStmt",
    205: "IfStmt",
    206: "SwitchStmt",
    207: "WhileStmt",
    208: "DoStmt",
    209: "ForStmt",
    224: "CXXForRangeStmt",
    500: "PreprocessingDirective",
    501: "MacroDefinition",
    502: "MacroExpansion",
    503: "InclusionDirective",
}

DECL_KINDS = {2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 36}
REF_KINDS = {43, 45, 46, 47, 49, 50, 101, 102, 103}
SCOPE_KINDS = {2, 3, 4, 5, 8, 21, 22, 24, 25, 30, 31, 202, 205, 206, 207, 208, 209, 224}

# CXTypeKind subset
TYPE_CATEGORIES = {
    0: "invalid",
    1: "unexposed",
    2: "void",
    3: "bool",
    4: "char_u",
    5: "uchar",
    6: "char16",
    7: "char32",
    8: "ushort",
    9: "uint",
    10: "ulong",
    11: "ulonglong",
    12: "uint128",
    13: "char_s",
    14: "schar",
    15: "wchar",
    16: "short",
    17: "int",
    18: "long",
    19: "longlong",
    20: "int128",
    21: "float",
    22: "double",
    23: "longdouble",
    24: "nullptr",
    26: "dependent",
    101: "pointer",
    102: "block_pointer",
    103: "lvalue_reference",
    104: "rvalue_reference",
    105: "record",
    106: "enum",
    107: "typedef",
    111: "function_proto",
    112: "constant_array",
    114: "incomplete_array",
    118: "auto",
    119: "elaborated",
}

# Function prototypes
lib.clang_getClangVersion.restype = CXString
lib.clang_getCString.argtypes = [CXString]
lib.clang_getCString.restype = c_char_p
lib.clang_disposeString.argtypes = [CXString]

lib.clang_createIndex.argtypes = [c_int, c_int]
lib.clang_createIndex.restype = c_void_p
lib.clang_disposeIndex.argtypes = [c_void_p]

lib.clang_parseTranslationUnit.argtypes = [
    c_void_p,
    c_char_p,
    POINTER(c_char_p),
    c_int,
    POINTER(CXUnsavedFile),
    c_uint,
    c_uint,
]
lib.clang_parseTranslationUnit.restype = c_void_p
lib.clang_disposeTranslationUnit.argtypes = [c_void_p]
lib.clang_defaultReparseOptions.argtypes = [c_void_p]
lib.clang_defaultReparseOptions.restype = c_uint
lib.clang_reparseTranslationUnit.argtypes = [
    c_void_p,
    c_uint,
    POINTER(CXUnsavedFile),
    c_uint,
]
lib.clang_reparseTranslationUnit.restype = c_int

lib.clang_getTranslationUnitCursor.argtypes = [c_void_p]
lib.clang_getTranslationUnitCursor.restype = CXCursor

lib.clang_visitChildren.argtypes = [CXCursor, CXCursorVisitor, c_void_p]
lib.clang_visitChildren.restype = c_uint

lib.clang_getCursorSpelling.argtypes = [CXCursor]
lib.clang_getCursorSpelling.restype = CXString
lib.clang_getCursorDisplayName.argtypes = [CXCursor]
lib.clang_getCursorDisplayName.restype = CXString
lib.clang_getCursorKindSpelling.argtypes = [c_int]
lib.clang_getCursorKindSpelling.restype = CXString

lib.clang_getCursorExtent.argtypes = [CXCursor]
lib.clang_getCursorExtent.restype = CXSourceRange
lib.clang_getCursorLocation.argtypes = [CXCursor]
lib.clang_getCursorLocation.restype = CXSourceLocation

lib.clang_getRangeStart.argtypes = [CXSourceRange]
lib.clang_getRangeStart.restype = CXSourceLocation
lib.clang_getRangeEnd.argtypes = [CXSourceRange]
lib.clang_getRangeEnd.restype = CXSourceLocation

lib.clang_getSpellingLocation.argtypes = [
    CXSourceLocation,
    POINTER(c_void_p),
    POINTER(c_uint),
    POINTER(c_uint),
    POINTER(c_uint),
]
lib.clang_getFileName.argtypes = [c_void_p]
lib.clang_getFileName.restype = CXString

lib.clang_Location_isFromMainFile.argtypes = [CXSourceLocation]
lib.clang_Location_isFromMainFile.restype = c_int

lib.clang_getCursorType.argtypes = [CXCursor]
lib.clang_getCursorType.restype = CXType
lib.clang_getCanonicalType.argtypes = [CXType]
lib.clang_getCanonicalType.restype = CXType
lib.clang_getTypeSpelling.argtypes = [CXType]
lib.clang_getTypeSpelling.restype = CXString
lib.clang_isConstQualifiedType.argtypes = [CXType]
lib.clang_isConstQualifiedType.restype = c_uint
lib.clang_isVolatileQualifiedType.argtypes = [CXType]
lib.clang_isVolatileQualifiedType.restype = c_uint
lib.clang_Type_getNumTemplateArguments.argtypes = [CXType]
lib.clang_Type_getNumTemplateArguments.restype = c_int
lib.clang_Type_getTemplateArgumentAsType.argtypes = [CXType, c_uint]
lib.clang_Type_getTemplateArgumentAsType.restype = CXType

lib.clang_getCursorReferenced.argtypes = [CXCursor]
lib.clang_getCursorReferenced.restype = CXCursor
lib.clang_Cursor_isNull.argtypes = [CXCursor]
lib.clang_Cursor_isNull.restype = c_int
lib.clang_equalCursors.argtypes = [CXCursor, CXCursor]
lib.clang_equalCursors.restype = c_uint
lib.clang_isCursorDefinition.argtypes = [CXCursor]
lib.clang_isCursorDefinition.restype = c_uint
lib.clang_getCXXAccessSpecifier.argtypes = [CXCursor]
lib.clang_getCXXAccessSpecifier.restype = c_int
lib.clang_CXXMethod_isPureVirtual.argtypes = [CXCursor]
lib.clang_CXXMethod_isPureVirtual.restype = c_uint
lib.clang_CXXMethod_isVirtual.argtypes = [CXCursor]
lib.clang_CXXMethod_isVirtual.restype = c_uint
lib.clang_CXXMethod_isConst.argtypes = [CXCursor]
lib.clang_CXXMethod_isConst.restype = c_uint

lib.clang_getNumDiagnostics.argtypes = [c_void_p]
lib.clang_getNumDiagnostics.restype = c_uint
lib.clang_getDiagnostic.argtypes = [c_void_p, c_uint]
lib.clang_getDiagnostic.restype = c_void_p
lib.clang_disposeDiagnostic.argtypes = [c_void_p]
lib.clang_getDiagnosticSeverity.argtypes = [c_void_p]
lib.clang_getDiagnosticSeverity.restype = c_int
lib.clang_getDiagnosticSpelling.argtypes = [c_void_p]
lib.clang_getDiagnosticSpelling.restype = CXString
lib.clang_getDiagnosticCategoryText.argtypes = [c_void_p]
lib.clang_getDiagnosticCategoryText.restype = CXString
lib.clang_getDiagnosticLocation.argtypes = [c_void_p]
lib.clang_getDiagnosticLocation.restype = CXSourceLocation

lib.clang_getFile.argtypes = [c_void_p, c_char_p]
lib.clang_getFile.restype = c_void_p
lib.clang_getLocationForOffset.argtypes = [c_void_p, c_void_p, c_uint]
lib.clang_getLocationForOffset.restype = CXSourceLocation
lib.clang_getRange.argtypes = [CXSourceLocation, CXSourceLocation]
lib.clang_getRange.restype = CXSourceRange
lib.clang_tokenize.argtypes = [c_void_p, CXSourceRange, POINTER(POINTER(CXToken)), POINTER(c_uint)]
lib.clang_disposeTokens.argtypes = [c_void_p, POINTER(CXToken), c_uint]
lib.clang_getTokenExtent.argtypes = [c_void_p, CXToken]
lib.clang_getTokenExtent.restype = CXSourceRange


def cx_str(s: CXString) -> str:
    raw = lib.clang_getCString(s)
    text = raw.decode("utf-8", errors="replace") if raw else ""
    lib.clang_disposeString(s)
    return text


def get_location_info(loc: CXSourceLocation) -> tuple[str, int, int, int]:
    cx_file = c_void_p()
    line = c_uint()
    col = c_uint()
    offset = c_uint()
    lib.clang_getSpellingLocation(loc, byref(cx_file), byref(line), byref(col), byref(offset))
    filename = cx_str(lib.clang_getFileName(cx_file)) if cx_file.value else ""
    return filename, int(line.value), int(col.value), int(offset.value)


def get_range_span(rng: CXSourceRange) -> dict:
    start_file, start_line, start_col, start_off = get_location_info(lib.clang_getRangeStart(rng))
    _, end_line, end_col, end_off = get_location_info(lib.clang_getRangeEnd(rng))
    return {
        "file": start_file,
        "start_line": start_line,
        "start_column": start_col,
        "start_byte": start_off,
        "end_line": end_line,
        "end_column": end_col,
        "end_byte": end_off,
    }
