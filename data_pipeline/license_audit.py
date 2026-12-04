"""License audit stage for permissive C++20 dataset ingestion."""

from __future__ import annotations

from dataclasses import dataclass

PERMISSIVE_LICENSES = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "Zlib",
        "ISC",
        "Unlicense",
        "0BSD",
        "CC0-1.0",
    }
)


@dataclass(frozen=True)
class LicenseAuditResult:
    allowed: bool
    license_id: str
    reason: str


def audit_license(license_id: str | None) -> LicenseAuditResult:
    if not license_id or not license_id.strip():
        return LicenseAuditResult(False, "unknown", "Missing license identifier")
    norm = license_id.strip()
    if norm in PERMISSIVE_LICENSES:
        return LicenseAuditResult(True, norm, "Permissive SPDX license approved")
    return LicenseAuditResult(False, norm, f"License {norm!r} is not in permissive allowlist")
