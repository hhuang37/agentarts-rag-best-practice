"""Build the deterministic FunctionGraph HTTP function zip for the frontend PoC.

The package contains exactly three files at the zip root:
  bootstrap  (Unix mode 0o755)
  server.py  (Unix mode 0o644)
  index.html (Unix mode 0o644)

All files are stored as pure LF UTF-8 without BOM. Timestamps are fixed so
repeated builds produce byte-identical archives. No secrets, probes, or project
files are ever included.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "dist" / "agentarts-rag-frontend-poc.zip"
FIXED_DATE_TIME = (2024, 1, 1, 0, 0, 0)
PACKAGE_FILES: tuple[tuple[str, int], ...] = (
    ("bootstrap", 0o755),
    ("server.py", 0o644),
    ("index.html", 0o644),
)
MAX_ZIP_BYTES = 200 * 1024
FORBIDDEN_NAME_PARTS = (".env", "credentials", "api-key", "apikey", "secret", "fg_probe")


def _read_package_file(name: str, source_dir: Path) -> bytes:
    path = source_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Required package file missing: {path}")
    data = path.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{name} must not start with a UTF-8 BOM")
    if b"\r" in data:
        raise ValueError(f"{name} must use pure LF line endings (found CR)")
    return data


def build_zip(output_path: Path | None = None, source_dir: Path | None = None) -> dict[str, object]:
    """Build and self-check the FunctionGraph zip; return build metadata."""
    out_path = Path(output_path) if output_path is not None else DEFAULT_OUTPUT
    src_dir = Path(source_dir) if source_dir is not None else BASE_DIR
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[str, bytes, int]] = []
    for name, mode in PACKAGE_FILES:
        entries.append((name, _read_package_file(name, src_dir), mode))

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, data, mode in entries:
            info = zipfile.ZipInfo(filename=name, date_time=FIXED_DATE_TIME)
            info.create_system = 3  # Unix, so external_attr permission bits are honored
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = mode << 16
            zf.writestr(info, data)

    verify = verify_zip(out_path)
    size_bytes = out_path.stat().st_size
    if size_bytes > MAX_ZIP_BYTES:
        raise ValueError(f"Zip is unexpectedly large: {size_bytes} bytes > {MAX_ZIP_BYTES}")
    return {
        "path": str(out_path),
        "size_bytes": size_bytes,
        "files": [name for name, _mode in PACKAGE_FILES],
        "verify": verify,
    }


def verify_zip(zip_path: Path | None = None) -> dict[str, object]:
    """Self-check zip contents, Unix modes, LF/no-BOM encoding, and secret isolation."""
    path = Path(zip_path) if zip_path is not None else DEFAULT_OUTPUT
    if not path.is_file():
        raise FileNotFoundError(f"Zip not found: {path}")
    expected_names = [name for name, _mode in PACKAGE_FILES]
    expected_modes = dict(PACKAGE_FILES)
    modes: dict[str, str] = {}

    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        if names != expected_names:
            raise ValueError(f"Zip entries must be exactly {expected_names}, got {names}")
        for info in zf.infolist():
            if info.is_dir():
                raise ValueError(f"Unexpected directory entry in zip: {info.filename}")
            lower_name = info.filename.lower()
            for forbidden in FORBIDDEN_NAME_PARTS:
                if forbidden in lower_name:
                    raise ValueError(f"Forbidden file packed in zip: {info.filename}")
            actual_mode = (info.external_attr >> 16) & 0o777
            wanted_mode = expected_modes[info.filename]
            if actual_mode != wanted_mode:
                raise ValueError(
                    f"{info.filename} mode {oct(actual_mode)} != expected {oct(wanted_mode)}"
                )
            modes[info.filename] = oct(actual_mode)
            data = zf.read(info.filename)
            if data.startswith(b"\xef\xbb\xbf"):
                raise ValueError(f"{info.filename} starts with a UTF-8 BOM")
            if b"\r" in data:
                raise ValueError(f"{info.filename} contains CR bytes (must be pure LF)")
            if info.filename == "bootstrap" and b"server.py" not in data:
                raise ValueError("bootstrap does not reference server.py")

    size_bytes = path.stat().st_size
    if size_bytes > MAX_ZIP_BYTES:
        raise ValueError(f"Zip is unexpectedly large: {size_bytes} bytes > {MAX_ZIP_BYTES}")
    return {"names": expected_names, "modes": modes, "size_bytes": size_bytes}


def main() -> int:
    try:
        result = build_zip()
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"build_fg_zip: failed: {exc}\n")
        return 1
    verify = result["verify"]
    assert isinstance(verify, dict)
    print(f"Built {result['path']}")
    print(f"Size: {result['size_bytes']} bytes ({result['size_bytes'] / 1024:.1f} KiB)")
    for name in verify["names"]:
        print(f"  {name}: {verify['modes'][name]}, LF-only, no BOM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
