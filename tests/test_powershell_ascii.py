"""PowerShell scripts must stay ASCII-only.

Windows PowerShell 5.1 reads a BOM-less UTF-8 .ps1 as the legacy
ANSI code page.  Japanese text then turns into mojibake, the
mojibake can swallow a quote character, and the whole script dies
with a ParserError before running anything (seen on the real
machine 2026-12-24 in Start-EVA.ps1).  A UTF-8 BOM would also fix
the decoding, but it is invisible and easy to lose when a file is
edited or pushed through a tool that strips it, so the rule here
is the stronger one: no non-ASCII bytes in any .ps1/.psm1 at all.
Keep user-facing messages in plain English ASCII.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__"}


def _powershell_scripts():
    scripts = []
    for path in sorted(ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in (".ps1", ".psm1"):
            scripts.append(path)
    return scripts


def test_powershell_scripts_exist():
    # Guard against the scan silently covering nothing if the
    # layout moves.
    names = {path.name for path in _powershell_scripts()}
    assert {"Start-EVA.ps1", "Start-Glimmer.ps1", "LlamaServer.ps1",
            "Setup-Glimmer.ps1", "Start-Daily.ps1"} <= names


def test_powershell_scripts_are_ascii_only():
    offenders = []
    for path in _powershell_scripts():
        data = path.read_bytes()
        for offset, byte in enumerate(data):
            if byte > 127:
                line = data[:offset].count(b"\n") + 1
                offenders.append(
                    f"{path.relative_to(ROOT)}:{line} byte 0x{byte:02x} "
                    f"at offset {offset}")
                break
    assert not offenders, (
        "Non-ASCII bytes in PowerShell scripts break Windows "
        "PowerShell 5.1 parsing (BOM-less UTF-8 is read as ANSI). "
        "Rewrite the text in ASCII English: " + "; ".join(offenders))
