"""
check_env.py — Pre-flight check for DLPC754x EBF Samples
=========================================================
Run this script BEFORE running any sample script to confirm that all
required packages are installed and the bundled DLLs can be loaded.

No hardware connection is required.

Usage:
    python check_env.py
"""
import sys
import pathlib

ROOT = pathlib.Path(__file__).parent
DLLS_DIR = ROOT / 'blending_utils' / 'dlls'

errors = []

# ── Python version ──────────────────────────────────────────────────────────
print(f'Python {sys.version}')
if sys.version_info < (3, 8):
    print('  WARNING: Python 3.8+ is recommended.')
    print('           If you are on Python 3.7, install pythonnet==2.5.2 instead of pythonnet>=3.0.0')
else:
    print('  Python version ... OK')

# ── numpy ────────────────────────────────────────────────────────────────────
try:
    import numpy as np
    print(f'  numpy {np.__version__} ... OK')
except ImportError:
    msg = 'numpy not found — run:  pip install "numpy>=1.21.0"'
    print(f'  ERROR: {msg}')
    errors.append(msg)

# ── pythonnet (clr) ──────────────────────────────────────────────────────────
try:
    import clr  # noqa: F401  (pythonnet)
    print('  pythonnet (clr) ... OK')
except ImportError:
    msg = 'pythonnet not found — run:  pip install "pythonnet>=3.0.0"'
    print(f'  ERROR: {msg}')
    errors.append(msg)
    clr = None

# ── Bundled DLLs ─────────────────────────────────────────────────────────────
if clr is not None:
    key_dlls = [
        'DLPComposer.IO.dll',
        'DLPComposer.Commands.DLPC754x.dll',
        'DLPComposer.IO.Communications.dll',
        'DLPComposer.Registers.dll',
    ]
    for dll_name in key_dlls:
        dll_path = (DLLS_DIR / dll_name).resolve()
        if not dll_path.exists():
            msg = f'{dll_name} not found at expected path: {dll_path}'
            print(f'  ERROR: {msg}')
            errors.append(msg)
            continue
        try:
            clr.AddReference(str(dll_path))
            print(f'  {dll_name} ... loaded OK')
        except Exception as exc:
            msg = f'Failed to load {dll_name}: {exc}'
            print(f'  ERROR: {msg}')
            errors.append(msg)

# ── Summary ──────────────────────────────────────────────────────────────────
print()
if errors:
    print(f'FAILED — {len(errors)} issue(s) found:')
    for e in errors:
        print(f'  • {e}')
    sys.exit(1)
else:
    print('All checks passed — ready to run the sample scripts.')
