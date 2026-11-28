# DLPC754x Edge Blending Function (EBF) Python Samples

Demonstrates local-area gain modulation on a DLPC754x projector — the ability to
seamlessly black out regions of the projected image (e.g. where a person is
standing in front of the screen).

## Requirements

| Requirement | Notes |
|---|---|
| **Windows 10 / 11** | WinUSB driver is Windows-only; Linux/macOS are not supported |
| **Python 3.8 or newer** | Download from https://python.org |
| **DLPC754x EVM** | Connected to your PC over USB |
| **.NET runtime** | Usually already present on Windows; the bundled DLLs require it |

The two Python packages needed (`pythonnet`, `numpy`) are public and free. They are
**not** bundled — you must install them once (see below).

---

## One-Time Setup

Open **Command Prompt** (not PowerShell) in this folder, then run:

```
pip install -r requirements.txt
```

### Verify the installation (no hardware needed)

```
python check_env.py
```

Expected output ends with:
```
All checks passed — ready to run the sample scripts.
```

If you see errors, the output tells you exactly which command to run to fix them.


## Running the Sample Scripts

Make sure `check_env.py` passes first, then connect the EVM over USB.

| Script | What it does |
|---|---|
| `moving_black_stripe.py` | Animates a vertical black stripe sweeping left → right |
| `zero_left_half_gain.py` | Blacks out the left half of the projected image |
| `restore_full_gain.py` | Restores full (1.0) gain across the entire image |

```
python moving_black_stripe.py
python zero_left_half_gain.py
python restore_full_gain.py
```

Press **Ctrl+C** to stop `moving_black_stripe.py` early — it will restore full gain
before disconnecting.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'clr'` | `pip install "pythonnet>=3.0.0"` |
| `ModuleNotFoundError: No module named 'numpy'` | `pip install "numpy>=1.21.0"` |
| `ERROR: could not connect to a DLPC754x system over USB` | Check USB cable; confirm EVM is powered on |
| `System.IO.FileNotFoundException` (DLL load error) | Run scripts from the project root folder, not from inside a subfolder |
| Scripts work on instructor machine but fail on student machine | Run `python check_env.py` on the student machine and follow its instructions |

### Python 3.7 users

`pythonnet>=3.0.0` requires Python 3.8+. If you must use Python 3.7, edit
`requirements.txt` and replace:
```
pythonnet>=3.0.0
```
with:
```
pythonnet==2.5.2
```

