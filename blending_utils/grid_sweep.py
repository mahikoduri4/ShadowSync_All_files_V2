"""
Steps through a grid on the projected image, left to right,
then down to the next row.

Uses the blend map commands:
    WriteBlendMapControlPoints
    WriteBlendMapGainValues
    WriteApplyBlendMap

Save this file as:
    blending_utils/grid_sweep.py

Requires a compatible DLPC754x EVM connected over USB.
"""

import sys
import time
from pathlib import Path

import numpy as np


# ============================================================
# FILE PATHS
# ============================================================

# grid_sweep.py is already inside blending_utils.
BASE_DIR = Path(__file__).resolve().parent

dlls_path = BASE_DIR / "dlls"
libs_path = BASE_DIR / "libs"





# ============================================================
# GRID SETTINGS
# ============================================================

DEFAULT_PIXELS = 3840
DEFAULT_LINES = 2160

GRID_COLS = 8
GRID_ROWS = 4

CELL_GAIN = 0.0
STEP_DURATION_SEC = 0.5

ACCUMULATE = False
CHECKERBOARD_ONLY = False

# CELL_GAIN:
#   0.0 = minimum blend-map gain
#   0.5 = half gain
#   1.0 = full gain
#
# ACCUMULATE:
#   False = only one cell dimmed at a time
#   True  = previous cells stay dimmed
#
# CHECKERBOARD_ONLY:
#   False = visit every cell
#   True  = visit alternating cells

# Load DLLs for TI APIs and setup cmds
for folder in (dlls_path, libs_path):
    if not folder.is_dir():
        raise SystemExit(f"ERROR: Folder not found:\n{folder}")

    if str(folder) not in sys.path:
        sys.path.append(str(folder))


# ============================================================
# LOAD DLLs
# ============================================================

import clr

dll_names = (
    "DLPComposer.IO.dll",
    "DLPComposer.Commands.DLPC754x.dll",
    "DLPComposer.IO.Communications.dll",
    "DLPComposer.Registers.dll",
)

for dll_name in dll_names:
    dll_file = dlls_path / dll_name

    if not dll_file.is_file():
        raise SystemExit(f"ERROR: DLL not found:\n{dll_file}")

    clr.AddReference(str(dll_file))

    # ============================================================
# IMPORT TI BLENDING UTILITIES
# ============================================================

import usb_comms as usb
import blend_map_gen as map_gen
import blend_map_luts as luts

from dlpc754x import commands as cmds

# ============================================================
# READ DISPLAY RESOLUTION
# ============================================================

def get_display_resolution():

    summary, display_size = cmds.ReadDisplayImageSize()

    if summary.Successful:

        pixels = int(display_size.DisplayAreaPixelsPerLine)
        lines = int(display_size.DisplayAreaLinesPerFrame)

        if pixels > 0 and lines > 0:
            return pixels, lines

    print(
        "WARNING: Could not read a valid display resolution. "
        f"Using {DEFAULT_PIXELS} x {DEFAULT_LINES}."
    )

    return DEFAULT_PIXELS, DEFAULT_LINES


# ============================================================
# GET BLEND MAP CONTROL POINT POSITIONS
# ============================================================

def get_ctrl_point_positions(blend_map, A_H, L_V, lines):

    xs = np.array(
        [blend_map.HorzCtrPoints[c] for c in range(A_H)],
        dtype=float,
    )

    if hasattr(blend_map, "VertCtrPoints"):

        ys = np.array(
            [blend_map.VertCtrPoints[r] for r in range(L_V)],
            dtype=float,
        )

    else:

        print(
            "WARNING: Vertical control point positions unavailable. "
            "Assuming evenly spaced rows."
        )

        ys = np.linspace(
            0,
            lines,
            L_V,
            endpoint=False,
        )

    return xs, ys


# ============================================================
# SET ALL CONTROL POINTS TO FULL GAIN
# ============================================================

def set_full_gain(blend_map, L_V, A_H):

    blend_map.GainRED[:L_V, :A_H] = 1.0
    blend_map.GainGRN[:L_V, :A_H] = 1.0
    blend_map.GainBLU[:L_V, :A_H] = 1.0


# ============================================================
# SET GAIN FOR SELECTED GRID CELLS
# ============================================================

def set_cell_gain(
    blend_map,
    xs,
    ys,
    L_V,
    A_H,
    cells,
    cell_w,
    cell_h,
):

    # Start with the entire image at full gain.
    gain = np.ones((L_V, A_H), dtype=float)

    for row, col in cells:

        x_start = col * cell_w
        x_end = (col + 1) * cell_w

        y_start = row * cell_h
        y_end = (row + 1) * cell_h

        col_mask = (xs >= x_start) & (xs < x_end)
        row_mask = (ys >= y_start) & (ys < y_end)

        # Include any control points on the outer image boundary.
        if col == GRID_COLS - 1:
            col_mask = (xs >= x_start) & (xs <= x_end)

        if row == GRID_ROWS - 1:
            row_mask = (ys >= y_start) & (ys <= y_end)

        if not np.any(col_mask) or not np.any(row_mask):
            print(
                f"WARNING: No control points selected "
                f"for row {row}, col {col}."
            )

        gain[np.ix_(row_mask, col_mask)] = CELL_GAIN

    # Apply the same gain to red, green, and blue.
    blend_map.GainRED[:L_V, :A_H] = gain
    blend_map.GainGRN[:L_V, :A_H] = gain
    blend_map.GainBLU[:L_V, :A_H] = gain


# ============================================================
# WRITE BLEND MAP CONTROL POINTS
# ============================================================

def write_control_points(blend_map, blend_lut):

    success = luts.WriteBlendMapLUTs_Control_Points(
        blend_map,
        blend_lut,
        ApplyMap=False,
    )

    if not success:
        raise RuntimeError("Failed to write blend map control points.")


# ============================================================
# WRITE AND APPLY BLEND MAP GAINS
# ============================================================

def write_and_apply_gain(blend_map, blend_lut, L_V, A_H):

    success = luts.WriteBlendMapLUTs_Gain(
        blend_map,
        blend_lut,
        0,
        L_V - 1,
        0,
        A_H - 1,
        ApplyMap=True,
    )

    if not success:
        raise RuntimeError("Failed to write/apply blend map gains.")


# ============================================================
# RESTORE FULL GAIN
# ============================================================

def restore_full_gain(pixels, lines):

    print("Restoring full gain...")

    restore_map = map_gen.BlendMap_c("RestoreFullGain")
    restore_map.Initialize(pixels, lines)

    A_H, L_V, _, _ = map_gen.GetBlendMapConstants()

    set_full_gain(restore_map, L_V, A_H)

    restore_lut = luts.BlendMapLUT_c("RestoreFullGainLUT")

    write_control_points(restore_map, restore_lut)
    write_and_apply_gain(restore_map, restore_lut, L_V, A_H)

    print("Full gain restored.")


# ============================================================
# MAIN GRID SWEEP
# ============================================================

def main():


    if GRID_COLS <= 0 or GRID_ROWS <= 0:
        raise SystemExit("ERROR: Grid dimensions must be positive.")

    if not 0.0 <= CELL_GAIN <= 1.0:
        raise SystemExit("ERROR: CELL_GAIN must be between 0 and 1.")

    if STEP_DURATION_SEC < 0:
        raise SystemExit("ERROR: STEP_DURATION_SEC cannot be negative.")

    print("Connecting to projector...")

    if not usb.Connect_USB():
        raise SystemExit("ERROR: Could not connect over USB.")

    pixels = None
    lines = None

    try:

        # Read projector resolution.
        pixels, lines = get_display_resolution()

        print(f"Display resolution: {pixels} x {lines}")
        print(f"Grid: {GRID_COLS} columns x {GRID_ROWS} rows")

        # Initialize blend map.
        blend_map = map_gen.BlendMap_c("GridScan")
        blend_map.Initialize(pixels, lines)

        A_H, L_V, _, _ = map_gen.GetBlendMapConstants()

        blend_lut = luts.BlendMapLUT_c("GridScanLUT")

        # Control point positions do not change during the sweep.
        write_control_points(blend_map, blend_lut)

        xs, ys = get_ctrl_point_positions(
            blend_map,
            A_H,
            L_V,
            lines,
        )

        cell_w = pixels / GRID_COLS
        cell_h = lines / GRID_ROWS

        print(f"Nominal cell size: {cell_w:g} x {cell_h:g} pixels")

        # Build scan order: left to right, then next row.
        order = [
            (row, col)
            for row in range(GRID_ROWS)
            for col in range(GRID_COLS)
            if not CHECKERBOARD_ONLY or (row + col) % 2 == 0
        ]

        visited = []

        for i, (row, col) in enumerate(order, start=1):

            print(
                f"Cell {i}/{len(order)}: "
                f"row {row}, col {col}"
            )

            visited.append((row, col))

            if ACCUMULATE:
                active_cells = visited
            else:
                active_cells = [(row, col)]

            # Update the gain arrays.
            set_cell_gain(
                blend_map,
                xs,
                ys,
                L_V,
                A_H,
                active_cells,
                cell_w,
                cell_h,
            )

            # Send gains to the projector and apply the map.
            #This point blocks selected area on screen
            write_and_apply_gain(
                blend_map,
                blend_lut,
                L_V,
                A_H,
            )

            time.sleep(STEP_DURATION_SEC)

        print("Grid sweep complete.")

    except KeyboardInterrupt:

        print("\nGrid sweep stopped by user.")

    finally:

        # Attempt to disconnect even if restoring gain fails.
        try:

            if pixels is not None and lines is not None:
                restore_full_gain(pixels, lines)

        finally:

            usb.Disconnect_USB()
            print("USB disconnect attempted.")


if __name__ == "__main__":
    main()