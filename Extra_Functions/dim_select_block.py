"""Block one selected 8x8 image region using the existing DLPC754x EBF helpers.

Select BLOCK_ROW and BLOCK_COL (1..8). EBF interpolates control points,
so the result is an approximate region, not a pixel-exact hard-edged square.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
for relative in ('blending_utils/dlls', 'blending_utils/libs'):
    sys.path.append(str(ROOT / relative))

import clr
for name in ('DLPComposer.IO.dll', 'DLPComposer.Commands.DLPC754x.dll',
             'DLPComposer.IO.Communications.dll', 'DLPComposer.Registers.dll'):
    clr.AddReference(str((ROOT / 'blending_utils/dlls' / name).resolve()))

import usb_comms as usb
import blend_map_gen as map_gen
import blend_map_luts as luts
from dlpc754x import commands as cmds

BLOCK_ROW = 3       # 1 = top, 8 = bottom
BLOCK_COL = 5       # 1 = left, 8 = right
DIM_GAIN = 0.0      # 0 = black, 1 = full brightness
DEFAULT_PIXELS = 3840
DEFAULT_LINES = 2160


def set_all_gains(blend_map, nrows, ncols, value):
    for channel in (blend_map.GainRED, blend_map.GainGRN, blend_map.GainBLU):
        channel[:nrows, :ncols] = value


def write_gains(blend_map, lut, nrows, ncols):
    if not luts.WriteBlendMapLUTs_Gain(
            blend_map, lut, 0, nrows - 1, 0, ncols - 1, ApplyMap=True):
        raise RuntimeError('Could not write/apply EBF gains')


def main():
    if not (1 <= BLOCK_ROW <= 8 and 1 <= BLOCK_COL <= 8):
        raise ValueError('BLOCK_ROW and BLOCK_COL must each be 1..8')
    if not (0 <= DIM_GAIN <= 1):
        raise ValueError('DIM_GAIN must be between 0 and 1')
    if not usb.Connect_USB():
        raise RuntimeError('Could not connect to DLPC754x over USB')

    blend_map = None
    lut = None
    nrows = ncols = None
    try:
        summary, display = cmds.ReadDisplayImageSize()
        if summary.Successful:
            pixels = display.DisplayAreaPixelsPerLine
            lines = display.DisplayAreaLinesPerFrame
        else:
            pixels, lines = DEFAULT_PIXELS, DEFAULT_LINES
            print('WARNING: Using fallback resolution')

        blend_map = map_gen.BlendMap_c('SelectedSquare')
        blend_map.Initialize(pixels, lines)
        ncols, nrows, _, _ = map_gen.GetBlendMapConstants()
        lut = luts.BlendMapLUT_c('SelectedSquareLUT')
        if not luts.WriteBlendMapLUTs_Control_Points(blend_map, lut, ApplyMap=False):
            raise RuntimeError('Could not write control points')

        # Select control points by their actual pixel coordinates.
        x0 = (BLOCK_COL - 1) * pixels / 8
        x1 = BLOCK_COL * pixels / 8
        y0 = (BLOCK_ROW - 1) * lines / 8
        y1 = BLOCK_ROW * lines / 8
        xs = np.asarray(blend_map.HorzCtrPoints[:ncols], dtype=float)
        ys = np.asarray(blend_map.VertCtrPoints[:nrows], dtype=float)
        selected_cols = (xs >= x0) & ((xs < x1) if BLOCK_COL < 8 else (xs <= x1))
        selected_rows = (ys >= y0) & ((ys < y1) if BLOCK_ROW < 8 else (ys <= y1))
        if not selected_cols.any() or not selected_rows.any():
            raise RuntimeError('No control points fall inside selected region')

        set_all_gains(blend_map, nrows, ncols, 1.0)
        region = np.outer(selected_rows, selected_cols)
        for channel in (blend_map.GainRED, blend_map.GainGRN, blend_map.GainBLU):
            channel[:nrows, :ncols][region] = DIM_GAIN
        write_gains(blend_map, lut, nrows, ncols)
        print(f'Blocking row {BLOCK_ROW}, column {BLOCK_COL}; '
              f'control points: {selected_rows.sum()} x {selected_cols.sum()}')
        input('Press Enter to restore full gain and disconnect...')
    finally:
        try:
            if blend_map is not None and lut is not None and nrows is not None:
                set_all_gains(blend_map, nrows, ncols, 1.0)
                write_gains(blend_map, lut, nrows, ncols)
                print('Full gain restored.')
        finally:
            usb.Disconnect_USB()


if __name__ == '__main__':
    main()
