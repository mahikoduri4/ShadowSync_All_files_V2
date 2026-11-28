"""
Sets the left half of the projected image to 0 gain (blacks it out) by writing a
blend map to a connected DLPC754x system, using the same commands the GUI's
"Apply" action uses: WriteBlendMapControlPoints, WriteBlendMapGainValues, and
WriteApplyBlendMap.

Requires a DLPC754x EVM connected to this PC over USB.
"""
import sys
from pathlib import Path
import time

# Add the blending_utils/dlls directory to sys.path for .NET assemblies
dlls_path = Path(__file__).parent / 'blending_utils' / 'dlls'
if str(dlls_path) not in sys.path:
    sys.path.append(str(dlls_path))

# Add the blending_utils/libs directory to sys.path so that we can import the modules directly
libs_path = Path(__file__).parent / 'blending_utils' / 'libs'
if str(libs_path) not in sys.path:
    sys.path.append(str(libs_path))

# Load the necessary .NET assemblies to avoid issues in dlpc754x.connection
import clr
dlls_dir = Path(__file__).parent / 'blending_utils' / 'dlls'
clr.AddReference(str((dlls_dir / 'DLPComposer.IO.dll').resolve()))
clr.AddReference(str((dlls_dir / 'DLPComposer.Commands.DLPC754x.dll').resolve()))
clr.AddReference(str((dlls_dir / 'DLPComposer.IO.Communications.dll').resolve()))
clr.AddReference(str((dlls_dir / 'DLPComposer.Registers.dll').resolve()))

import usb_comms as usb
import blend_map_gen as map_gen
import blend_map_luts as luts
from dlpc754x import commands as cmds

# Fallback resolution, only used if it can't be read from the connected system
DEFAULT_PIXELS = 3840
DEFAULT_LINES = 2160


def get_display_resolution():
    Summary, DisplayImageSize = cmds.ReadDisplayImageSize()
    if Summary.Successful:
        return DisplayImageSize.DisplayAreaPixelsPerLine, DisplayImageSize.DisplayAreaLinesPerFrame
    print('WARNING: could not read display resolution, using default {}x{}'.format(DEFAULT_PIXELS, DEFAULT_LINES))
    return DEFAULT_PIXELS, DEFAULT_LINES


def main():
    if not usb.Connect_USB():
        raise SystemExit('ERROR: could not connect to a DLPC754x system over USB.')

    try:
        Pixels, Lines = get_display_resolution()

        # Nominal blend map: evenly-spaced control points, gain = 1.0, offset = 0.0
        BlendMap = map_gen.BlendMap_c('ZeroLeftHalf')
        BlendMap.Initialize(Pixels, Lines)

        A_H, L_V, L_H, _ = map_gen.GetBlendMapConstants()

        # BlendMap_c.Initialize() places control point index L_H-1 exactly at the
        # horizontal midpoint, so columns 0..L_H-1 are the left half of the image.
        for row in range(L_V):
            for col in range(L_H):
                BlendMap.GainRED[row][col] = 0.0
                BlendMap.GainGRN[row][col] = 0.0
                BlendMap.GainBLU[row][col] = 0.0

        BlendMapLUT = luts.BlendMapLUT_c('ZeroLeftHalfLUT')

        # 1) Push the control point grid (calls cmds.WriteBlendMapControlPoints)
        if not luts.WriteBlendMapLUTs_Control_Points(BlendMap, BlendMapLUT, ApplyMap=False):
            raise SystemExit('ERROR: failed to write blend map control points.')

        # 2) Push the gain LUT and apply it in HW
        #    (calls cmds.WriteBlendMapGainValues per row/channel, then cmds.WriteApplyBlendMap)
        if not luts.WriteBlendMapLUTs_Gain(BlendMap, BlendMapLUT, 0, L_V - 1, 0, A_H - 1, ApplyMap=True):
            raise SystemExit('ERROR: failed to write/apply blend map gain values.')

        print('Left half of the image set to 0 gain and applied.')
    finally:
        usb.Disconnect_USB()


if __name__ == '__main__':
    main()
