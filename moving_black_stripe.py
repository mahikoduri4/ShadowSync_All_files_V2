"""
Configures a vertical stripe of 0 gain at intervals on the screen from left to right
using these commands: WriteBlendMapControlPoints, WriteBlendMapGainValues, and
WriteApplyBlendMap.

Requires a DLPC754x EVM connected to this PC over USB.
"""
import sys
from pathlib import Path
import time
import numpy as np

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

# Stripe behavior
STRIPE_WIDTH_FRACTION = 0.25   # stripe width, as a fraction of screen width
STEP_FRACTION = 0.125          # how far the stripe moves right each iteration
STEP_DURATION_SEC = 0          # how long the stripe holds at each position


def get_display_resolution():
    Summary, DisplayImageSize = cmds.ReadDisplayImageSize()
    if Summary.Successful:
        return DisplayImageSize.DisplayAreaPixelsPerLine, DisplayImageSize.DisplayAreaLinesPerFrame
    print('WARNING: could not read display resolution, using default {}x{}'.format(DEFAULT_PIXELS, DEFAULT_LINES))
    return DEFAULT_PIXELS, DEFAULT_LINES


def set_stripe_gain(BlendMap, L_V, A_H, stripe_start_px, stripe_end_px):
    """Resets BlendMap to full gain, then zeroes gain for every control point
    column that falls inside [stripe_start_px, stripe_end_px).

    Uses numpy broadcasting instead of nested Python loops for speed.
    """
    # Build a 1-D mask across columns: True where the control point is in the stripe
    in_stripe = np.array(
        [stripe_start_px <= BlendMap.HorzCtrPoints[col] < stripe_end_px
         for col in range(A_H)], dtype=float)   # shape (A_H,)
    gain_row = 1.0 - in_stripe                   # 0.0 inside stripe, 1.0 outside
    # Broadcast across all rows at once (shape L_V × A_H)
    BlendMap.GainRED[:L_V, :A_H] = gain_row
    BlendMap.GainGRN[:L_V, :A_H] = gain_row
    BlendMap.GainBLU[:L_V, :A_H] = gain_row


def restore_full_gain(Pixels, Lines):
    """Restore full gain by creating a blend map with all gains set to 1.0."""
    BlendMap = map_gen.BlendMap_c('RestoreFullGain')
    BlendMap.Initialize(Pixels, Lines)
    A_H, L_V, L_H, _ = map_gen.GetBlendMapConstants()
    # Broadcast scalar assignment — equivalent to the nested loop but faster
    BlendMap.GainRED[:L_V, :A_H] = 1.0
    BlendMap.GainGRN[:L_V, :A_H] = 1.0
    BlendMap.GainBLU[:L_V, :A_H] = 1.0

    # Create BlendMapLUT and write everything
    BlendMapLUT = luts.BlendMapLUT_c('RestoreFullGainLUT')

    # Write control points
    if not luts.WriteBlendMapLUTs_Control_Points(BlendMap, BlendMapLUT, ApplyMap=False):
        raise SystemExit('ERROR: failed to write blend map control points.')

    # Write gain values for full map and apply
    if not luts.WriteBlendMapLUTs_Gain(BlendMap, BlendMapLUT, 0, L_V - 1, 0, A_H - 1, ApplyMap=True):
        raise SystemExit('ERROR: failed to write/apply blend map gain values.')


def main():
    if not usb.Connect_USB():
        raise SystemExit('ERROR: could not connect to a DLPC754x system over USB.')

    try:
        Pixels, Lines = get_display_resolution()

        # Nominal blend map: evenly-spaced control points, gain = 1.0, offset = 0.0
        BlendMap = map_gen.BlendMap_c('MovingStripe')
        BlendMap.Initialize(Pixels, Lines)

        A_H, L_V, L_H, _ = map_gen.GetBlendMapConstants()

        # Control point grid is static for the whole sweep; write it once.
        BlendMapLUT = luts.BlendMapLUT_c('MovingStripeLUT')
        if not luts.WriteBlendMapLUTs_Control_Points(BlendMap, BlendMapLUT, ApplyMap=False):
            raise SystemExit('ERROR: failed to write blend map control points.')

        # Build the list of stripe start fractions: 0, 0.125, 0.25, ... up to the
        # point where the stripe's right edge reaches the right edge of the screen.
        num_steps = round((1.0 - STRIPE_WIDTH_FRACTION) / STEP_FRACTION) + 1

        for step in range(num_steps):
            frac_start = step * STEP_FRACTION
            frac_end = frac_start + STRIPE_WIDTH_FRACTION
            stripe_start_px = frac_start * Pixels
            stripe_end_px = frac_end * Pixels

            print('Step {}/{}: stripe at {:.1f}% - {:.1f}%'.format(
                step + 1, num_steps, frac_start * 100, frac_end * 100))

            set_stripe_gain(BlendMap, L_V, A_H, stripe_start_px, stripe_end_px)

            # Write gain LUT and apply it in HW
            # (calls cmds.WriteBlendMapGainValues per row/channel, then cmds.WriteApplyBlendMap)
            if not luts.WriteBlendMapLUTs_Gain(BlendMap, BlendMapLUT, 0, L_V - 1, 0, A_H - 1, ApplyMap=True):
                raise SystemExit('ERROR: failed to write/apply blend map gain values.')

            time.sleep(STEP_DURATION_SEC)

        print('Sweep complete, restoring full gain...')
    finally:
        # Always restore full gain before disconnecting, even on error/Ctrl+C.
        restore_full_gain(Pixels, Lines)
        usb.Disconnect_USB()


if __name__ == '__main__':
    main()