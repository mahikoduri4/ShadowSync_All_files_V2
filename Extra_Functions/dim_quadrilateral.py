import cv2 as cv
import numpy as np

import moving_black_stripe as dlp


def dim_quadrilateral(BlendMap, BlendMapLUT, corners, gain=0.0):
    """
    Dim a quadrilateral on the connected projector.

    corners: four (x, y) projector-image coordinates, ordered
             TL, TR, BR, BL around a convex quadrilateral.
    gain:    0.0 requests black; 1.0 requests unchanged gain.

    Replaces the current blend-map gains: outside the quad is 1.0.
    """

    if not np.isfinite(gain) or not 0.0 <= gain <= 1.0:
        raise ValueError("gain must be between 0.0 and 1.0")

    points = np.asarray(corners, dtype=np.float32)

    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Provide four finite (x, y) corners")

    contour = points.reshape(-1, 1, 2)

    if not cv.isContourConvex(contour) or cv.contourArea(contour) == 0:
        raise ValueError("Corners must form a convex quadrilateral in perimeter order")

    A_H, L_V, _, _ = dlp.map_gen.GetBlendMapConstants()

    # Use the actual initialized control-point locations, not an
    # assumed uniform division of the projector resolution.
    xs = np.asarray(BlendMap.HorzCtrPoints, dtype=float).reshape(-1)

    if not hasattr(BlendMap, "VertCtrPoints"):
        raise RuntimeError(
            "BlendMap has no VertCtrPoints attribute. "
            "Check the vertical control-point name in blend_map_gen.py."
        )

    ys = np.asarray(BlendMap.VertCtrPoints, dtype=float).reshape(-1)

    if len(xs) < A_H or len(ys) < L_V:
        raise RuntimeError("Unexpected blend-map control-point dimensions")

    gains = np.ones((L_V, A_H), dtype=float)
    selected = 0

    for row in range(L_V):
        for col in range(A_H):
            location = (float(xs[col]), float(ys[row]))

            if cv.pointPolygonTest(contour, location, False) >= 0:
                gains[row, col] = gain
                selected += 1

    if selected == 0:
        raise RuntimeError(
            "No blend-map control points fall inside this quadrilateral. "
            "The requested region may be too small for the EBF grid."
        )

    BlendMap.GainRED[:L_V, :A_H] = gains
    BlendMap.GainGRN[:L_V, :A_H] = gains
    BlendMap.GainBLU[:L_V, :A_H] = gains

    if not dlp.luts.WriteBlendMapLUTs_Gain(
        BlendMap,
        BlendMapLUT,
        0, L_V - 1,
        0, A_H - 1,
        ApplyMap=True
    ):
        raise RuntimeError("Failed to write/apply projector gains")

    print(f"Applied gain {gain} at {selected} blend-map control points")


def main():
    # EDIT THESE FOUR PROJECTOR COORDINATES.
    corners = [
        (800, 400),       # TL
        (1800, 500),      # TR
        (1700, 1400),     # BR
        (700, 1300)       # BL
    ]

    if not dlp.usb.Connect_USB():
        raise RuntimeError("Could not connect to the DLP controller over USB")

    pixels = None
    lines = None
    map_may_have_changed = False

    try:
        pixels, lines = dlp.get_display_resolution()
        print(f"Projector image: {pixels} x {lines}")

        points = np.asarray(corners, dtype=float)

        if (
            np.any(points[:, 0] < 0)
            or np.any(points[:, 0] > pixels - 1)
            or np.any(points[:, 1] < 0)
            or np.any(points[:, 1] > lines - 1)
        ):
            raise ValueError("A corner is outside the projector image")

        BlendMap = dlp.map_gen.BlendMap_c("Quadrilateral")
        BlendMap.Initialize(pixels, lines)

        BlendMapLUT = dlp.luts.BlendMapLUT_c("QuadrilateralLUT")

        map_may_have_changed = True

        if not dlp.luts.WriteBlendMapLUTs_Control_Points(
            BlendMap, BlendMapLUT, ApplyMap=False
        ):
            raise RuntimeError("Failed to write blend-map control points")

        dim_quadrilateral(
            BlendMap,
            BlendMapLUT,
            corners,
            gain=0.0
        )

        input("\nCheck the PROJECTED image. Press Enter to restore full gain...")

    finally:
        try:
            if map_may_have_changed:
                dlp.restore_full_gain(pixels, lines)
                print("Full gain restored")
        finally:
            dlp.usb.Disconnect_USB()


if __name__ == "__main__":
    main()