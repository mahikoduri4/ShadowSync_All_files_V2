import cv2 as cv
import numpy as np
import json

def get_roi_coordinates(roi_binary):
    # Make sure the mask is grayscale and binary
    if roi_binary.ndim == 3:
        roi_binary = cv.cvtColor(roi_binary, cv.COLOR_BGR2GRAY)

    _, binary = cv.threshold(roi_binary, 127, 255, cv.THRESH_BINARY)

    # Find the outside boundary of each white region
    contours, _ = cv.findContours(
        binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No white ROI was found in the binary mask.")

    # Use the largest white region as the projected area
    contour = max(contours, key=cv.contourArea)

    # Bounding box in camera coordinates
    x, y, w, h = cv.boundingRect(contour)

    # Try to approximate the outline with four corners
    perimeter = cv.arcLength(contour, True)
    approx = cv.approxPolyDP(contour, 0.02 * perimeter, True)

    roi_coordinates = {
        "bounding_box": {
            "x_min": int(x),
            "y_min": int(y),
            "x_max": int(x + w - 1),
            "y_max": int(y + h - 1),
            "width": int(w),
            "height": int(h)
        },
        "contour": contour.reshape(-1, 2).tolist(),
        "corners": (
            approx.reshape(-1, 2).tolist()
            if len(approx) == 4 else None
        )
    }

    with open("roi_coordinates.json", "w") as f:
        json.dump(roi_coordinates, f, indent=4)

    return roi_coordinates