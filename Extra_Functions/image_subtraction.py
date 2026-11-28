import cv2 as cv
import numpy as np
from pathlib import Path


folder = Path(__file__).resolve().parent / "pictures"

ROI_THRESHOLD = 25  # Starting value; adjust after inspecting roi_mask.png


def load_image(filename):
    path = folder / filename
    image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not load: {path}")

    return image


def save_image(filename, image):
    path = folder / filename

    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not save: {path}")

    print(f"Saved: {path}")


projector_off = load_image("projector_off.png")
reference = load_image("projector_on_reference.png")
test = load_image("projector_on_test.png")

if not (projector_off.shape == reference.shape == test.shape):
    raise ValueError("All three images must have the same dimensions")


# 1. Find pixels that become brighter when the projector turns on.
roi_difference = cv.subtract(reference, projector_off)

_, roi_threshold = cv.threshold(
    roi_difference, ROI_THRESHOLD, 255, cv.THRESH_BINARY
)


# 2. Find the main illuminated region.
contours, _ = cv.findContours(
    roi_threshold, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise RuntimeError(
        "No ROI found. Check the images or lower ROI_THRESHOLD."
    )

largest_contour = max(contours, key=cv.contourArea)

# Fill the region so small dark gaps are included in the ROI.
hull = cv.convexHull(largest_contour)
roi_mask = np.zeros_like(reference)
cv.drawContours(roi_mask, [hull], -1, 255, cv.FILLED)


# 3. Compare the unobstructed reference with the object image.
sub_saturated = cv.subtract(reference, test)
sub_abs = cv.absdiff(reference, test)


# 4. Save results for inspection and segmentation.
save_image("roi_difference.png", roi_difference)
save_image("roi_threshold.png", roi_threshold)
save_image("roi_mask.png", roi_mask)
save_image("subtracted_saturated.png", sub_saturated)
save_image("subtracted_absdiff.png", sub_abs)