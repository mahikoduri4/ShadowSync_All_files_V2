import cv2 as cv
import numpy as np
from pathlib import Path


FOLDER = Path(__file__).resolve().parent / "pictures"

CAMERA_INDEX = 1
ROI_THRESHOLD = 25


def open_camera():
    cam = cv.VideoCapture(CAMERA_INDEX, cv.CAP_DSHOW)

    if not cam.isOpened():
        cam.release()
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")

    return cam


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not save: {path}")

    print(f"Saved: {path}")


def capture_picture(cam, prompt, filename):
    print(f"\n{prompt}")
    print("Click the camera window and press q to capture.")
    print("Press Esc to cancel calibration.")

    while True:
        ret, frame = cam.read()

        if not ret or frame is None:
            raise RuntimeError("Could not read a frame from the camera.")

        cv.imshow("Calibration - q to capture", frame)
        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            save_image(FOLDER / filename, gray)
            return gray

        if key == 27:
            raise KeyboardInterrupt("Calibration cancelled.")


def create_roi(projector_off, reference):
    if projector_off.shape != reference.shape:
        raise ValueError("The calibration images have different dimensions.")

    # Find pixels that become brighter when the projector turns on.
    roi_difference = cv.subtract(reference, projector_off)

    _, roi_threshold = cv.threshold(
        roi_difference, ROI_THRESHOLD, 255, cv.THRESH_BINARY
    )

    contours, _ = cv.findContours(
        roi_threshold, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise RuntimeError(
            "No ROI found. Check the calibration images or ROI_THRESHOLD."
        )

    # Fill the main illuminated region, including dark checkerboard gaps.
    largest_contour = max(contours, key=cv.contourArea)
    hull = cv.convexHull(largest_contour)

    roi_mask = np.zeros_like(reference)
    cv.drawContours(roi_mask, [hull], -1, 255, cv.FILLED)

    return roi_difference, roi_threshold, roi_mask


def calibrate():
    FOLDER.mkdir(parents=True, exist_ok=True)
    cam = open_camera()

    try:
        projector_off = capture_picture(
            cam,
            "Turn the projector OFF. Keep the camera and scene still.",
            "projector_off.png"
        )

        reference = capture_picture(
            cam,
            "Turn the projector ON. Remove all obstructions and wait "
            "for the image and camera exposure to settle.",
            "projector_on_reference.png"
        )

        roi_difference, roi_threshold, roi_mask = create_roi(
            projector_off, reference
        )

        save_image(FOLDER / "roi_difference.png", roi_difference)
        save_image(FOLDER / "roi_threshold.png", roi_threshold)
        save_image(FOLDER / "roi_mask.png", roi_mask)

        print("\nCalibration complete. Inspect pictures/roi_mask.png.")

    finally:
        cam.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    try:
        calibrate()
    except KeyboardInterrupt:
        print("\nCalibration cancelled.")