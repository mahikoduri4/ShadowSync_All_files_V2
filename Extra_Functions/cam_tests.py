import camfunctions as cf
import cv2 as cv
import numpy as np
from pathlib import Path
from datetime import datetime


def cameraCheck(cam):
    print("Press q to exit")

    while True:
        ret, frame = cam.read()

        if not ret or frame is None or frame.size == 0:
            print("Could not read camera frame")
            break

        cv.imshow("Camera", frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break


def stereoCheck(cam):
    print("Stereo camera test")
    print("Press p to take a picture")
    print("Press q to exit")
    print("Press t to save three files")

    while True:
        ret, frame = cam.read()

        if not ret or frame is None or frame.size == 0:
            print("Could not read camera frame")
            break

        # Split stereo frame into left and right images
        height, width = frame.shape[:2]
        middle = width // 2

        left = frame[:, :middle]
        right = frame[:, middle:]

        # Calculate disparity using camfunctions
        disparity = cf.getDepthMap(frame)

        # Original disparity display calculation
        disparity_display = cv.normalize(
            disparity.astype(np.float32),
            None, 0, 255, cv.NORM_MINMAX
        ).astype(np.uint8)

        disparity_display = cv.cvtColor(
            disparity_display, cv.COLOR_GRAY2BGR
        )

        # Display left, right, and disparity images
        combined = np.hstack((left, right, disparity_display))

        cv.imshow("Stereo Camera Test", combined)

        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("p"):
            folder = Path(__file__).resolve().parent / "pictures"
            folder.mkdir(exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = folder / f"{timestamp}_stereo.png"

            grayscale = cv.cvtColor(combined, cv.COLOR_BGR2GRAY)

            if cv.imwrite(str(filename), grayscale):
                print(f"Grayscale PNG saved: {filename}")
            else:
                print("Could not save picture")

        elif key== ord("t"):
            folder = Path(__file__).resolve().parent / "pictures"
            folder.mkdir(exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

            images = {
                "left_camera": cv.cvtColor(left, cv.COLOR_BGR2GRAY),
                "right_camera": cv.cvtColor(right, cv.COLOR_BGR2GRAY),
                "depth": cv.cvtColor(disparity_display, cv.COLOR_BGR2GRAY)
            }

            for label, image in images.items():
                filename = folder / f"{timestamp}_{label}.png"

                if cv.imwrite(str(filename), image):
                    print(f"Saved: {filename}")
                else:
                    print(f"Could not save: {filename}")


def projectorCheck(cam, rows, columns):
    print("Press q to exit")
    print("Press s to scan for checkerboard")
    map_corners = False

    while True:
        ret, frame = cam.read()

        if not ret or frame is None or frame.size == 0:
            print("Could not read camera frame")
            break

        display_frame = frame.copy()

        if map_corners:
            # Both sets of corners use coordinates local to their camera view.
            middle = frame.shape[1] // 2

            for point in np.intp(corners1).reshape(-1, 2):
                cv.circle(
                    display_frame, tuple(point), 3, (0, 0, 255), -1
                )

            for point in np.intp(corners2).reshape(-1, 2):
                x, y = point
                cv.circle(
                    display_frame, (int(x) + middle, int(y)),
                    3, (0, 0, 255), -1
                )

        cv.imshow("Camera", display_frame)

        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            if map_corners:
                return corners1, corners2, pixels, lines
            break

        elif key == ord("s"):
            result = cf.getProjection(rows, columns, frame)

            if (
                isinstance(result[0], np.ndarray)
                and isinstance(result[1], np.ndarray)
            ):
                corners1, corners2, pixels, lines = result
                map_corners = True
                print("Checkerboard detected!")
            else:
                print("Checkerboard not detected")


def goodzoneCheck(cam, corners1, corners2):
    detector = cv.SimpleBlobDetector_create()

    print("Press q to exit")
    print("Press d to capture a reference disparity map")

    reference_disparity = None

    while True:
        ret, frame = cam.read()

        if not ret or frame is None or frame.size == 0:
            print("Could not read camera frame")
            break

        disparity = cf.getDepthMap(frame)

        disparity_display = cv.normalize(
            disparity.astype(np.float32),
            None, 0, 255, cv.NORM_MINMAX
        ).astype(np.uint8)

        disparity_display = cv.cvtColor(
            disparity_display, cv.COLOR_GRAY2BGR
        )

        disparity_display = cv.resize(
            disparity_display,
            (frame.shape[1], frame.shape[0])
        )

        reg_and_map = np.concatenate(
            (frame, disparity_display),
            axis=1
        )

        cv.imshow("Camera", reg_and_map)

        key = cv.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("d"):
            reference_disparity = disparity.copy()
            print("Reference disparity map captured!")

    return reference_disparity


if __name__ == "__main__":
    # Connect to USB stereo camera. Do not use the laptop webcam at index 0.
    cam = cv.VideoCapture(1, cv.CAP_DSHOW)

    # Request a higher-resolution stereo stream
    cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv.CAP_PROP_FRAME_WIDTH, 2560)
    cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        if not cam.isOpened():
            raise SystemExit("USB stereo camera not found")

        print("USB stereo camera connected!")
        print(
            f"Resolution: {int(cam.get(cv.CAP_PROP_FRAME_WIDTH))} x "
            f"{int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))}"
        )

        stereoCheck(cam)

    finally:
        cam.release()
        cv.destroyAllWindows()