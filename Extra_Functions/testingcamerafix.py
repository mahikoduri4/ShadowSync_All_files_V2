import cv2 as cv
import numpy as np
import time


def connectStereoCamera():
    # Never try index 0 (the laptop webcam).
    camera_indices = [1, 2, 3, 4]

    backends = [
        ("DirectShow", cv.CAP_DSHOW),
        ("Media Foundation", cv.CAP_MSMF)
    ]

    for index in camera_indices:
        for backend_name, backend in backends:
            print(f"\nTesting camera {index} using {backend_name}...")

            cam = cv.VideoCapture(index, backend)

            if not cam.isOpened():
                print("Could not open")
                cam.release()
                continue

            # Allow time for the USB camera to start.
            start = time.monotonic()

            while time.monotonic() - start < 4:
                ret, frame = cam.read()

                if ret and frame is not None and frame.size > 0:
                    if np.any(frame):
                        height, width = frame.shape[:2]

                        print("Nonblack camera stream found!")
                        print(f"Camera index: {index}")
                        print(f"Backend: {backend_name}")
                        print(f"Resolution: {width} x {height}")

                        return cam

                time.sleep(0.05)

            print("No usable image received")
            cam.release()

    raise RuntimeError(
        "No nonblack camera stream found on indices 1-4."
    )

connectStereoCamera()
