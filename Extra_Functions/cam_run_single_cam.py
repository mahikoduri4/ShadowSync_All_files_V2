import cv2 as cv
from pathlib import Path
from datetime import datetime


CAMERA_INDEX = 1
WIDTH = 1920
HEIGHT = 1080

PICTURES_FOLDER = Path(__file__).resolve().parent / "pictures"


def main():
    print(f"Running file: {Path(__file__).resolve()}")

    PICTURES_FOLDER.mkdir(parents=True, exist_ok=True)

    cam = cv.VideoCapture(CAMERA_INDEX, cv.CAP_DSHOW)

    try:
        if not cam.isOpened():
            print(f"Could not open camera {CAMERA_INDEX}")
            return

        # Request 1080p using MJPEG.
        cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
        cam.set(cv.CAP_PROP_FRAME_WIDTH, WIDTH)
        cam.set(cv.CAP_PROP_FRAME_HEIGHT, HEIGHT)

        print("NexiGo camera opened")
        print("Click the preview window, then:")
        print("P = save a grayscale picture")
        print("Q = exit")

        resolution_printed = False

        while True:
            ret, frame = cam.read()

            if not ret or frame is None or frame.size == 0:
                print("Could not read a camera frame")
                break

            if not resolution_printed:
                height, width = frame.shape[:2]
                print(f"Actual capture resolution: {width} x {height}")

                if (width, height) != (WIDTH, HEIGHT):
                    print("Warning: The camera did not provide 1080p.")

                resolution_printed = True

            # Resize only the preview so it fits on the screen.
            preview = cv.resize(frame, (960, 540))
            cv.imshow("NexiGo Camera", preview)

            key = cv.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            elif key in (ord("p"), ord("P")):
                # Save the original frame, not the resized preview.
                grayscale = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = PICTURES_FOLDER / f"{timestamp}_nexigo.png"

                if cv.imwrite(str(filename), grayscale):
                    height, width = grayscale.shape
                    print(f"Saved {width} x {height}: {filename}")
                else:
                    print(f"Could not save: {filename}")

    finally:
        cam.release()
        cv.destroyAllWindows()
        print("Camera closed")


if __name__ == "__main__":
    main()