import cv2 as cv
import numpy as np
from pathlib import Path


FOLDER = Path(__file__).resolve().parent / "pictures"

PREVIEW_WIDTH = 900
MIN_AREA = 10000

CONTROLS = "Bc Controls"


def load_gray(name):
    path = FOLDER / name
    image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not load: {path}")

    return image


def show(name, image):
    height, width = image.shape[:2]
    scale = min(PREVIEW_WIDTH / width, 1.0)

    preview = cv.resize(
        image,
        (round(width * scale), round(height * scale))
    )

    cv.imshow(name, preview)


def nothing(value):
    pass


def main():
    Pa = load_gray("Pa.png")
    Pb = load_gray("Pb.png")

    if Pa.shape != Pb.shape:
        raise ValueError("Pa and Pb have different dimensions.")

    Pc = cv.absdiff(Pa, Pb)

    height, width = Pc.shape

    cv.namedWindow(CONTROLS, cv.WINDOW_NORMAL)
    cv.createTrackbar("Threshold", CONTROLS, 25, 255, nothing)
    cv.createTrackbar("Close size", CONTROLS, 31, 151, nothing)

    print("Adjust Threshold and Close size.")
    print("Press q in an OpenCV window to quit.")
    print("This program does not overwrite screen_mapping.json.")

    previous_settings = None

    try:
        while True:
            threshold = cv.getTrackbarPos("Threshold", CONTROLS)
            kernel_size = cv.getTrackbarPos("Close size", CONTROLS)

            # Kernel must be a positive odd number.
            kernel_size = max(1, kernel_size)

            if kernel_size % 2 == 0:
                kernel_size += 1

            settings = (threshold, kernel_size)

            if settings != previous_settings:
                previous_settings = settings

                _, binary = cv.threshold(
                    Pc, threshold, 255, cv.THRESH_BINARY
                )

                kernel = cv.getStructuringElement(
                    cv.MORPH_RECT,
                    (kernel_size, kernel_size)
                )

                closed = cv.morphologyEx(
                    binary, cv.MORPH_CLOSE, kernel
                )

                contours, _ = cv.findContours(
                    closed,
                    cv.RETR_EXTERNAL,
                    cv.CHAIN_APPROX_SIMPLE
                )

                annotated = cv.cvtColor(Pb, cv.COLOR_GRAY2BGR)

                candidates = []
                rejected = 0

                for contour in contours:
                    area = cv.contourArea(contour)

                    if area < MIN_AREA:
                        continue

                    x, y, w, h = cv.boundingRect(contour)

                    touches_border = (
                        x <= 1
                        or y <= 1
                        or x + w >= width - 1
                        or y + h >= height - 1
                    )

                    if touches_border:
                        rejected += 1

                        cv.drawContours(
                            annotated, [contour], -1, (0, 0, 255), 2
                        )
                    else:
                        candidates.append(contour)

                print(
                    f"\nThreshold={threshold}, Close={kernel_size}, "
                    f"white pixels={100 * np.count_nonzero(binary) / binary.size:.1f}%"
                )

                if candidates:
                    Bc = max(candidates, key=cv.contourArea)

                    x, y, w, h = cv.boundingRect(Bc)

                    cv.drawContours(
                        annotated, [Bc], -1, (0, 255, 0), 3
                    )

                    cv.rectangle(
                        annotated,
                        (x, y),
                        (x + w - 1, y + h - 1),
                        (0, 255, 255),
                        2
                    )

                    print(f"Candidate start: ({x}, {y})")
                    print(f"Candidate end:   ({x + w - 1}, {y + h - 1})")
                    print(f"Contour area: {cv.contourArea(Bc):.0f}")

                else:
                    print("No acceptable Bc candidate found.")

                if rejected:
                    print(f"Rejected {rejected} border-touching candidate(s).")

                show("Pc - Absolute Difference", Pc)
                show("Binary", binary)
                show("Binary Closed", closed)
                show("Bc Candidate - Green", annotated)

            key = cv.waitKey(30) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()