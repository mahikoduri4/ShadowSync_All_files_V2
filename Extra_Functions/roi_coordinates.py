import cv2 as cv
from pathlib import Path

from roi_calculations import get_roi_coordinates


def draw_coordinate_label(image, label, x, y, color, right=False, below=False):
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1

    (tw, th), baseline = cv.getTextSize(label, font, scale, thickness)
    height, width = image.shape[:2]

    tx = x - tw - 10 if right else x + 10
    ty = y + th + 12 if below else y - 10

    tx = max(0, min(tx, width - tw - 1))
    ty = max(th, min(ty, height - baseline - 1))

    cv.rectangle(
        image,
        (tx, ty - th),
        (tx + tw, ty + baseline),
        (0, 0, 0),
        -1
    )

    cv.putText(
        image, label, (tx, ty), font, scale,
        color, thickness, cv.LINE_AA
    )


def find_roi_corners(contour):
    perimeter = cv.arcLength(contour, True)

    # Approximate the ROI contour with four corner points.
    for epsilon in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05):
        approx = cv.approxPolyDP(contour, epsilon * perimeter, True)

        if len(approx) == 4 and cv.isContourConvex(approx):
            points = approx.reshape(4, 2).tolist()

            # Order the corners for an upright ROI in the camera image.
            points = sorted(points, key=lambda p: p[1])
            top = sorted(points[:2], key=lambda p: p[0])
            bottom = sorted(points[2:], key=lambda p: p[0])

            return {
                "TL": top[0],
                "TR": top[1],
                "BL": bottom[0],
                "BR": bottom[1]
            }

    return None


def calculate_roi_coordinates(roi):
    if roi is None or roi.size == 0:
        raise ValueError("The ROI mask is empty.")

    if roi.ndim != 2 or roi.dtype.name != "uint8":
        raise ValueError("The ROI mask must be an 8-bit grayscale image.")

    # Create a binary copy without changing the original mask.
    _, binary = cv.threshold(roi, 127, 255, cv.THRESH_BINARY)

    contours, _ = cv.findContours(
        binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No white ROI was found in the mask.")

    contour = max(contours, key=cv.contourArea)

    # Keep the existing coordinate calculation and its output fields.
    coordinates = get_roi_coordinates(binary)

    # Add the estimated corners of the actual ROI contour.
    coordinates["contour_corners"] = find_roi_corners(contour)

    return coordinates, binary, contour


def create_roi_image(binary, contour, coordinates):
    green = (0, 255, 0)
    red = (0, 0, 255)
    yellow = (0, 255, 255)

    annotated = cv.cvtColor(binary, cv.COLOR_GRAY2BGR)

    # Actual ROI boundary in green.
    cv.drawContours(annotated, [contour], -1, green, 2)

    # Bounding rectangle in red.
    box = coordinates["bounding_box"]

    x_min = int(box["x_min"])
    y_min = int(box["y_min"])
    x_max = int(box["x_max"])
    y_max = int(box["y_max"])

    cv.rectangle(
        annotated, (x_min, y_min), (x_max, y_max), red, 2
    )

    box_corners = {
        "TL": (x_min, y_min),
        "TR": (x_max, y_min),
        "BL": (x_min, y_max),
        "BR": (x_max, y_max)
    }

    # Yellow labels for the bounding rectangle.
    for name, (x, y) in box_corners.items():
        draw_coordinate_label(
            annotated,
            f"BOX {name} ({x}, {y})",
            x, y, yellow,
            right=name.endswith("R"),
            below=name.startswith("B")
        )

    # Green labels for the ROI contour corners.
    roi_corners = coordinates["contour_corners"]

    if roi_corners is not None:
        for name, (x, y) in roi_corners.items():
            cv.circle(annotated, (x, y), 5, green, -1)

            draw_coordinate_label(
                annotated,
                f"ROI {name} ({x}, {y})",
                x, y, green,
                right=name.endswith("R"),
                below=name.startswith("T")
            )

    return annotated


def save_png(image, output_path):
    output_path = Path(output_path)

    success, encoded = cv.imencode(".png", image)

    if not success:
        raise RuntimeError("OpenCV could not encode the ROI image.")

    try:
        output_path.write_bytes(encoded.tobytes())
    except OSError as error:
        raise OSError(
            f"Could not write the ROI image:\n{output_path}\n{error}"
        ) from error


def process_roi(roi, output_path=None):
    # Calculate coordinates and create the annotated image.
    coordinates, binary, contour = calculate_roi_coordinates(roi)
    annotated = create_roi_image(binary, contour, coordinates)

    # Save only when the caller provides an output path.
    if output_path is not None:
        save_png(annotated, output_path)

    return coordinates, annotated


def main():
    # Allows roi_coordinates.py to be tested by itself.
    folder = Path(__file__).resolve().parent / "pictures"
    roi_path = folder / "roi_mask.png"
    output_path = folder / "roi_coordinates_annotated.png"

    roi = cv.imread(str(roi_path), cv.IMREAD_GRAYSCALE)

    if roi is None:
        raise FileNotFoundError(f"Could not load: {roi_path}")

    coordinates, annotated = process_roi(roi)

    print("\nROI bounding rectangle:")
    print(coordinates["bounding_box"])

    print("\nROI contour corners:")
    corners = coordinates["contour_corners"]

    if corners is None:
        print("Could not identify four ROI contour corners.")
    else:
        for name, (x, y) in corners.items():
            print(f"  {name}: ({x}, {y})")

    save_png(annotated, output_path)
    print(f"\nROI image saved: {output_path}")


if __name__ == "__main__":
    main()