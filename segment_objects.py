import cv2 as cv
import numpy as np
import json
from pathlib import Path


THRESHOLD = 25
MIN_AREA = 100
CONNECTIVITY = 8


def segment_objects(
    image,
    roi_mask=None,
    threshold=THRESHOLD,
    min_area=MIN_AREA,
    connectivity=CONNECTIVITY,
    make_annotated=False
):
    """
    image: grayscale absolute-difference image
    roi_mask: full-frame mask; nonzero pixels are inside the projection

    Returns:
        results       - dictionary containing region coordinates
        filtered_mask - binary mask after removing small regions
        annotated     - image with outlines and boxes, or None
    """

    if image is None or image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("image must be an 8-bit grayscale image")

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    # Threshold the difference image.
    _, mask = cv.threshold(image, threshold, 255, cv.THRESH_BINARY)

    # Remove any changed pixels outside the projected area.
    if roi_mask is not None:
        if roi_mask.ndim != 2 or roi_mask.shape != image.shape:
            raise ValueError("ROI mask must match the image dimensions")

        mask[roi_mask == 0] = 0

    # Find connected groups of white pixels.
    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(
        mask, connectivity=connectivity
    )

    objects = []
    filtered_mask = np.zeros_like(mask)

    annotated = (
        cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        if make_annotated else None
    )

    for label in range(1, num_labels):
        area = int(stats[label, cv.CC_STAT_AREA])

        if area < min_area:
            continue

        x = int(stats[label, cv.CC_STAT_LEFT])
        y = int(stats[label, cv.CC_STAT_TOP])
        width = int(stats[label, cv.CC_STAT_WIDTH])
        height = int(stats[label, cv.CC_STAT_HEIGHT])

        start = (x, y)
        end = (x + width - 1, y + height - 1)
        center_x, center_y = centroids[label]

        # Work within the component's bounding box.
        component = labels[y:y + height, x:x + width] == label
        filtered_mask[y:y + height, x:x + width][component] = 255
        object_mask = component.astype(np.uint8) * 255

        contours, _ = cv.findContours(
            object_mask,
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_SIMPLE,
            offset=(x, y)
        )

        object_id = len(objects) + 1

        objects.append({
            "object": object_id,
            "start": list(start),
            "end": list(end),
            "width_pixels": width,
            "height_pixels": height,
            "area_pixels": area,
            "centroid": [float(center_x), float(center_y)],
            "outlines": [
                contour.reshape(-1, 2).tolist()
                for contour in contours
            ]
        })

        if annotated is not None:
            cv.drawContours(annotated, contours, -1, (0, 255, 0), 1)
            cv.rectangle(annotated, start, end, (0, 0, 255), 1)
            cv.putText(
                annotated, str(object_id), (x, max(12, y - 5)),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
            )

    results = {
        "image_width": image.shape[1],
        "image_height": image.shape[0],
        "threshold": threshold,
        "minimum_area": min_area,
        "connectivity": connectivity,
        "number_of_objects": len(objects),
        "objects": objects
    }

    return results, filtered_mask, annotated


def save_results(folder, results, filtered_mask, annotated=None):
    """Optional: save the JSON and images for testing."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    with (folder / "object_coordinates.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=2)

    images = {"segmentation_mask.png": filtered_mask}

    if annotated is not None:
        images["segmented_objects.png"] = annotated

    for filename, image in images.items():
        path = folder / filename

        if not cv.imwrite(str(path), image):
            raise OSError(f"Could not save: {path}")


# This section runs only when segment_objects.py is run directly.
if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "pictures"

    image = cv.imread(
        str(folder / "subtracted_absdiff.png"), cv.IMREAD_GRAYSCALE
    )
    roi_mask = cv.imread(
        str(folder / "roi_mask.png"), cv.IMREAD_GRAYSCALE
    )

    if image is None or roi_mask is None:
        raise FileNotFoundError("Could not load subtraction image or ROI mask")

    results, filtered_mask, annotated = segment_objects(
        image, roi_mask, make_annotated=True
    )

    save_results(folder, results, filtered_mask, annotated)

    print(f"Number of detected regions: {results['number_of_objects']}")

    for obj in results["objects"]:
        print(
            f"Region {obj['object']}: "
            f"start={obj['start']}, end={obj['end']}"
        )