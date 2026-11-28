import cv2 as cv
import numpy as np


def create_mapping(projector_width, projector_height, screen_corners):
    """
    screen_corners must be ordered:
        TL, TR, BR, BL

    Returns:
        H: projector pixels -> screen coordinates
        G: screen coordinates -> projector pixels
    """
    if projector_width < 2 or projector_height < 2:
        raise ValueError("Projector dimensions must each be at least 2.")

    projector_points = np.float32([
        [0, 0],
        [projector_width - 1, 0],
        [projector_width - 1, projector_height - 1],
        [0, projector_height - 1]
    ])

    screen_points = np.asarray(screen_corners, dtype=np.float32)

    if screen_points.shape != (4, 2) or not np.isfinite(screen_points).all():
        raise ValueError("Provide four finite (x, y) screen corners.")

    contour = screen_points.reshape(-1, 1, 2)

    if not cv.isContourConvex(contour) or abs(cv.contourArea(contour)) == 0:
        raise ValueError("Screen corners must form a nondegenerate convex quadrilateral.")

    H = cv.getPerspectiveTransform(projector_points, screen_points)

    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError("Could not calculate an invertible mapping.")

    G = np.linalg.inv(H)

    return H, G


def map_point(matrix, x, y):
    point = matrix @ np.array([x, y, 1.0], dtype=np.float64)

    if abs(point[2]) < 1e-12:
        raise ValueError("Point maps to infinity.")

    return float(point[0] / point[2]), float(point[1] / point[2])


def projector_to_screen(u, v, H):
    return map_point(H, u, v)


def screen_to_projector(x, y, G):
    return map_point(G, x, y)


def valid_projector_pixel(u, v, projector_width, projector_height):
    return (
        np.isfinite(u)
        and np.isfinite(v)
        and 0 <= u <= projector_width - 1
        and 0 <= v <= projector_height - 1
    )

