"""Screen-plane calibration and grayscale region-of-interest geometry."""
import cv2 as cv
import numpy as np


def transform_points(points, transformation):
    """Transform an arbitrary list of 2-D points without rounding."""
    return cv.perspectiveTransform(np.asarray(points, np.float32).reshape(1, -1, 2), transformation)[0]


def projector_to_screen(points, projector_to_camera_matrix):
    return transform_points(points, projector_to_camera_matrix)


def screen_to_projector(points, camera_to_projector_matrix):
    return transform_points(points, camera_to_projector_matrix)


def create_mapping(camera_corners, projector_width, projector_height, camera_shape):
    """Corners must correspond to projector TL, TR, BR, BL pixel centers."""
    corners = np.asarray(camera_corners, np.float32).reshape(4, 2)
    height, width = camera_shape
    if not np.isfinite(corners).all() or np.any(corners < 0) or np.any(corners[:, 0] > width-1) or np.any(corners[:, 1] > height-1):
        raise ValueError('Camera corners are outside the captured image')
    contour = corners.reshape(-1, 1, 2)
    if not cv.isContourConvex(contour) or cv.contourArea(contour) < 100:
        raise ValueError('Invalid screen quadrilateral or corner order')
    projector_corners = np.float32([[0,0],[projector_width-1,0],[projector_width-1,projector_height-1],[0,projector_height-1]])
    forward = cv.getPerspectiveTransform(projector_corners, corners)
    if np.linalg.matrix_rank(forward) < 3:
        raise ValueError('Singular screen mapping')
    inverse = np.linalg.inv(forward)
    roi = np.zeros(camera_shape, np.uint8)
    cv.fillConvexPoly(roi, np.rint(corners).astype(np.int32), 255)
    return forward, inverse, roi
