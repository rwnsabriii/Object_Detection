import cv2
import numpy as np


def get_boundary_points(object_mask):

    contours, _ = cv2.findContours(
        object_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return np.empty((0, 2), dtype=np.float64)

    points = np.vstack(contours).reshape(-1, 2)

    return points.astype(np.float64)


def get_convex_hull_points(object_mask):

    contours, _ = cv2.findContours(
        object_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return np.empty((0, 2), dtype=np.float64)

    points = np.vstack(contours)

    hull = cv2.convexHull(points)

    return hull.reshape(-1, 2).astype(np.float64)


def calculate_area(object_mask):

    return int(np.count_nonzero(object_mask))


def calculate_perimeter(object_mask):

    boundary_points = get_boundary_points(object_mask)

    return len(boundary_points)


def calculate_diameter(object_mask):

    points = get_convex_hull_points(object_mask)

    if len(points) < 2:
        return 0.0

    max_distance_squared = 0.0
    diameter_pair = None

    for i in range(len(points)):

        differences = points[i + 1:] - points[i]

        if len(differences) == 0:
            continue

        distances_squared = np.sum(
            differences ** 2,
            axis=1
        )

        max_index = np.argmax(distances_squared)

        if distances_squared[max_index] > max_distance_squared:

            max_distance_squared = distances_squared[max_index]

            diameter_pair = (
                points[i],
                points[i + 1 + max_index]
            )

    return float(np.sqrt(max_distance_squared))


def calculate_eccentricity(object_mask):

    points = get_convex_hull_points(object_mask)

    if len(points) < 2:
        return 0.0

    max_distance_squared = 0.0
    diameter_pair = None

    for i in range(len(points)):

        differences = points[i + 1:] - points[i]

        if len(differences) == 0:
            continue

        distances_squared = np.sum(
            differences ** 2,
            axis=1
        )

        max_index = np.argmax(distances_squared)

        if distances_squared[max_index] > max_distance_squared:

            max_distance_squared = distances_squared[max_index]

            diameter_pair = (
                points[i],
                points[i + 1 + max_index]
            )

    if diameter_pair is None:
        return 0.0

    point1, point2 = diameter_pair

    major_vector = point2 - point1

    major_axis = np.linalg.norm(major_vector)

    if major_axis == 0:
        return 0.0

    unit_major = major_vector / major_axis

    unit_minor = np.array([
        -unit_major[1],
        unit_major[0]
    ])

    object_points = np.column_stack(
        np.where(object_mask)
    )[:, ::-1]

    projections = object_points @ unit_minor

    minor_axis = np.max(projections) - np.min(projections)

    if minor_axis == 0:
        return 0.0

    return float(major_axis / minor_axis)