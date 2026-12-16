import cv2


def connected_component_labeling(binary_image):

    number_of_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_image,
            connectivity=8
        )
    )

    number_of_objects = number_of_labels - 1

    return labels, number_of_objects, stats, centroids