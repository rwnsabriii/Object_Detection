import cv2
import numpy as np


def iterative_global_thresholding(gray_image):

    T = np.mean(gray_image)

    while True:

        G1 = gray_image[gray_image > T]
        G2 = gray_image[gray_image <= T]

        if len(G1) == 0 or len(G2) == 0:
            break

        mean1 = np.mean(G1)
        mean2 = np.mean(G2)

        new_T = (mean1 + mean2) / 2

        if abs(new_T - T) < 0.5:
            T = new_T
            break

        T = new_T

    _, binary_image = cv2.threshold(
        gray_image,
        T,
        255,
        cv2.THRESH_BINARY
    )

    return binary_image, T