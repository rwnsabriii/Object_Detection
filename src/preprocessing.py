import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

from segmentation import iterative_global_thresholding

from connected_regions import connected_component_labeling

from feature_extraction import (
    calculate_area,
    calculate_perimeter,
    calculate_diameter,
    calculate_eccentricity
)


# Step 1: Read Image
image = cv2.imread("images/img.jpeg")

if image is None:
    raise FileNotFoundError("Image not found!")

print("Image dimensions:", image.shape)


# Step 2: Convert to Grayscale
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)


# Step 3: Image Segmentation
binary_image, threshold = iterative_global_thresholding(
    gray_image
)


# Step 4: Connected Component Labeling
labels, number_of_objects, stats, centroids = (
    connected_component_labeling(binary_image)
)

print("Objects before filtering:", number_of_objects)


# Step 5: Area Filtering
min_area = 1000

filtered_labels = np.zeros_like(labels)

new_label = 0

for label_id in range(1, number_of_objects + 1):

    area = stats[label_id, cv2.CC_STAT_AREA]

    if area >= min_area:

        new_label += 1

        filtered_labels[labels == label_id] = new_label


labels = filtered_labels

number_of_objects = new_label


# Step 6: Feature Extraction
features = []

for label_id in range(1, number_of_objects + 1):

    object_mask = (labels == label_id).astype(np.uint8)

    area = calculate_area(object_mask)

    perimeter = calculate_perimeter(object_mask)

    diameter = calculate_diameter(object_mask)

    eccentricity = calculate_eccentricity(object_mask)

    features.append({

        "Object": label_id,

        "Area": area,

        "Perimeter": round(perimeter, 2),

        "Diameter": round(diameter, 2),

        "Eccentricity": round(eccentricity, 3)

    })


# Step 7: Create Feature Table
df = pd.DataFrame(features)

print("\nObject Features:")
print(df.to_string(index=False))


# Step 8: Print Results
print("\nFinal Threshold:", threshold)

print("Number of detected objects:", number_of_objects)


# Step 9: Create Labeled Image
colored_labels = cv2.applyColorMap(
    (labels * 50).astype(np.uint8),
    cv2.COLORMAP_JET
)

colored_labels[labels == 0] = 0

for label_id in range(1, number_of_objects + 1):

    ys, xs = np.where(labels == label_id)

    if len(xs) > 0:

        center_x = int(np.mean(xs))
        center_y = int(np.mean(ys))

        cv2.putText(
            colored_labels,
            str(label_id),
            (center_x, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )


# Step 10: Save Results
os.makedirs("outputs", exist_ok=True)

cv2.imwrite(
    "outputs/grayscale_image.png",
    gray_image
)

cv2.imwrite(
    "outputs/binary_image.png",
    binary_image
)

cv2.imwrite(
    "outputs/labeled_image.png",
    colored_labels
)

df.to_csv(
    "outputs/features.csv",
    index=False
)


# Step 11: Display Images
plt.figure(figsize=(16, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(binary_image, cmap="gray")
plt.title("Binary Image")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(cv2.cvtColor(colored_labels, cv2.COLOR_BGR2RGB))
plt.title("Labeled Objects")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/results.png", dpi=300)
plt.show()