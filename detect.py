import cv2
import numpy as np
import os
import csv


# ----------------------------
# PATHS
# ----------------------------

YOLO_DIR = "yolo"

CFG = os.path.join(YOLO_DIR, "yolov4-tiny.cfg.txt")
WEIGHTS = os.path.join(YOLO_DIR, "yolov4-tiny.weights")
NAMES = os.path.join(YOLO_DIR, "coco.names.txt")


FOREST_DIR = "datasets/forest"
URBAN_DIR = "datasets/urban"


RESULTS_FILE = "results/baseline_results.csv"


# ----------------------------
# LOAD CLASS NAMES
# ----------------------------

with open(NAMES, "r") as f:

    classes = [line.strip() for line in f.readlines()]


# ----------------------------
# LOAD YOLO MODEL
# ----------------------------

net = cv2.dnn.readNetFromDarknet(CFG, WEIGHTS)

net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


layer_names = net.getLayerNames()

output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]


# ----------------------------
# PERSON CONFIDENCE FUNCTION
# ----------------------------

def get_person_confidence(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return None


    blob = cv2.dnn.blobFromImage(
        image,
        1 / 255.0,
        (416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)

    outputs = net.forward(output_layers)

    confidences = []

    for output in outputs:
        for detection in output:

            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if classes[class_id] == "person":
                confidences.append(float(confidence))

    return max(confidences) if confidences else None



# ----------------------------
# PROCESS DATASET
# ----------------------------

results = []


def process_folder(folder_path, environment):

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image_name)


        confidence = get_person_confidence(image_path)


        # Extract distance from filename

        if "close" in image_name:

            distance = "close"

        elif "mid" in image_name:

            distance = "mid"

        elif "far" in image_name:

            distance = "far"

        else:

            distance = "unknown"


        print(f"{image_name} | {environment} | {distance} → {round(confidence,3)}")


        results.append([

            image_name,
            environment,
            distance,
            round(confidence,3)

        ])



# Process forest

process_folder(FOREST_DIR, "forest")


# Process urban

process_folder(URBAN_DIR, "urban")



# ----------------------------
# SAVE CSV
# ----------------------------

os.makedirs("results", exist_ok=True)


with open(RESULTS_FILE, mode="w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([

        "Image Name",
        "Environment",
        "Distance",
        "Confidence"

    ])

    writer.writerows(results)



print("\nResults saved to results/baseline_results.csv")
