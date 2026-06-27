import os
import cv2
import numpy as np
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(BASE_DIR, "best_genome.pkl"), "rb") as f:
    genome = pickle.load(f)

def segment(image):
    hmin, smin, vmin, hmax, smax, vmax = genome
    blur = cv2.GaussianBlur(image, (5,5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lower = np.array([hmin, smin, vmin])
    upper = np.array([hmax, smax, vmax])

    mask = cv2.inRange(hsv, lower, upper)
    return mask


for image_name in os.listdir(INPUT_DIR):
    in_path = os.path.join(INPUT_DIR, image_name)
    out_path = os.path.join(OUTPUT_DIR, image_name)

    img = cv2.imread(in_path)
    if img is None:
        print(" Could not read:", image_name)
        continue

    segmented_image = segment(img)
    cv2.imwrite(out_path, segmented_image)
