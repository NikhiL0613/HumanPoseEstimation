# inference/visualize.py
import cv2
import numpy as np

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8),
    (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16)
]

COLORS = [
    (255, 0, 85), (255, 0, 0), (255, 85, 0),
    (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255), (0, 170, 255),
    (0, 85, 255), (0, 0, 255), (85, 0, 255),
    (170, 0, 255), (255, 0, 255)
]

KEYPOINT_NAMES = [
    "Nose", "L-Eye", "R-Eye", "L-Ear", "R-Ear",
    "L-Shoulder", "R-Shoulder", "L-Elbow", "R-Elbow",
    "L-Wrist", "R-Wrist", "L-Hip", "R-Hip",
    "L-Knee", "R-Knee", "L-Ankle", "R-Ankle"
]

def draw_pose(image, keypoints, confidence_threshold=0.05):
    h, w = image.shape[:2]
    overlay = image.copy()

    points = []
    for i, (x, y) in enumerate(keypoints):
        px, py = int(x * w), int(y * h)
        points.append((px, py))
        if 0 < px < w and 0 < py < h:
            cv2.circle(overlay, (px, py), 6, COLORS[i % len(COLORS)], -1)
            cv2.circle(overlay, (px, py), 8, (255, 255, 255), 2)

    for (i, j) in SKELETON:
        x1, y1 = points[i]
        x2, y2 = points[j]
        if (0 < x1 < w and 0 < y1 < h and 0 < x2 < w and 0 < y2 < h):
            cv2.line(overlay, (x1, y1), (x2, y2), COLORS[i % len(COLORS)], 3)

    result = cv2.addWeighted(overlay, 0.7, image, 0.3, 0)
    return result