from pickletools import string1
from collections import deque

import cv2
import numpy as np

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError('Could not start camera.')

try:
    positions = deque(maxlen=50)
    while True:
        success, frame = camera.read()

        if not success:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_green = np.array([35, 100, 100])
        upper_green = np.array([85, 255, 255])

        greenMask = cv2.inRange(hsv, lower_green, upper_green)
        greenContours, _ = cv2.findContours(greenMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in greenContours:
            area = cv2.contourArea(contour)
            if area <= 1000:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (255, 0, 0), 2)
            cv2.putText(frame, str(area), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            positions.append((cx, cy))

            for i in range(1, len(positions)):
                cv2.line(frame, positions[i-1], positions[i], (0, 0, 255), 2)

        cv2.imshow('frame', frame)

        k = cv2.waitKey(5) & 0xFF
        if k == 27:
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
