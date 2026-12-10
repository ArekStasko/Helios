from pickletools import string1

import cv2
import numpy as np

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError('Could not start camera.')

try:
    previousCX = 0
    previousCY = 0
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

            if (cx - previousCX) > 0:
                cv2.putText(frame, "RIGHT", (10, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if (cx - previousCX) < 0:
                cv2.putText(frame, "LEFT", (10, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if (cy - previousCY) > 0:
                cv2.putText(frame, "BOTTOM", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if (cy - previousCY) < 0:
                cv2.putText(frame, "TOP", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            previousCX = cx
            previousCY = cy

        cv2.imshow('frame', frame)

        k = cv2.waitKey(5) & 0xFF
        if k == 27:
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
