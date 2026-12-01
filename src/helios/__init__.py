import cv2
import numpy as np

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError('Could not start camera.')

try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        green = np.uint8([[[0, 255, 0]]])
        hsv_green = cv2.cvtColor(green, cv2.COLOR_BGR2HSV)
        print(hsv_green)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_green = np.array([35, 100, 100])
        upper_green = np.array([85, 255, 255])

        greenMask = cv2.inRange(hsv, lower_green, upper_green)

        res = cv2.bitwise_and(frame, frame, mask=greenMask)

        edge = cv2.Canny(res, 100, 200)

        greenContours, greenHierarchy = cv2.findContours(greenMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in greenContours:
            area = cv2.contourArea(contour)
            if area > 1000:
                cv2.drawContours(frame, [contour], -1, (0, 0, 255), 3)

        cv2.imshow('frame', frame)
        cv2.imshow('res', res)
        cv2.imshow('edge', edge)

        k = cv2.waitKey(5) & 0xFF
        if k == 27:
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
