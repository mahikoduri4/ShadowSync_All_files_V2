import cv2 as cv
import camfunctions as cf

cam = cv.VideoCapture(1, cv.CAP_DSHOW)

if not cam.isOpened():
    raise SystemExit("Could not open the stereo camera.")

print("Press P to capture camera and depth images")
print("Press Q to close")

try:
    while True:
        ret, frame = cam.read()

        if not ret or frame is None or frame.size == 0:
            print("Could not read camera frame.")
            break

        cv.imshow("Stereo Camera", frame)
        key = cv.waitKey(1) & 0xFF

        if key == ord("p"):
            cf.takePicture(frame)

        elif key == ord("q"):
            break

finally:
    cam.release()
    cv.destroyAllWindows()