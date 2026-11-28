import cv2 as cv

for i in range(10):
    cam = cv.VideoCapture(i, cv.CAP_DSHOW)

    if cam.isOpened():
        print(f"Camera {i} found")

        ret, frame = cam.read()

        if ret:
            print(f"Resolution: {frame.shape[1]} x {frame.shape[0]}")
            cv.imshow(f"Camera {i}", frame)
            cv.waitKey(1500)

    cam.release()

cv.destroyAllWindows()