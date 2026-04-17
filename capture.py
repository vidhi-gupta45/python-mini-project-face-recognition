import cv2
import os

if not os.path.exists("dataset"):
    os.makedirs("dataset")

cap = cv2.VideoCapture(1)

# ✅ Check if camera opened
if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

print("Press 's' to save your face, 'q' to quit")

while True:
    ret, frame = cap.read()

    # ✅ Check if frame is captured
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("Capture Face", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        cv2.imwrite("dataset/myface.jpg", frame)
        print("Face saved!")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()