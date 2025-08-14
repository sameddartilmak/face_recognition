from picamera2 import Picamera2
import cv2
from time import sleep
import face_recognition
import dlib

detector = dlib.get_frontal_face_detector()

messi_image = face_recognition.load_image_file("messi.jpg")
messi_image_encoding = face_recognition.face_encodings(messi_image)[0]

acun_image = face_recognition.load_image_file("acun.jpg")
acun_image_encoding = face_recognition.face_encodings(acun_image)[0]

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (332, 250)}))
picam2.start()
sleep(1)




while True:
    frame = picam2.capture_array()
    face_locations = []
    faces = detector(frame)
    for face in faces:
        x = face.left()
        y = face.top()
        w = face.right()
        h = face.bottom()
        face_locations.append((y, w, h, x))  # top, right, bottom, left

    faces_encodings = face_recognition.face_encodings(frame, face_locations)

    for i, face_encoding in enumerate(faces_encodings):
        y, w, h, x = face_locations[i]
        result_messi = face_recognition.compare_faces([messi_image_encoding], face_encoding)
        result_acun = face_recognition.compare_faces([acun_image_encoding], face_encoding)

        if result_messi[0]:
            cv2.rectangle(frame, (x, y), (w, h), (0, 0, 255), 2)
            cv2.rectangle(frame, (x, h), (w, h + 30), (0, 0, 255), -1)
            cv2.putText(frame, "messi", (x, h + 25), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)
        elif result_acun[0]:
            cv2.rectangle(frame, (x, y), (w, h), (0, 0, 255), 2)
            cv2.rectangle(frame, (x, h), (w, h + 30), (0, 0, 255), -1)
            cv2.putText(frame, "acun", (x, h + 25), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)
        else:
            cv2.rectangle(frame, (x, y), (w, h), (0, 0, 255), 2)
            cv2.rectangle(frame, (x, h), (w, h + 30), (0, 0, 255), -1)
            cv2.putText(frame, "Bilinmiyor", (x, h + 25), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

    cv2.imshow("Kamera", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
