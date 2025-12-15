import os
import csv
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascades", "haarcascade_frontalface_default.xml")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")
STUDENTS_FILE = os.path.join(BASE_DIR, "students.csv")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(TRAINER_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
recognizer = cv2.face.LBPHFaceRecognizer_create()


# ---------- STUDENT HELPERS ----------

def load_students():
    students = {}
    if os.path.exists(STUDENTS_FILE):
        with open(STUDENTS_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = int(row["id"])
                students[sid] = {
                    "name": row["name"],
                    "parent_email": row["parent_email"]
                }
    return students


def save_student(student_id, name, parent_email):
    """Insert a new student if id not already present."""
    students = load_students()
    if student_id in students:
        # do nothing if already exists
        return False

    file_exists = os.path.exists(STUDENTS_FILE)
    with open(STUDENTS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["id", "name", "parent_email"])
        writer.writerow([student_id, name, parent_email])
    return True


def update_student(old_id, new_id, name, parent_email):
    """Update student by rewriting CSV, avoid duplicates."""
    if not os.path.exists(STUDENTS_FILE):
        return

    rows = []
    with open(STUDENTS_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["id"]) == old_id:
                row["id"] = str(new_id)
                row["name"] = name
                row["parent_email"] = parent_email
            rows.append(row)

    with open(STUDENTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "parent_email"])
        writer.writeheader()
        writer.writerows(rows)


# ---------- FACE DATASET / TRAINING ----------

def capture_faces(student_id, max_samples=50):
    """Capture face images for a specific student id."""
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Camera not opened")
        return

    count = 0
    print("Capturing faces... press ESC to stop early.")

    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            count += 1
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            face_img = gray[y:y + h, x:x + w]
            file_name = f"User.{student_id}.{count}.jpg"
            cv2.imwrite(os.path.join(DATASET_DIR, file_name), face_img)

        cv2.putText(img, f"Samples: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Capture Faces (ESC to stop)", img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if count >= max_samples:
            break

    cam.release()
    cv2.destroyAllWindows()
    print("Face capture finished.")


def train_model():
    image_paths = [os.path.join(DATASET_DIR, f)
                   for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")]
    face_samples = []
    ids = []

    for imagePath in image_paths:
        img = Image.open(imagePath).convert("L")
        img_np = np.array(img, "uint8")
        file_name = os.path.split(imagePath)[-1]
        parts = file_name.split(".")
        try:
            student_id = int(parts[1])
        except Exception:
            continue

        faces = face_cascade.detectMultiScale(img_np, 1.2, 5)
        for (x, y, w, h) in faces:
            face_samples.append(img_np[y:y + h, x:x + w])
            ids.append(student_id)

    if len(face_samples) == 0:
        return False

    recognizer.train(face_samples, np.array(ids))
    recognizer.write(os.path.join(TRAINER_DIR, "trainer.yml"))
    return True


def load_recognizer():
    trainer_path = os.path.join(TRAINER_DIR, "trainer.yml")
    if os.path.exists(trainer_path):
        recognizer.read(trainer_path)
        return True
    return False


# ---------- ATTENDANCE ----------

def write_attendance_record(student_id, name, status, date_str, time_str):
    """
    Write attendance only once per student per day.
    If a row for (student_id, date_str) already exists, do nothing.
    """
    # if file exists, check for existing record
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row["student_id"] == str(student_id)
                        and row["date"] == date_str):
                    # already marked for this day
                    return

    file_exists = os.path.exists(ATTENDANCE_FILE)
    with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["student_id", "student_name", "date", "time", "status"])
        writer.writerow([student_id, name, date_str, time_str, status])



def take_attendance_once():
    """
    Take attendance from a short real-time session (e.g. ~10 seconds).
    - Uses multiple frames to improve recognition.
    - Marks each student at most once per day.
    """
    students = load_students()
    if not students:
        return None, "No students registered."

    if not load_recognizer():
        return None, "Model not trained."

    today = datetime.now().strftime("%Y-%m-%d")

    # track which students are already marked today (from file)
    already_marked_today = set()
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["date"] == today:
                    already_marked_today.add(int(row["student_id"]))

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        return None, "Camera could not be opened."

    present_ids = set(already_marked_today)  # keep existing ones
    start_time = datetime.now()

    print("Attendance session started. Press ESC to stop early.")

    while True:
        ret, img = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y + h, x:x + w]
            student_id, confidence = recognizer.predict(roi)

            if confidence < 80 and student_id in students:
                present_ids.add(student_id)
                label = students[student_id]["name"]
                color = (0, 180, 80)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Taking Attendance (ESC to finish)", img)
        key = cv2.waitKey(1) & 0xFF
        # stop if ESC pressed or 10 seconds passed
        if key == 27:
            break
        if (datetime.now() - start_time).seconds >= 10:
            break

    cam.release()
    cv2.destroyAllWindows()

    time_now = datetime.now().strftime("%H:%M:%S")
    statuses = {}

    for sid, info in students.items():
        status = "Present" if sid in present_ids else "Absent"
        statuses[sid] = status
        # write_attendance_record already prevents duplicate row
        write_attendance_record(sid, info["name"], status, today, time_now)

    return statuses, None


