import os
import cv2
import json
import time
import datetime
from db import get_students_connection
from GGS import update_google_sheet
from camera_handler import get_current_frame


#  Load cấu hình từ config.json
with open("config.json", "r") as f:
    config = json.load(f) #config["time_in_start"] sẽ là chuỗi "07:30"

# chuyển đổi chuỗi giờ phút (ví dụ "07:30") thành đối tượng datetime.time (07,30)
def str_to_time(t): return datetime.datetime.strptime(t, "%H:%M").time()

#  Lấy thời gian hiện tại hoặc giả lập
if config["mode"] == "demo":
    now = str_to_time(config["fake_time"])             # dùng để so sánh IN/OUT
    now_time = config["fake_time"] + ":00"             # dùng để ghi vào DB
else:
    now = datetime.datetime.now().time()               #(08,05,30)
    now_time = datetime.datetime.now().strftime("%H:%M:%S")
'''
# Khung giờ IN/gOUT
in_start = str_to_time(config["in_start"])
in_end = str_to_time(config["in_end"])
out_start = str_to_time(config["out_start"])
out_end = str_to_time(config["out_end"])

# Phân biệt trạng thái điểm danh
if in_start <= now <= in_end:
    status = "IN"
elif out_start <= now <= out_end:
    status = "OUT"
else:
    print(" Ngoài khung giờ điểm danh!")
    exit()
'''

def check_haarcascadefile():
    if not os.path.isfile("haarcascade_frontalface_default.xml"):
        print(" Haar Cascade file missing.")
        exit()

# truy vấn thông tin nhân viên theo student_id từ cơ sở dữ liệu
def get_student_info(student_id):
    conn = get_students_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT student_id, fullname, gender FROM students WHERE student_id = %s", (student_id,)) # dấu , là tuple.
    row = cursor.fetchone() # Lây dong đó ra
    conn.close()
    if row:
        return {"student_id": row[0], "fullname": row[1], "gender": row[2]}
    return None

#  tự động ghi nhận điểm danh vào bảng SQL theo ngày
def auto_attendance_entry(student):
    student_id = student["student_id"]
    fullname = student["fullname"]
    gender = student["gender"]

    conn = get_students_connection()
    cursor = conn.cursor()

    today = datetime.datetime.now().strftime("%d%m%Y")
    current_date = datetime.datetime.now().strftime("%d/%m/%Y")
    table_name = f"attendance_{today}"

    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            student_id VARCHAR(50) PRIMARY KEY,
            fullname TEXT,
            gender TEXT,
            time_in TEXT,
            time_out TEXT
        )
    """)

    cursor.execute(f"SELECT time_in, time_out FROM {table_name} WHERE student_id = %s", (student_id,))
    row = cursor.fetchone()
    msg = ""

    # ======== LOGIC MỚI ========
    if row is None:
        # 1) Chưa có bản ghi -> lần đầu: IN
        cursor.execute(
            f"INSERT INTO {table_name} (student_id, fullname, gender, time_in) VALUES (%s, %s, %s, %s)",
            (student_id, fullname, gender, now_time)
        )
        update_google_sheet([student_id, fullname, gender, current_date, now_time, ""])
        conn.commit()
        msg = f"{student_id} - {fullname} chưa có bản ghi hôm nay → checked IN at {now_time}"
        status = "IN"

    else:
        time_in, time_out = row[0], row[1]

        if not time_in:
            # 2) Có bản ghi nhưng thiếu time_in (hiếm) -> set IN
            cursor.execute(
                f"UPDATE {table_name} SET time_in = %s, fullname = %s, gender = %s WHERE student_id = %s",
                (now_time, fullname, gender, student_id)
            )
            update_google_sheet([student_id, fullname, gender, current_date, now_time, ""])
            conn.commit()
            msg = f"{student_id} - {fullname} chưa có time_in → checked IN at {now_time}"
            status = "IN"

        elif not time_out:
            # 3) Đã có time_in nhưng chưa có time_out -> OUT
            cursor.execute(
                f"UPDATE {table_name} SET time_out = %s WHERE student_id = %s",
                (now_time, student_id)
            )
            update_google_sheet([student_id, fullname, gender, current_date, time_in, now_time])
            conn.commit()
            msg = f"{student_id} - {fullname} đã có IN ({time_in}) → checked OUT at {now_time}"
            status = "OUT"

        else:
            # 4) Đã có đủ IN & OUT
            msg = f"{student_id} - {fullname} đã hoàn tất điểm danh hôm nay (IN: {time_in}, OUT: {time_out})"
            status = "DONE"

    conn.close()
    return {"status": status, "message": msg}


'''
    if row is None:
        if status == "IN":
            cursor.execute(f"""
                INSERT INTO {table_name} (student_id, fullname, gender, time_in)
                VALUES (%s, %s, %s, %s)
            """, (student_id, fullname, gender, now_time))
            update_google_sheet([student_id, fullname, gender, current_date, now_time, ""])
            print(f" Auto check-in for {student_id} - {fullname} at {now_time} on {current_date}")
            message = f"{student_id} - {fullname} checked in at {now_time}"
        elif status == "OUT":
            print(f" {student_id} - {fullname} has not checked in yet. Cannot check out. ({current_date})")
            message = f"{student_id} - {fullname} has not checked in yet. Cannot check out."
            conn.close()
            return message
    elif status == "OUT" and row[0] and not row[1]:
        cursor.execute(f"""
            UPDATE {table_name} SET time_out = %s WHERE student_id = %s
        """, (now_time, student_id))
        update_google_sheet([student_id, fullname, gender, current_date, row[0], now_time])
        print(f" Auto check-out for {student_id} - {fullname} at {now_time} on {current_date}")
        message = f"{student_id} - {fullname} checked out at {now_time}"
    elif status == "IN" and row[0]:
        message = f"{student_id} - {fullname} has already checked in."
    else:
        print(f" {student_id} - {fullname} has already checked {status.lower()}.")
        message = f"{student_id} - {fullname} has already checked {status.lower()}."
'''


def start_face_recognition():
    check_haarcascadefile()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("TrainingImageLabel/Trainner.yml")

    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    last_seen = {}
    DETECTION_COOLDOWN = 10  # seconds

    while True:
        img = get_current_frame()
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            student_id_pred, confidence = recognizer.predict(gray[y:y+h, x:x+w])

            if confidence < 50:
                student_id = str(student_id_pred)
                now_sec = time.time()

                if student_id in last_seen and now_sec - last_seen[student_id] < DETECTION_COOLDOWN:
                    continue

                student = get_student_info(student_id)
                if student:
                    result_message = auto_attendance_entry(student)
                    print(result_message)
                else:
                    result_message = "Unknown (not found in database)"
                    print(result_message)

                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

                cv2.imshow('Face Recognition', img)
                cv2.waitKey(1000)
                cv2.destroyAllWindows()
                return result_message
            else:
                result_message = "Unknown face"
                print(result_message)
                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)

                cv2.imshow('Face Recognition', img)
                cv2.waitKey(1000)
                cv2.destroyAllWindows()
                return result_message

        cv2.imshow('Face Recognition', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            result_message = "Exited manually"
            break

    cv2.destroyAllWindows()
    return result_message


if __name__ == "__main__":
    start_face_recognition()