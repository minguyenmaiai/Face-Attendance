from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask import Response
import os
from take_images import TakeImages
from delete_images import delete_avatar_image, delete_training_images
from camera_handler import get_current_frame
from Attendance import start_face_recognition
import threading
import cv2

# ========= Khởi tạo Flask server + CORS ==============
app = Flask(__name__)
CORS(app) # cho phép web frontend khác domain gọi API Flask

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "Uploads")
TRAIN_FOLDER = 'TrainingImage'  # Thư mục chứa folder theo student_id

# Biến toàn cục
capturing_data = {} # data tu frontend
is_streaming = False # Check data co dang stream hay khong
is_previewing = False  #  Cờ bật/tắt preview imshow cho người đăng ký

# Kiểm tra server
@app.route('/', methods=['GET'])
def home():
    return "<h3> Flask server is running!</h3>"

@app.route('/start-stream', methods=['POST']) # nhan API POST tu frontend
def start_stream():
    global capturing_data , is_streaming, is_previewing
    capturing_data = request.get_json()
    is_streaming = True
    is_previewing = True  # Bắt đầu hiển thị preview
    print("Đã nhận thông tin sinh viên:", capturing_data )

    # Bắt đầu preview camera tại local cho người đăng ký
    threading.Thread(target=show_preview_for_user, daemon=True).start()

    return jsonify({"message": "Đã bật camera stream"}), 200

@app.route('/take-image', methods=['POST']) # nhan API tu frontend
def take_image():
    global capturing_data , is_previewing

    if not capturing_data or not is_streaming:
        return jsonify({"error": " Chưa có dữ liệu hoặc camera chưa bật"}), 400

    print(" Nhận lệnh chụp từ web.")
    is_previewing = False  # Tắt preview trước khi chụp
    msg = TakeImages(capturing_data)
    return jsonify({"message": msg}), 200

@app.route('/video_feed') #server gui stream video
def video_feed():
    def generate_frames(): # ma hoa frame sang dinh dang JPG
        while is_streaming:
            frame = get_current_frame()
            if frame is None:
                continue
            _, buffer = cv2.imencode('.jpg', frame) # Mã hóa ảnh từ NumPyarray thành ảnh jpg dưới dạng nhị phân (bytes)
            yield (b'--frame\r\n' #tra data ve 1 cach lien tuc, 
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


def show_preview_for_user(): # Hien thi camera review
    global is_previewing
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    while is_streaming and is_previewing:
        frame = get_current_frame()
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow(" Camera Preview ", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Người dùng đã tắt cửa sổ preview.")
            is_previewing = False
            break

    cv2.destroyWindow(" Camera Preview ")


# Trả ảnh đại diện từ thư mục Uploads
@app.route('/images/<filename>', methods=['GET'])
def serve_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

#  Xoá ảnh của nhân viên
@app.route('/api/students/<int:student_id>/images', methods=['DELETE'])
def delete_student_image(student_id):
    filename = request.args.get('avatar')
    if not filename:
        return jsonify({'error': 'Thiếu tên file ảnh'}), 400

    response = {
        'student_id': student_id,
        'filename': filename
    }

    # Xoá avatar
    avatar_result = delete_avatar_image(filename, UPLOAD_FOLDER)
    response.update(avatar_result)

    # Xoá ảnh khuôn mặt training
    training_result = delete_training_images(student_id, TRAIN_FOLDER)
    response.update(training_result)

    return jsonify(response), 200


# ======================= TKINTER GUI =======================
import tkinter as tk
from tkinter import ttk
import datetime
import time
import threading
from db import get_students_connection
from Attendance import start_face_recognition


def tick():
    time_string = time.strftime('%H:%M:%S')
    clock.config(text=time_string)  # Cập nhật lên label
    clock.after(1000, tick)

# Hiển thị thông báo
def show_message(msg, color="white"): # msg: Nội dung thông báo muốn hiển thị (chuỗi)
    message_label.config(text=msg, fg=color) # Cập nhật thuộc tính của nhãn message_label trên giao diện


# Load dữ liệu điểm danh từ SQL vào TreeView
def load_attendance_to_treeview():
    # Xoá tất cả các dòng cũ trong TreeView
    for item in tv.get_children():
        tv.delete(item)

    conn = get_students_connection()
    cursor = conn.cursor()

    today = datetime.datetime.now().strftime("%d%m%Y")
    today_display = datetime.datetime.now().strftime("%d-%m-%Y")
    table_name = f"attendance_{today}"

    try:
        cursor.execute(f"SELECT student_id, fullname, time_in, time_out FROM {table_name}")
        rows = cursor.fetchall() # trả về danh sách tất cả các dòng kết quả

        for row in rows:
            student_id = row[0]
            name = row[1]
            time_in = row[2] if row[2] else ""
            time_out = row[3] if row[3] else ""
            tv.insert('', 'end', text=student_id, values=(name, today_display, time_in, time_out))
    except Exception as e:
        show_message(f" Cannot query table {table_name}: {e}", "red")

    conn.close()


def attendance():
    threading.Thread(target=run_attendance, daemon=True).start()

def run_attendance():
    result_message = start_face_recognition()
    show_message(result_message,"red")
    load_attendance_to_treeview()


# === Giao diện chính ===
window = tk.Tk()
window.title("Attendance System")
window.geometry("1200x650")
window.configure(bg="#1e1e2f")
window.resizable(False, False)

# Tiêu đề
title = tk.Label(window, text=" Face Recognition Attendance System",
                 fg="white", bg="#1e1e2f", font=("Segoe UI", 26, "bold"))
title.pack(pady=(25, 10))

# Ngày giờ Tạo một Frame vùng con trong cửa sổ window
top_frame = tk.Frame(window, bg="#1e1e2f")
top_frame.pack()

#Tạo label hiển thị ngày
today_display = datetime.datetime.now().strftime("%d-%m-%Y")
date_label = tk.Label(top_frame, text=today_display + "   |   ",
                      fg="orange", bg="#1e1e2f", font=("Segoe UI", 18))
date_label.pack(side=tk.LEFT)

clock = tk.Label(top_frame, fg="orange", bg="#1e1e2f", font=("Segoe UI", 18))
clock.pack(side=tk.LEFT)
tick()

# Thông báo trạng thái
message_label = tk.Label(window, text="", fg="white", bg="#1e1e2f", font=("Segoe UI", 14))
message_label.pack(pady=(10, 0))

# Khung chính
main_frame = tk.Frame(window, bg="#f0f4f7", width=1100, height=440)
main_frame.pack(pady=30)
main_frame.pack_propagate(False) # Ngăn main_frame tự động thay đổi kích thước theo nội dung bên trong

# === Panel trái ===
left_panel = tk.Frame(main_frame, bg="#f0f4f7", width=400, height=400)
left_panel.pack(side=tk.LEFT, padx=(20, 10), pady=20)
left_panel.pack_propagate(False)

panel_title = tk.Label(left_panel, text="Attendance Panel",
                       bg="#3ece48", fg="white", anchor="w",
                       font=("Segoe UI", 15, "bold"))
panel_title.pack(fill='x')

# Nút điểm danh
btn_attend = tk.Button(left_panel, text="  Take Attendance",
                       font=("Segoe UI", 14, "bold"), bg="#fdd835", fg="black",
                       activebackground="white", width=25, height=2,
                       relief="raised", bd=3,
                       command=attendance)
btn_attend.pack(pady=(80, 20))

# Nút thoát
btn_quit = tk.Button(left_panel, text="  Quit",
                     font=("Segoe UI", 13, "bold"), bg="#e53935", fg="white",
                     activebackground="white", width=25, height=2,
                     relief="raised", bd=3, command=window.destroy)
btn_quit.pack()

# === Panel phải (TreeView) ===
right_panel = tk.Frame(main_frame, bg="#f0f4f7", width=650, height=400)
right_panel.pack(side=tk.RIGHT, padx=(10, 20), pady=20)
right_panel.pack_propagate(False)

tv = ttk.Treeview(right_panel, height=15, columns=('name', 'date', 'time_in', 'time_out'))
tv.column('#0', width=80, anchor='center')
tv.column('name', width=140, anchor='center')
tv.column('date', width=120, anchor='center')
tv.column('time_in', width=120, anchor='center')
tv.column('time_out', width=120, anchor='center')

tv.heading('#0', text='ID')
tv.heading('name', text='NAME')
tv.heading('date', text='DATE')
tv.heading('time_in', text='TIME IN')
tv.heading('time_out', text='TIME OUT')
tv.pack(side=tk.LEFT, fill='both', expand=True, pady=10)

scroll = ttk.Scrollbar(right_panel, orient='vertical', command=tv.yview)
scroll.pack(side=tk.RIGHT, fill='y')
tv.configure(yscrollcommand=scroll.set)

# === Load dữ liệu điểm danh khi mở app ===
load_attendance_to_treeview()

# ====== KHỞI ĐỘNG FLASK + TKINTER ===============
def run_flask():
    app.run(host="0.0.0.0", port=5050, debug=False)

# Khởi động Flask trong luồng riêng
threading.Thread(target=run_flask, daemon=True).start()

# Chạy GUI
window.mainloop()