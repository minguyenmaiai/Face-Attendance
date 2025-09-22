import cv2
import os
import uuid
from db import get_students_connection
import numpy as np
from PIL import Image
from camera_handler import get_current_frame

# Đảm bảo thư mục tồn tại, nếu chưa thì taạo mới
def assure_path_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Đảm bảo có file haarcascade
def check_haarcascadefile():
    if not os.path.isfile("haarcascade_frontalface_default.xml"):
        print(" Haar Cascade file missing.")
        exit()

# Đọc ảnh trong thư mục, tách ID từ ảnh trả về danh sách khuôn mặt dạng numpy và danh sách ID
def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)] #Lấy đầy đủ đường dẫn tới từng file ảnh trong thư mục path
    faces = []
    Ids = []

    for imagePath in imagePaths:
        try:
            pilImage = Image.open(imagePath).convert('L') #Chuyển ảnh xam
            imageNp = np.array(pilImage, 'uint8') # Chuyển sang kiểu Numpy
            filename = os.path.basename(imagePath) # Tách tên file ảnh → ví dụ John.2023001.3.jpg
            parts = filename.split(".") # parts = ['John', '2023001', '3', 'jpg']

            if len(parts) >= 3:
                ID = int(parts[1])  # Lấy student_id từ vị trí thứ 2
                faces.append(imageNp) #Gán ảnh vào faces[], ID vào Ids[]
                Ids.append(ID)
            else:
                print(f" Tên ảnh không hợp lệ: {filename}")
        except Exception as e:
            print(f" Lỗi khi xử lý ảnh {imagePath}: {e}")

    return faces, Ids

def TrainImages():
    assure_path_exists("TrainingImageLabel/")
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create() # Gọi mô hình LBPH
    except AttributeError:
        print(" You need opencv-contrib-python!") # chưa cài thư viện
        return

    faces, Ids = getImagesAndLabels("TrainingImage") # Gọi hàm trả danh sách khuôn mặt và ID
    if len(faces) == 0:
        print(" No training images.")
        return

    recognizer.train(faces, np.array(Ids)) # Tiến hành huấn luyện mô hình LBPH, tìm đặc trưng riêng sau đó dán nhãn
    recognizer.save("TrainingImageLabel/Trainner.yml") # Lưu file đã huấn luyện
    print(" Model trained and saved. Total students:", len(set(Ids))) # Hàm set loại bỏ id trùng

# Chụp ảnh & lưu dữ liệu
def TakeImages(data):
    check_haarcascadefile()
    assure_path_exists("TrainingImage/")
    assure_path_exists("Uploads/")

    student_id = data.get("student_id") # lấy dữ liệu của sinh viên từ một biến data
    fullname = data.get("fullname")
    gender = data.get("gender")
    position = data.get("position")
    department = data.get("department")
    email = data.get("email")
    phone_number = data.get("phone_number")

    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml") # Hàm phát hiện khuôn mặt
    sampleNum = 0
    avatar_filename = None # Khởi tạo biến
    print("Camera đã mở")

    while True:
        frame = get_current_frame()
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5) #Kq faces là ds các HCN có toạ độ x,y,w,h

        for (x, y, w, h) in faces:
            sampleNum += 1
            face_gray = gray[y:y + h, x:x + w] #Cắt vùng khuôn mặt từ ảnh xám (gray),tức chỉ lấy phần khuôn mặt→bỏ đi phần nền.
            filename_train = f"{fullname}.{student_id}.{sampleNum}.jpg" # Đặt tên file theo dạng
            cv2.imwrite(os.path.join("TrainingImage", filename_train), face_gray) # Lưu ảnh xám

            if sampleNum == 1:
                pad = int(0.5 * h) # Thêm khoảng trống xung quanh khuôn mặt (padding) để ảnh nhìn tự nhiên hơn.
                x1 = max(x - pad, 0)
                y1 = max(y - pad, 0)
                H, W = frame.shape[:2]
                x2 = min(x + w + pad, W)
                y2 = min(y + h + pad, H)
                color_face = frame[y1:y2, x1:x2] # Cắt ảnh
                avatar_filename = f"{student_id}_{uuid.uuid4().hex}.jpg" # tạo tên file ngẫu nhiên duy nhất.
                avatar_url = f"http://192.168.1.164:5050/images/{avatar_filename}"  # Thay đúng IP máy Windows
                avatar_path = os.path.join("Uploads", avatar_filename)
                cv2.imwrite(avatar_path, color_face)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.imshow("Capturing Face", frame)

        if cv2.waitKey(100) & 0xFF == ord('q') or sampleNum >= 30:
            break

    cv2.destroyAllWindows()

    try:
        conn = get_students_connection() #Tạo kết nối đến cơ sở dữ liệu sinh viên
        cursor = conn.cursor() # Tạo một con trỏ (cursor) để thao tác với cơ sở dữ liệu
        cursor.execute("""
            INSERT INTO students 
            (student_id, fullname, gender, position, department, email, phone_number, photo_url)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            student_id, fullname, gender, position, department,
            email, phone_number, avatar_url
        )) # Chạy lệnh INSERT INTO
        conn.commit() # ghi dữ liệu thật sự vào DataBase
        print(f" Student {fullname} saved with avatar {avatar_filename}")
        message = f"Đã lưu {fullname} thành công!"
    except Exception as e:
        print(f" MySQL error: {e}")
        message = f"Lỗi lưu {fullname}: {e}"
    finally:
        conn.close()

    # Gọi huấn luyện sau khi chụp xong
    print("Đang huấn luyện mô hình nhận diện khuôn mặt...")
    TrainImages()
    return message
