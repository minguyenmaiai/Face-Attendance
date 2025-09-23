# Face Recognition Attendance System

This project implements a **Face Recognition-based Attendance System** using **Python, OpenCV, and face_recognition**.  
It automatically detects and recognizes faces in real time, then records check-in/check-out information to a database.  

---

## Workflow

1. **Face Detection**  
   - Detects faces from the video stream using OpenCV Haar Cascade or DNN.  

2. **Face Recognition & Matching**  
   - Extracts face embeddings with `face_recognition` or a pre-trained model.  
   - Compares the detected face with the registered database.  

3. **Authentication & Attendance Logging**  
   - If a match is found, the system verifies the identity and logs the attendance time.  
   - Data is stored in **SQL/Google Sheets** and visualized on the **Dashboard**.  

---

## 🔹 Key Features
- Real-time **face detection and recognition** via camera.  
- Easy **enrollment and removal** of faces.  
- Automated **attendance management**: check-in, check-out, late arrivals, early leaves.  
- Integrated with **Database + Dashboard** for reporting and analytics.  
