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

## Key Features
- Real-time **face detection and recognition** via camera.  
- Easy **enrollment and removal** of faces.  
- Automated **attendance management**: check-in, check-out, late arrivals, early leaves.  
- Integrated with **Database + Dashboard** for reporting and analytics.

---
  ## Attendance Workflow

- User clicks **Take Attendance** → Camera turns on.  
- The system recognizes faces in real time:  
  - If recognized → Shows the user’s name, logs data to **Google Sheets** and **SQL Server**.  
  - If not recognized → Displays **"Unknown"**.  
- The attendance table updates automatically with **ID, Name, Date, Time In, Time Out**.  

### Example Screens

- **Main Interface:**  
![Attendance UI](https://github.com/minguyenmaiai/Face-Attendance/blob/8ffa367d5503719338030e89f3d41ce7a7259c75/Picture10.png)

- **Face Recognition:**  
![Camera Face Recognition](https://github.com/minguyenmaiai/Face-Attendance/blob/8ffa367d5503719338030e89f3d41ce7a7259c75/Picture11.png)

- **Updated Attendance Table:**  
![Attendance Table](https://github.com/minguyenmaiai/Face-Attendance/blob/8ffa367d5503719338030e89f3d41ce7a7259c75/Picture12.png)
