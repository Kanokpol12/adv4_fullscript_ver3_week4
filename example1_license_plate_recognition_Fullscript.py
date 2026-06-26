# 1. ระบบตรวจจับป้ายทะเบียนรถยนต์ (License Plate Recognition):
#    - ใช้ภาพจากกล้อง (Step 1) -> ทำ Grayscale และ Threshold (Step 2-3) -> หาขอบเพื่อดูกรอบสี่เหลี่ยมของป้ายทะเบียน (Step 4, 6, 7) -> ครอปภาพเฉพาะในกรอบส่งไปอ่านตัวเลข

import cv2
import numpy as np

def detect_license_plate(frame):
    # =========================================================
    # [STEP 2] การลดทอนข้อมูลสี (Grayscale)
    # =========================================================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # (กระบวนการเสริม) ลด Noise ช่วยให้หาขอบแม่นยำขึ้น
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    
    # =========================================================
    # [STEP 4] การหาเส้นขอบ (Edge Detection)
    # =========================================================
    edges = cv2.Canny(blur, 30, 200)
    
    # =========================================================
    # [STEP 6] การค้นหาและตีกรอบรูปทรง (Contour Detection)
    # =========================================================
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # เรียงลำดับ Contour ตามขนาดพื้นที่ จากใหญ่ไปเล็ก (เอาเฉพาะที่ใหญ่ที่สุด 10 อัน)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    plate_contour = None
    
    # =========================================================
    # [STEP 7] การวิเคราะห์และแยกแยะรูปร่าง (Shape Recognition)
    # =========================================================
    for c in contours:
        # ประมาณค่ารูปร่างเพื่อลดความซับซ้อนของเส้นรอบรูป
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * peri, True)
        
        # ถ้ารูปร่างมี 4 มุม (สี่เหลี่ยม) เราจะสันนิษฐานว่าเป็นป้ายทะเบียน
        if len(approx) == 4:
            plate_contour = approx
            break
            
    if plate_contour is not None:
        # หากรอบของป้ายทะเบียน (Bounding Box)
        x, y, w, h = cv2.boundingRect(plate_contour)
        aspect_ratio = w / float(h)
        
        # ป้ายทะเบียนส่วนใหญ่จะเป็นสี่เหลี่ยมผืนผ้าแนวนอน (เช็คอัตราส่วนความกว้างต่อความสูง)
        if 2.0 < aspect_ratio < 6.0: 
            # วาดกรอบสี่เหลี่ยมสีเขียว
            cv2.drawContours(frame, [plate_contour], -1, (0, 255, 0), 3)
            cv2.putText(frame, "License Plate", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # (ส่วนเสริม) ครอปรูปป้ายทะเบียนออกมาเพื่อส่งให้ OCR อ่านตัวเลข
            # plate_img = frame[y:y+h, x:x+w]
            # cv2.imshow("Cropped Plate", plate_img)

    return frame

# =========================================================
# [STEP 1] พื้นฐานการรับภาพ (I/O)
# =========================================================
cap = cv2.VideoCapture(0) # เปิดกล้อง (หากไม่มีกล้องสามารถเปลี่ยนเป็น 'video.mp4' ได้)

print("Starting License Plate Recognition... Press 'q' to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    result = detect_license_plate(frame)
    cv2.imshow('License Plate Detection', result)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
