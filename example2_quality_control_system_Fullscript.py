# 2. ระบบคัดแยกสินค้าหรือตรวจสอบคุณภาพบนสายพาน (Quality Control System):
#    - สมมติว่าโรงงานผลิตกล่องพลาสติกทรงสี่เหลี่ยม กล้องจะส่องดูสินค้าที่ไหลมา (Step 8: Shape_detect_cam.py)
#    - ถ้าระบบพบว่าวัตถุที่ไหลมามีรอยแหว่ง (ขอบไม่ต่อเนื่อง) หรือมุมไม่ครบ 4 มุม (ไม่ใช่ Rectangle) ระบบสามารถสั่งให้แขนกลปัดชิ้นงานนั้นทิ้งในฐานะ "ของเสีย" ได้ทันที

import cv2
import numpy as np

def inspect_product(frame):
    # =========================================================
    # [STEP 2] การลดทอนข้อมูลสี (Grayscale)
    # =========================================================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # (กระบวนการเสริม) ลด Noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # =========================================================
    # [STEP 3] การแยกวัตถุออกจากพื้นหลัง (Threshold) 
    # [STEP 4] การหาเส้นขอบ (Edge Detection)
    # =========================================================
    _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY_INV)
    edges = cv2.Canny(thresh, 50, 150)
    
    # =========================================================
    # [STEP 6] การค้นหาและตีกรอบรูปทรง (Contour Detection)
    # =========================================================
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # ตรวจสอบเฉพาะวัตถุที่มีขนาดใหญ่พอ (ป้องกันฝุ่นหรือ Noise)
        if area > 2000:
            # ประมาณค่าจำนวนมุม
            epsilon = 0.03 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            
            x, y, w, h = cv2.boundingRect(approx)
            
            # =========================================================
            # [STEP 7 & 8] การวิเคราะห์รูปร่างแบบ Real-time (Shape Recognition)
            # เช็คว่ารูปทรงมี 4 มุมหรือไม่
            # =========================================================
            if len(approx) == 4:
                # สินค้าปกติ (มี 4 มุมสมบูรณ์)
                cv2.drawContours(frame, [approx], -1, (0, 255, 0), 3)
                cv2.putText(frame, "PASS (Good Box)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                # สินค้าไม่ได้มาตรฐาน (รอยแหว่ง, มุมหาย, ไม่ใช่สี่เหลี่ยม)
                cv2.drawContours(frame, [approx], -1, (0, 0, 255), 3)
                cv2.putText(frame, "REJECT (Defect!)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                # ในระบบจริง ตรงนี้จะส่งสัญญาณเตือนหรือสั่งแขนกลปัดของทิ้ง

    return frame

# =========================================================
# [STEP 1] พื้นฐานการรับภาพ (I/O)
# =========================================================
cap = cv2.VideoCapture(0) # เปิดกล้อง (หากไม่มีกล้องสามารถเปลี่ยนเป็น 'video.mp4' ได้)

print("Starting Quality Control System... Press 'q' to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = inspect_product(frame)
    cv2.imshow("Quality Control (Conveyor Belt)", result)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
