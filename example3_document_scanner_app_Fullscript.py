# 3. แอปพลิเคชันสแกนเอกสาร (Document Scanner App แบบ CamScanner):
#    - เมื่อผู้ใช้เอากล้องมือถือส่องไปที่กระดาษ (Step 1) ระบบจะหาขอบ (Step 4) และหารูปทรงกระดาษที่เป็นสี่เหลี่ยม (Step 7: 4 มุม) แล้ววาดกรอบไฮไลท์ให้ผู้ใช้เห็นว่าเอกสารอยู่ตรงไหนก่อนที่จะกดถ่ายภาพ

import cv2
import numpy as np

def detect_document(frame):
    # =========================================================
    # [STEP 2] การลดทอนข้อมูลสี (Grayscale)
    # =========================================================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0) # ลด Noise
    
    # =========================================================
    # [STEP 4] การหาเส้นขอบ (Edge Detection)
    # =========================================================
    edges = cv2.Canny(blurred, 50, 150)
    
    # =========================================================
    # [STEP 6] การค้นหาและตีกรอบรูปทรง (Contour Detection)
    # =========================================================
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    # เรียงลำดับพื้นที่เพื่อหากระดาษที่ใหญ่ที่สุดในกล้อง
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    doc_contour = None
    
    # =========================================================
    # [STEP 7] การวิเคราะห์และแยกแยะรูปร่าง (Shape Recognition)
    # หารูปทรง 4 มุมที่เป็นกระดาษ
    # =========================================================
    for cnt in contours:
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        
        if len(approx) == 4:
            doc_contour = approx
            break
            
    # ถ้าเจอกระดาษ ให้ทำการไฮไลท์
    if doc_contour is not None:
        # วาดเส้นขอบไฮไลท์สีฟ้า
        cv2.drawContours(frame, [doc_contour], -1, (255, 200, 0), 3)
        
        # วาดจุดวงกลมเน้นที่มุมกระดาษทั้ง 4 ด้าน
        for point in doc_contour:
            x, y = point[0]
            cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
            
        cv2.putText(frame, "Document Detected - Press 's' to Capture", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

    return frame, doc_contour

# =========================================================
# [STEP 1] พื้นฐานการรับภาพ (I/O)
# =========================================================
cap = cv2.VideoCapture(0)

print("Starting Document Scanner... Press 's' to Capture, 'q' to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # สร้างภาพ copy ส่งไปให้ฟังก์ชัน เพื่อไม่ให้ภาพต้นฉบับถูกเขียนทับหมด
    result_frame, document_pts = detect_document(frame.copy())
    
    cv2.imshow("Document Scanner (CamScanner Style)", result_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # เมื่อผู้ใช้กด s เพื่อแสกนเอกสาร
        if document_pts is not None:
            print("Captured! (รูปภาพถูกเซฟแล้ว)")
            cv2.imwrite("captured_document.jpg", frame)
            
            # โชว์รูปที่จับได้ชั่วคราว
            cv2.imshow("Captured Document", frame)
            cv2.waitKey(2000) # โชว์ 2 วินาทีแล้วปิดไป

cap.release()
cv2.destroyAllWindows()
