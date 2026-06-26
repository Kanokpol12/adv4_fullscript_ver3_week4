import cv2
import numpy as np

# =========================================================
# Step 1: Image I/O (เปิดกล้อง Webcam)
# =========================================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Starting Real-time Shape Detection... Press 'q' to exit.")

while True:
    ret, img = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
        
    original_display = img.copy()

    # =========================================================
    # Step 2: Grayscale
    # =========================================================
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # =========================================================
    # Step 3: Threshold
    # =========================================================
    # หมายเหตุ: สำหรับกล้อง ค่า Threshold จะอ่อนไหวต่อแสงสว่างของห้องมาก
    # จึงดึงมาให้ดูเป็นตัวอย่าง แต่เราจะใช้เส้นขอบจาก Canny เป็นหลักในการทำงาน
    ret, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV) 

    # =========================================================
    # Step 4: Edge Detection (Canny)
    # =========================================================
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # =========================================================
    # Step 5: Morphology
    # =========================================================
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph_edges = cv2.dilate(edges, kernel, iterations=1)

    # =========================================================
    # Step 6: Contour Detection
    # =========================================================
    contours, _ = cv2.findContours(morph_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_display = img.copy()
    cv2.drawContours(contour_display, contours, -1, (0, 0, 255), 2)

    # =========================================================
    # Step 7: Shape Detection
    # =========================================================
    final_result = img.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # ปรับเพิ่มพื้นที่เป็น 500 สำหรับกล้อง เพื่อลดการกะพริบจาก Noise เล็กๆ
        if area < 500: 
            continue

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)
        Shape = len(approx)
        x, y, w, h = cv2.boundingRect(approx)

        shape_name = "Unknown"

        if Shape == 3:
            shape_name = "Triangle"
            cv2.drawContours(final_result, [approx], -1, (0, 255, 0), 2)

        elif Shape == 4:
            aspect_ratio = float(w) / h
            if 0.95 <= aspect_ratio <= 1.05:
                shape_name = "Square"
            else:
                shape_name = "Rectangle"
            cv2.drawContours(final_result, [approx], -1, (0, 255, 0), 2)

        else:
            circularity = 4 * np.pi * (area / (perimeter * perimeter))
            if 0.7 < circularity <= 1.2:
                shape_name = "Circle"
                (x_center, y_center), radius = cv2.minEnclosingCircle(cnt)
                center = (int(x_center), int(y_center))
                radius = int(radius)
                cv2.circle(final_result, center, radius, (0, 255, 0), 2)
            else:
                cv2.drawContours(final_result, [approx], -1, (0, 255, 0), 2)

        # วางชื่อรูปร่าง
        cv2.putText(final_result, shape_name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)

    # =========================================================
    # แสดงผล
    # =========================================================
    # สำหรับการใช้กล้อง การเปิดทุกหน้าต่างพร้อมกัน 7 บานอาจจะทำให้วิดีโอกระตุกได้ 
   
    # (หากต้องการดู Step อื่น สามารถเอาเครื่องหมาย # ด้านล่างออกได้เลย)
    
    # cv2.imshow("Step 1: Original", original_display)
    # cv2.imshow("Step 2: Grayscale", gray)
    # cv2.imshow("Step 3: Threshold", thresh)
    cv2.imshow("Step 4: Edge Detection (Canny)", edges)
    # cv2.imshow("Step 5: Morphology (Dilate)", morph_edges)
    # cv2.imshow("Step 6: Contours Found", contour_display)
    cv2.imshow("Step 7: Final Shape Detection (Cam)", final_result)

    # กดปุ่ม 'q' บนคีย์บอร์ดเพื่อออกจากโปรแกรม
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
