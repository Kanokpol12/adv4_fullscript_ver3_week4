import cv2
import numpy as np

# =========================================================
# Step 1: Image I/O (Original Image)
# รับภาพต้นฉบับเข้ามา
# =========================================================
img = cv2.imread('image1.jpg')
original_display = img.copy()

# =========================================================
# Step 2: Grayscale
# ลดทอนสีให้เหลือแค่ความสว่าง
# =========================================================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# =========================================================
# Step 3: Threshold
# แยกวัตถุออกจากพื้นหลังด้วยค่าความสว่าง (ทำให้เป็นขาว-ดำ 100%)
# =========================================================
ret, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV) 
# หมายเหตุ: ใช้ THRESH_BINARY_INV เพราะพื้นหลังมักจะสว่าง (สีขาว) วัตถุมีสี

# =========================================================
# Step 4: Edge Detection (Canny)
# หาเส้นขอบของวัตถุ
# =========================================================
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

# =========================================================
# Step 5: Morphology
# ปรับแต่งเส้นขอบ (เช่น ขยายเส้นขอบให้หนาขึ้นและเชื่อมติดกัน)
# =========================================================
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
morph_edges = cv2.dilate(edges, kernel, iterations=1)

# =========================================================
# Step 6: Contour Detection
# หาโครงร่าง (เส้นรอบรูป) ทั้งหมดที่โปรแกรมจับได้
# =========================================================
contours, _ = cv2.findContours(morph_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_display = img.copy()
# วาดทุก Contour ที่หาเจอด้วยสีน้ำเงิน เพื่อให้เห็นว่าโปรแกรมเจออะไรบ้าง
cv2.drawContours(contour_display, contours, -1, (255, 0, 0), 2)

# =========================================================
# Step 7: Shape Detection (Core Logic ของ Week 4)
# วิเคราะห์รูปร่างจาก Contour ที่หามาได้
# =========================================================
final_result = img.copy()

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 300: # กรอง Noise ทิ้ง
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

    # /////////////// การวาดวงกลม ///////////////
    else:
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        if 0.7 < circularity <= 1.2:
            shape_name = "Circle"
            # วิธีวาดวงกลม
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
# แสดงผลทุก Step พร้อมกัน (โชว์ภาพทีละหน้าต่าง)
# =========================================================
cv2.imshow("Step 1: Original", original_display)
cv2.imshow("Step 2: Grayscale", gray)
cv2.imshow("Step 3: Threshold", thresh)
cv2.imshow("Step 4: Edge Detection (Canny)", edges)
cv2.imshow("Step 5: Morphology (Dilate)", morph_edges)
cv2.imshow("Step 6: Contours Found", contour_display)
cv2.imshow("Step 7: Final Shape Detection", final_result)

cv2.waitKey(0)
cv2.destroyAllWindows()