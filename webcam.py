import cv2
from ultralytics import YOLO
import time
import os

# 1. Cấu hình ban đầu
MODEL_PATH = 'yolov12n.pt'
CONF_THRESHOLD = 0.25

# Kiểm tra file não bộ
if not os.path.exists(MODEL_PATH):
    print(f"❌ Lỗi: Không tìm thấy file {MODEL_PATH} trong thư mục!")
    exit()

# 2. Khởi tạo mô hình
print("⏳ Đang nạp mô hình YOLOv12... Lương đợi xíu nhé!")
model = YOLO(MODEL_PATH)

# 3. Mở Webcam với DirectShow (CAP_DSHOW) để ổn định trên Windows
# Nếu không lên, thử đổi số 0 thành số 1
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Thiết lập độ phân giải chuẩn để máy LOQ chạy mượt (640x480)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Lỗi: Không thể truy cập Webcam. Hãy tắt các app khác đang dùng Cam!")
    exit()

print("✅ Đã kết nối Webcam thành công!")
print("💡 MẸO: Nhấn phím 'Q' trên bàn phím để TẮT chương trình một cách an toàn.")

# 4. Vòng lặp nhận diện
while True:
    start_time = time.time()
    
    success, frame = cap.read()
    if not success:
        print("❌ Lỗi: Mất kết nối với Webcam.")
        break

    # Chạy nhận diện (Xóa classes=[0] để nhận diện tất cả 80 loại vật thể)
    results = model.predict(source=frame, conf=CONF_THRESHOLD, device='cpu', verbose=False)

    # Vẽ kết quả lên frame
    annotated_frame = results[0].plot()

    # Tính và hiển thị FPS
    fps = 1 / (time.time() - start_time)
    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Hiển thị cửa sổ
    cv2.imshow("YOLOv12 Real-time Demo - Luong HUIT", annotated_frame)

    # Thoát khi nhấn phím 'q' (CHỈ nhấn q, đừng nhấn X trên cửa sổ)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Đang đóng chương trình và trả lại Webcam...")
        break

# 5. GIẢI PHÓNG TÀI NGUYÊN (Cực kỳ quan trọng để không bị xung đột)
cap.release()
cv2.destroyAllWindows()
print("✅ Đã dọn dẹp xong. Lương có thể chạy lại file mới ngay bây giờ!")