
import cv2
from ultralytics import YOLO

print("Memuat model YOLO...")
model = YOLO("yolo11n.pt")

# Membaca gambar perpustakaan
image_path = "screenshots/library_area.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# COCO class:
# 0 = person
# 56 = chair
results = model.predict(
    source=image,
    classes=[0, 56],
    conf=0.20,
    verbose=False
)

# Mengambil hasil deteksi
boxes = results[0].boxes

total_people = 0
total_chairs = 0

for box in boxes:
    class_id = int(box.cls[0])

    if class_id == 0:
        total_people += 1
    elif class_id == 56:
        total_chairs += 1

# Menggambar kotak deteksi
output = results[0].plot()

print("--------------------------------")
print("SMART LIBRARY OBJECT DETECTION")
print("--------------------------------")
print("Jumlah manusia :", total_people)
print("Jumlah kursi   :", total_chairs)
print("--------------------------------")

cv2.imshow("SMART LIBRARY - PERSON & CHAIR", output)

print("Tekan Q untuk keluar.")
cv2.waitKey(0)
cv2.destroyAllWindows()
