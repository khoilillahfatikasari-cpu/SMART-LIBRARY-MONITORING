
import cv2
from ultralytics import YOLO

# Memuat model YOLO
print("Memuat model YOLO...")
model = YOLO("yolo11n.pt")

# Membaca gambar
image_path = "screenshots/library_area.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# Deteksi manusia
results = model.predict(
    source=image,
    classes=[0],
    conf=0.35,
    verbose=False
)

# Menggambar hasil deteksi
output = results[0].plot()

# Menghitung jumlah manusia
total_people = len(results[0].boxes)

print("Jumlah manusia terdeteksi:", total_people)

# Menampilkan hasil
cv2.imshow("SMART LIBRARY - IMAGE DETECTION", output)

print("Tekan Q untuk menutup gambar.")

cv2.waitKey(0)
cv2.destroyAllWindows()
