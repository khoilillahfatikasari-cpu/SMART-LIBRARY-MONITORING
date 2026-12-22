
import cv2
from ultralytics import YOLO

# Memuat model YOLO
print("Memuat model YOLO...")
model = YOLO("yolo11n.pt")

# Membuka kamera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

print("Sistem deteksi manusia aktif!")
print("Tekan Q untuk keluar.")

while True:
    success, frame = camera.read()

    if not success:
        print("Gagal membaca kamera.")
        break

    # Deteksi khusus manusia (class 0)
    results = model.predict(
        source=frame,
        classes=[0],
        conf=0.45,
        verbose=False
    )

    # Menggambar hasil deteksi
    output = results[0].plot()

    # Menghitung manusia yang terdeteksi
    total_people = len(results[0].boxes)

    cv2.putText(
        output,
        f"Jumlah Manusia: {total_people}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("SMART LIBRARY - HUMAN DETECTION", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
