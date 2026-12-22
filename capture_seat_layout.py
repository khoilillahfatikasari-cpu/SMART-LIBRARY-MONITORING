
import cv2
import os

# Membuat folder screenshots
os.makedirs("screenshots", exist_ok=True)

# Membuka kamera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

print("Kamera aktif!")
print("Tekan S untuk mengambil gambar.")
print("Tekan Q untuk keluar.")

while True:
    success, frame = camera.read()

    if not success:
        print("Gagal mengambil gambar.")
        break

    cv2.imshow("SEAT LAYOUT CAPTURE", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        file_path = "screenshots/library_area.jpg"
        cv2.imwrite(file_path, frame)
        print("Gambar berhasil disimpan:", file_path)

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
