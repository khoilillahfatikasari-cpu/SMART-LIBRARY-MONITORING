
import cv2

# Membuka kamera utama
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

print("Kamera berhasil terhubung!")
print("Tekan Q untuk menutup kamera.")

while True:
    success, frame = camera.read()

    if not success:
        print("Gagal membaca gambar dari kamera.")
        break

    cv2.imshow("SMART LIBRARY - CAMERA TEST", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
