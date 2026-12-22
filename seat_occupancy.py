
import cv2
from ultralytics import YOLO

# ==========================================
# 1. MEMUAT MODEL YOLO
# ==========================================

print("Memuat model YOLO...")
model = YOLO("yolo11n.pt")

# ==========================================
# 2. MEMBACA GAMBAR
# ==========================================

image = cv2.imread("screenshots/library_area.jpg")

if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# ==========================================
# 3. MEMILIH AREA KURSI SECARA MANUAL
# ==========================================

seats = []

jumlah_kursi = 3

print("\nPILIH AREA DUDUKAN KURSI")
print("Drag mouse untuk membuat kotak.")
print("Tekan ENTER atau SPACE untuk menyimpan pilihan.")
print("Tekan ESC jika ingin membatalkan.\n")

for i in range(jumlah_kursi):

    print(f"Pilih area kursi {i+1}")

    roi = cv2.selectROI(
        f"Pilih Kursi {i+1}",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyWindow(f"Pilih Kursi {i+1}")

    x, y, w, h = roi

    if w == 0 or h == 0:
        print("Pemilihan area dibatalkan.")
        exit()

    seats.append((x, y, x + w, y + h))

print("\nSemua area kursi berhasil dipilih!")

# ==========================================
# 4. DETEKSI MANUSIA DENGAN YOLO
# ==========================================

results = model.predict(
    source=image,
    classes=[0],
    conf=0.20,
    verbose=False
)

people = []

for box in results[0].boxes:

    x1, y1, x2, y2 = map(
        int,
        box.xyxy[0].tolist()
    )

    people.append((x1, y1, x2, y2))

# ==========================================
# 5. MEMBUAT GAMBAR HASIL
# ==========================================

output = image.copy()

occupied = 0
empty = 0

# ==========================================
# 6. MENAMPILKAN DETEKSI MANUSIA
# ==========================================

for i, person in enumerate(people):

    px1, py1, px2, py2 = person

    cv2.rectangle(
        output,
        (px1, py1),
        (px2, py2),
        (255, 0, 0),
        2
    )

    cv2.putText(
        output,
        f"PERSON {i+1}",
        (px1, max(20, py1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 0, 0),
        2
    )

# ==========================================
# 7. ANALISIS OKUPANSI SETIAP KURSI
# ==========================================

for i, seat in enumerate(seats):

    sx1, sy1, sx2, sy2 = seat

    seat_area = max(
        1,
        (sx2 - sx1) * (sy2 - sy1)
    )

    is_occupied = False

    for person in people:

        px1, py1, px2, py2 = person

        # Fokus pada bagian bawah tubuh manusia
        lower_y1 = py1 + int((py2 - py1) * 0.45)

        # Menghitung irisan area manusia dan kursi
        overlap_x = max(
            0,
            min(sx2, px2) - max(sx1, px1)
        )

        overlap_y = max(
            0,
            min(sy2, py2) - max(sy1, lower_y1)
        )

        overlap_area = overlap_x * overlap_y

        overlap_ratio = overlap_area / seat_area

        # Ambang batas irisan
        if overlap_ratio > 0.08:
            is_occupied = True
            break

    # Menentukan status kursi
    if is_occupied:

        occupied += 1
        color = (0, 0, 255)
        status = "TERISI"

    else:

        empty += 1
        color = (0, 255, 0)
        status = "KOSONG"

    # Menggambar area ROI kursi
    cv2.rectangle(
        output,
        (sx1, sy1),
        (sx2, sy2),
        color,
        3
    )

    # Menampilkan status kursi
    cv2.putText(
        output,
        f"KURSI {i+1}: {status}",
        (sx1, max(20, sy1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

# ==========================================
# 8. MENGHITUNG PERSENTASE OKUPANSI
# ==========================================

total = len(seats)

percentage = (
    occupied / total * 100
    if total > 0
    else 0
)

# ==========================================
# 9. MENAMPILKAN HASIL DI TERMINAL
# ==========================================

print("\n================================")
print(" SMART LIBRARY SPACE MONITORING")
print("================================")
print("Jumlah manusia :", len(people))
print("Jumlah kursi   :", total)
print("Kursi terisi   :", occupied)
print("Kursi kosong   :", empty)
print("Okupansi       :", f"{percentage:.1f}%")
print("================================")

# ==========================================
# 10. MENAMPILKAN HASIL VISUAL
# ==========================================

cv2.imshow(
    "SMART LIBRARY - ROI SEAT OCCUPANCY",
    output
)

print("\nTekan Q untuk keluar.")

while True:

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
