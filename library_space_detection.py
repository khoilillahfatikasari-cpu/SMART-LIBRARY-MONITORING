
import cv2
import os
from ultralytics import YOLO

# ==================================================
# 1. KONFIGURASI SISTEM
# ==================================================

print("==========================================")
print("       SMART LIBRARY V2")
print("==========================================")

MODEL_PATH = "yolo11n.pt"

IMAGE_CHAIR = "dataset/kursi/foto_kursi.jpeg"
IMAGE_FLOOR = "dataset/lesehan/foto_lesehan.jpeg"

RESULT_DIR = "results"

CONFIDENCE = 0.25
IMAGE_SIZE = 1280

# Ukuran maksimal tampilan ROI
MAX_WIDTH = 1200
MAX_HEIGHT = 750

# Ambang irisan manusia dengan ROI kursi
CHAIR_OVERLAP_THRESHOLD = 0.15

os.makedirs(RESULT_DIR, exist_ok=True)


# ==================================================
# 2. MEMUAT MODEL YOLO
# ==================================================

print("\nMemuat model YOLO...")

model = YOLO(MODEL_PATH)

print("Model berhasil dimuat!")


# ==================================================
# 3. FUNGSI MENGATUR UKURAN GAMBAR
# ==================================================

def resize_for_display(image):

    height, width = image.shape[:2]

    scale = min(
        MAX_WIDTH / width,
        MAX_HEIGHT / height,
        1.0
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


# ==================================================
# 4. FUNGSI MEMILIH ROI
# ==================================================

def select_areas(image, window_name, area_type):

    areas = []

    display_image, scale = resize_for_display(image)

    print("\n==========================================")
    print("PEMILIHAN AREA:", area_type.upper())
    print("==========================================")

    print("Drag mouse untuk membuat kotak.")
    print("ENTER / SPACE = simpan area.")
    print("C = selesai memilih area.")

    while True:

        print(f"\nPilih {area_type} ke-{len(areas) + 1}")

        roi = cv2.selectROI(
            window_name,
            display_image,
            showCrosshair=True,
            fromCenter=False
        )

        x, y, w, h = roi

        # Jika tidak memilih kotak, akhiri proses
        if w == 0 or h == 0:
            break

        # Kembalikan koordinat ke ukuran asli
        x1 = int(x / scale)
        y1 = int(y / scale)

        x2 = int((x + w) / scale)
        y2 = int((y + h) / scale)

        # Batasi koordinat agar tidak keluar gambar
        height, width = image.shape[:2]

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))

        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))

        # Simpan ROI
        areas.append((x1, y1, x2, y2))

        print("Area berhasil disimpan:", len(areas))

    cv2.destroyAllWindows()

    print("\nTotal area dipilih:", len(areas))

    return areas


# ==================================================
# 5. FUNGSI DETEKSI MANUSIA
# ==================================================

def detect_people(image):

    results = model.predict(
        source=image,
        classes=[0],
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        iou=0.45,
        verbose=False
    )

    people = []

    for box in results[0].boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        confidence = float(box.conf[0])

        people.append({
            "box": (x1, y1, x2, y2),
            "confidence": confidence
        })

    return people


# ==================================================
# 6. FUNGSI TITIK POSISI MANUSIA
# ==================================================

def get_person_position(person):

    x1, y1, x2, y2 = person["box"]

    person_height = y2 - y1

    # Titik perkiraan bagian pinggul/bawah torso
    center_x = (x1 + x2) // 2

    center_y = int(
        y1 + person_height * 0.65
    )

    return center_x, center_y


# ==================================================
# 7. FUNGSI MENGHITUNG IRISAN ROI
# ==================================================

def calculate_overlap(person, area):

    px1, py1, px2, py2 = person["box"]

    ax1, ay1, ax2, ay2 = area

    person_height = py2 - py1

    # Fokus pada bagian bawah tubuh manusia
    lower_y1 = int(
        py1 + person_height * 0.35
    )

    # Irisan horizontal
    overlap_x = max(
        0,
        min(ax2, px2) - max(ax1, px1)
    )

    # Irisan vertikal
    overlap_y = max(
        0,
        min(ay2, py2) - max(ay1, lower_y1)
    )

    overlap_area = overlap_x * overlap_y

    area_size = max(
        1,
        (ax2 - ax1) * (ay2 - ay1)
    )

    return overlap_area / area_size


# ==================================================
# 8. ANALISIS OKUPANSI KURSI
# ==================================================

def analyze_chairs(image, people, chair_areas):

    print("\n==========================================")
    print("ANALISIS OKUPANSI KURSI")
    print("==========================================")

    # Semua kursi dan manusia awalnya belum dipasangkan
    occupied_chairs = set()
    assigned_people = set()

    possible_matches = []

    # Membandingkan setiap manusia dengan setiap kursi
    for person_index, person in enumerate(people):

        center_x, center_y = get_person_position(person)

        for chair_index, chair in enumerate(chair_areas):

            x1, y1, x2, y2 = chair

            # Menghitung irisan tubuh manusia dengan ROI
            overlap = calculate_overlap(
                person,
                chair
            )

            # Memeriksa titik posisi tubuh
            point_inside = (
                x1 <= center_x <= x2 and
                y1 <= center_y <= y2
            )

            # Skor kecocokan
            score = overlap

            if point_inside:
                score = max(score, 0.30)

            if score >= CHAIR_OVERLAP_THRESHOLD:

                possible_matches.append((
                    score,
                    person_index,
                    chair_index
                ))

    # Prioritaskan pasangan dengan skor tertinggi
    possible_matches.sort(
        reverse=True
    )

    # Satu manusia maksimal mengisi satu kursi
    # Satu kursi maksimal ditempati satu manusia
    for score, person_index, chair_index in possible_matches:

        if person_index in assigned_people:
            continue

        if chair_index in occupied_chairs:
            continue

        occupied_chairs.add(chair_index)
        assigned_people.add(person_index)

    occupied = len(occupied_chairs)
    empty = len(chair_areas) - occupied

    total = len(chair_areas)

    percentage = (
        occupied / total * 100
        if total > 0 else 0
    )

    print("Jumlah manusia       :", len(people))
    print("Jumlah kursi         :", total)
    print("Kursi terisi         :", occupied)
    print("Kursi kosong         :", empty)
    print("Okupansi kursi       :", f"{percentage:.1f}%")

    return occupied_chairs, occupied, empty, percentage


# ==================================================
# 9. ANALISIS ZONA LESEHAN
# ==================================================

def analyze_floor_zones(people, zones):

    print("\n==========================================")
    print("ANALISIS ZONA LESEHAN")
    print("==========================================")

    zone_people = {
        i: [] for i in range(len(zones))
    }

    # Memeriksa posisi setiap manusia
    for person_index, person in enumerate(people):

        center_x, center_y = get_person_position(person)

        for zone_index, zone in enumerate(zones):

            x1, y1, x2, y2 = zone

            inside = (
                x1 <= center_x <= x2 and
                y1 <= center_y <= y2
            )

            if inside:

                zone_people[zone_index].append(
                    person_index
                )

                # Satu manusia hanya masuk satu zona
                break

    return zone_people


# ==================================================
# 10. MENGGAMBAR HASIL DETEKSI MANUSIA
# ==================================================

def draw_people(output, people):

    for i, person in enumerate(people):

        x1, y1, x2, y2 = person["box"]

        center_x, center_y = get_person_position(
            person
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.circle(
            output,
            (center_x, center_y),
            5,
            (255, 255, 0),
            -1
        )

        cv2.putText(
            output,
            f"PERSON {i+1}",
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2
        )


# ==================================================
# 11. MENAMPILKAN HASIL GAMBAR
# ==================================================

def show_result(output, window_name, filename):

    output_path = os.path.join(
        RESULT_DIR,
        filename
    )

    cv2.imwrite(
        output_path,
        output
    )

    print("\nGambar berhasil disimpan:", output_path)

    display_image, scale = resize_for_display(output)

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        window_name,
        display_image
    )

    print("Tekan Q untuk menutup hasil.")

    while True:

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyAllWindows()


# ==================================================
# 12. PROGRAM UTAMA: AREA KURSI
# ==================================================

def run_chair_monitoring():

    print("\n\n##########################################")
    print("          MONITORING AREA KURSI")
    print("##########################################")

    image = cv2.imread(IMAGE_CHAIR)

    if image is None:

        print("Gambar kursi tidak ditemukan:", IMAGE_CHAIR)
        return None

    # Deteksi manusia
    people = detect_people(image)

    print("\nJumlah manusia terdeteksi:", len(people))

    # Memilih ROI kursi
    chair_areas = select_areas(
        image,
        "Pilih ROI Kursi",
        "kursi"
    )

    if len(chair_areas) == 0:

        print("Tidak ada ROI kursi.")
        return None

    # Analisis okupansi
    occupied_chairs, occupied, empty, percentage = (
        analyze_chairs(
            image,
            people,
            chair_areas
        )
    )

    # Menyiapkan gambar
    output = image.copy()

    draw_people(
        output,
        people
    )

    # Menggambar ROI kursi
    for i, chair in enumerate(chair_areas):

        x1, y1, x2, y2 = chair

        if i in occupied_chairs:

            color = (0, 0, 255)
            status = "TERISI"

        else:

            color = (0, 255, 0)
            status = "KOSONG"

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        cv2.putText(
            output,
            f"K{i+1}: {status}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    # Informasi hasil
    cv2.putText(
        output,
        f"KURSI: {len(chair_areas)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"TERISI: {occupied} | KOSONG: {empty}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"OKUPANSI: {percentage:.1f}%",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Terminal
    print("\nHASIL AKHIR KURSI")
    print("------------------------------------------")
    print("Total kursi     :", len(chair_areas))
    print("Kursi terisi    :", occupied)
    print("Kursi kosong    :", empty)
    print("Okupansi        :", f"{percentage:.1f}%")
    print("------------------------------------------")

    show_result(
        output,
        "SMART LIBRARY - KURSI",
        "v2_kursi_result.jpg"
    )

    return {
        "total": len(chair_areas),
        "occupied": occupied,
        "empty": empty,
        "percentage": percentage
    }


# ==================================================
# 13. PROGRAM UTAMA: AREA LESEHAN
# ==================================================

def run_floor_monitoring():

    print("\n\n##########################################")
    print("         MONITORING AREA LESEHAN")
    print("##########################################")

    image = cv2.imread(IMAGE_FLOOR)

    if image is None:

        print("Gambar lesehan tidak ditemukan:", IMAGE_FLOOR)
        return None

    # Deteksi manusia
    people = detect_people(image)

    print("\nJumlah manusia terdeteksi:", len(people))

    # Memilih zona lesehan
    zones = select_areas(
        image,
        "Pilih Zona Lesehan",
        "zona lesehan"
    )

    if len(zones) == 0:

        print("Tidak ada zona lesehan.")
        return None

    # Meminta kapasitas setiap zona
    capacities = []

    print("\nMASUKKAN KAPASITAS SETIAP ZONA")

    for i in range(len(zones)):

        while True:

            try:

                capacity = int(
                    input(
                        f"Kapasitas zona {i+1}: "
                    )
                )

                if capacity <= 0:
                    print("Kapasitas harus lebih dari 0.")
                    continue

                capacities.append(capacity)
                break

            except ValueError:

                print("Masukkan angka yang valid.")

    # Menghitung manusia per zona
    zone_people = analyze_floor_zones(
        people,
        zones
    )

    output = image.copy()

    draw_people(
        output,
        people
    )

    total_people = 0
    total_capacity = sum(capacities)

    print("\nHASIL SETIAP ZONA")
    print("------------------------------------------")

    for i, zone in enumerate(zones):

        x1, y1, x2, y2 = zone

        people_count = len(
            zone_people[i]
        )

        capacity = capacities[i]

        occupancy = (
            people_count / capacity * 100
        )

        total_people += people_count

        if people_count > 0:

            color = (0, 0, 255)
            status = "TERPAKAI"

        else:

            color = (0, 255, 0)
            status = "KOSONG"

        # Menggambar zona
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        label = (
            f"ZONA {i+1}: "
            f"{people_count}/{capacity}"
        )

        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        print(
            f"Zona {i+1}: "
            f"{people_count} orang / "
            f"{capacity} kapasitas | "
            f"{occupancy:.1f}% | "
            f"{status}"
        )

    # Menghitung okupansi lesehan
    percentage = (
        total_people / total_capacity * 100
        if total_capacity > 0 else 0
    )

    empty_capacity = max(
        0,
        total_capacity - total_people
    )

    # Informasi hasil pada gambar
    cv2.putText(
        output,
        f"TOTAL PENGGUNA: {total_people}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"KAPASITAS: {total_capacity}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"OKUPANSI: {percentage:.1f}%",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Terminal
    print("------------------------------------------")
    print("Total zona       :", len(zones))
    print("Total pengguna   :", total_people)
    print("Total kapasitas  :", total_capacity)
    print("Kapasitas kosong :", empty_capacity)
    print("Okupansi lesehan :", f"{percentage:.1f}%")
    print("------------------------------------------")

    show_result(
        output,
        "SMART LIBRARY - LESEHAN",
        "v2_lesehan_result.jpg"
    )

    return {
        "zones": len(zones),
        "people": total_people,
        "capacity": total_capacity,
        "empty": empty_capacity,
        "percentage": percentage
    }


# ==================================================
# 14. MENJALANKAN SELURUH SISTEM
# ==================================================

if __name__ == "__main__":

    chair_result = run_chair_monitoring()

    floor_result = run_floor_monitoring()

    print("\n\n==========================================")
    print("       RINGKASAN SMART LIBRARY V2")
    print("==========================================")

    if chair_result is not None:

        print("\nAREA KURSI")
        print("Total kursi    :", chair_result["total"])
        print("Terisi         :", chair_result["occupied"])
        print("Kosong         :", chair_result["empty"])
        print("Okupansi       :", f'{chair_result["percentage"]:.1f}%')

    if floor_result is not None:

        print("\nAREA LESEHAN")
        print("Jumlah zona    :", floor_result["zones"])
        print("Pengguna       :", floor_result["people"])
        print("Kapasitas      :", floor_result["capacity"])
        print("Kosong         :", floor_result["empty"])
        print("Okupansi       :", f'{floor_result["percentage"]:.1f}%')

    print("\n==========================================")
    print("       SMART LIBRARY V2 SELESAI")
    print("==========================================")
