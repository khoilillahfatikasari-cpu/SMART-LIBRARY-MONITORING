
import cv2
import json
from pathlib import Path
from datetime import datetime
from collections import deque
from ultralytics import YOLO


# ==========================================
# SMART LIBRARY MONITORING
# VIDEO REKAMAN + KOORDINAT TERSIMPAN
# ==========================================

BASE_DIR = Path(__file__).parent

VIDEO_FILE = BASE_DIR / "static" / "video_perpustakaan.mp4"
MODEL_FILE = BASE_DIR / "yolo11n.pt"

ZONE_FILE = BASE_DIR / "seat_zones.json"
DATA_FILE = BASE_DIR / "monitoring_data.json"

CONFIDENCE = 0.30
IMAGE_SIZE = 640

# False = video diproses satu kali
# True = video diputar ulang
VIDEO_LOOP = False

AUTO_CREATE_ZONES = True

# Ambang batas deteksi area tubuh yang masuk ke area kursi
OCCUPANCY_THRESHOLD = 0.12

# Riwayat deteksi untuk mengurangi perubahan status sesaat
HISTORY_FRAMES = 7
MIN_OCCUPIED_FRAMES = 3


# ==========================================
# 1. MENYIMPAN DATA MONITORING
# ==========================================

def save_monitoring_data(
    kursi_terisi=None,
    kursi_kosong=None,
    jumlah_pengunjung=None,
    okupansi=None,
    status="BELUM ADA DATA",
    monitoring_active=False,
    monitoring_state="MENUNGGU"
):

    import time
    import json
    from datetime import datetime

    data = {
        "kursi_terisi": kursi_terisi,
        "kursi_kosong": kursi_kosong,
        "jumlah_pengunjung": jumlah_pengunjung,
        "okupansi": okupansi,
        "status": status,
        "monitoring_active": monitoring_active,
        "monitoring_state": monitoring_state,
        "waktu_update": datetime.now().isoformat(
            timespec="seconds"
        )
    }

    temp_file = DATA_FILE.with_suffix(".tmp")

    for percobaan in range(10):

        try:

            with open(
                temp_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    data,
                    file,
                    indent=4
                )

            temp_file.replace(DATA_FILE)

            return True

        except PermissionError:

            time.sleep(0.05)

        except OSError as error:

            print("Gagal menyimpan monitoring:", error)

            return False

    print("File monitoring sedang digunakan. Mencoba pada frame berikutnya.")

    return False


# ==========================================
# 2. MENYIMPAN KOORDINAT AREA KURSI
# ==========================================

def save_zones(zones, frame_width, frame_height):

    data = {
        "video_width": frame_width,
        "video_height": frame_height,
        "zones": [
            {
                "id": index + 1,
                "x1": zone[0],
                "y1": zone[1],
                "x2": zone[2],
                "y2": zone[3]
            }
            for index, zone in enumerate(zones)
        ]
    }

    temp_file = ZONE_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    temp_file.replace(ZONE_FILE)

    print("Koordinat area kursi berhasil disimpan.")


# ==========================================
# 3. MEMBACA KOORDINAT TERSIMPAN
# ==========================================

def load_zones(frame_width, frame_height):

    if not ZONE_FILE.exists():
        return None

    try:

        with open(ZONE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        old_width = data["video_width"]
        old_height = data["video_height"]
        zones_data = data["zones"]

        if old_width <= 0 or old_height <= 0 or not zones_data:
            return None

        scale_x = frame_width / old_width
        scale_y = frame_height / old_height

        zones = []

        for zone in zones_data:

            x1 = int(zone["x1"] * scale_x)
            y1 = int(zone["y1"] * scale_y)
            x2 = int(zone["x2"] * scale_x)
            y2 = int(zone["y2"] * scale_y)

            x1 = max(0, min(frame_width - 1, x1))
            y1 = max(0, min(frame_height - 1, y1))
            x2 = max(x1 + 1, min(frame_width, x2))
            y2 = max(y1 + 1, min(frame_height, y2))

            zones.append((x1, y1, x2, y2))

        print(f"{len(zones)} area kursi berhasil dimuat.")

        return zones

    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:

        print("Gagal membaca koordinat:", error)
        return None


# ==========================================
# 4. MEMILIH AREA KURSI PERTAMA KALI
# ==========================================

def create_zones(frame):

    zones = []

    height, width = frame.shape[:2]

    print("\nKOORDINAT KURSI BELUM DITEMUKAN.")
    print("Silakan pilih area tempat orang duduk.")
    print("ENTER/SPACE = Simpan area kursi")
    print("ESC = Selesai memilih area")

    while True:

        roi = cv2.selectROI(
            "Pilih Area Kursi - ENTER Simpan, ESC Selesai",
            frame,
            showCrosshair=True,
            fromCenter=False
        )

        x, y, w, h = roi

        if w == 0 or h == 0:
            break

        zones.append((x, y, x + w, y + h))

        print(f"Area kursi {len(zones)} tersimpan.")

    cv2.destroyAllWindows()

    if not zones:
        return None

    save_zones(zones, width, height)

    return zones


# ==========================================
# 5. FUNGSI DETEKSI KURSI TERISI
# ==========================================

def check_seat_occupancy(zone, people):

    zx1, zy1, zx2, zy2 = zone

    for person in people:

        px1, py1, px2, py2 = person

        person_height = py2 - py1
        person_width = px2 - px1

        if person_height <= 0 or person_width <= 0:
            continue

        # Mengambil bagian tengah hingga bawah tubuh
        body_y1 = py1 + int(person_height * 0.25)
        body_y2 = py2

        body_area = max(
            1,
            person_width * (body_y2 - body_y1)
        )

        # Menghitung perpotongan area tubuh dengan area kursi
        overlap_x = max(
            0,
            min(zx2, px2) - max(zx1, px1)
        )

        overlap_y = max(
            0,
            min(zy2, body_y2) - max(zy1, body_y1)
        )

        overlap_area = overlap_x * overlap_y

        overlap_ratio = overlap_area / body_area

        # Pemeriksaan titik tengah tubuh bagian bawah
        center_x = (px1 + px2) // 2
        center_y = body_y1 + int((body_y2 - body_y1) * 0.60)

        center_inside = (
            zx1 <= center_x <= zx2 and
            zy1 <= center_y <= zy2
        )

        if overlap_ratio >= OCCUPANCY_THRESHOLD or center_inside:
            return True

    return False


# ==========================================
# 6. PROGRAM UTAMA
# ==========================================

def main():

    print("====================================")
    print("SMART LIBRARY MONITORING")
    print("VIDEO REKAMAN + YOLO")
    print("====================================")

    print("Menyiapkan video rekaman...")

    # Memeriksa file video
    if not VIDEO_FILE.exists():

        print("Video tidak ditemukan:", VIDEO_FILE)

        save_monitoring_data(
            status="VIDEO TIDAK DITEMUKAN",
            monitoring_state="ERROR"
        )

        return

    # Memeriksa model YOLO
    if not MODEL_FILE.exists():

        print("Model YOLO tidak ditemukan:", MODEL_FILE)

        save_monitoring_data(
            status="MODEL YOLO TIDAK DITEMUKAN",
            monitoring_state="ERROR"
        )

        return

    # Membuka video
    cap = cv2.VideoCapture(str(VIDEO_FILE))

    if not cap.isOpened():

        print("Video gagal dibuka.")

        save_monitoring_data(
            status="VIDEO GAGAL DIBUKA",
            monitoring_state="ERROR"
        )

        return

    ret, first_frame = cap.read()

    if not ret:

        print("Video tidak memiliki frame yang dapat dibaca.")

        cap.release()

        save_monitoring_data(
            status="VIDEO GAGAL DIBACA",
            monitoring_state="ERROR"
        )

        return

    frame_height, frame_width = first_frame.shape[:2]

    print(f"Resolusi video: {frame_width} x {frame_height}")

    # ======================================
    # 7. MEMUAT ATAU MEMBUAT KOORDINAT
    # ======================================

    zones = load_zones(frame_width, frame_height)

    if zones is None:

        if not AUTO_CREATE_ZONES:

            print("Koordinat kursi belum tersedia.")

            cap.release()

            save_monitoring_data(
                status="KOORDINAT BELUM TERSEDIA",
                monitoring_state="ERROR"
            )

            return

        zones = create_zones(first_frame)

    if not zones:

        print("Tidak ada area kursi yang tersedia.")

        cap.release()

        save_monitoring_data(
            status="AREA KURSI BELUM DIPILIH",
            monitoring_state="ERROR"
        )

        return

    total = len(zones)

    print(f"Total area kursi: {total}")

    # Membuat riwayat deteksi untuk setiap kursi
    seat_history = [
        deque(maxlen=HISTORY_FRAMES)
        for _ in range(total)
    ]

    # ======================================
    # 8. MEMUAT MODEL YOLO
    # ======================================

    print("Memuat model YOLO...")

    try:

        model = YOLO(str(MODEL_FILE))

    except Exception as error:

        print("Gagal memuat YOLO:", error)

        cap.release()

        save_monitoring_data(
            status="MODEL YOLO GAGAL DIMUAT",
            monitoring_state="ERROR"
        )

        return

    print("Model YOLO berhasil dimuat.")

    # ======================================
    # 9. MENYIAPKAN VIDEO
    # ======================================

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    delay = max(1, int(1000 / fps))

    last_occupied = 0
    last_empty = total
    last_people = 0
    last_percentage = 0.0
    last_density = "NOT BUSY"

    save_monitoring_data(
        kursi_terisi=0,
        kursi_kosong=total,
        jumlah_pengunjung=0,
        okupansi=0,
        status="NOT BUSY",
        monitoring_active=True,
        monitoring_state="BERJALAN"
    )

    print("\nMonitoring dimulai.")
    print("Tekan Q pada jendela video untuk menghentikan monitoring.")

    # ======================================
    # 10. PROSES DETEKSI VIDEO
    # ======================================

    try:

        while True:

            ret, frame = cap.read()

            if not ret:

                if VIDEO_LOOP:

                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                print("Video selesai diproses.")
                break

            # ----------------------------------
            # DETEKSI ORANG DENGAN YOLO
            # ----------------------------------

            results = model.predict(
                source=frame,
                classes=[0],
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                verbose=False
            )

            people = []

            for box in results[0].boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                people.append((x1, y1, x2, y2))

                # Kotak biru menunjukkan orang terdeteksi
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "ORANG",
                    (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2
                )

            # ----------------------------------
            # ANALISIS AREA KURSI
            # DENGAN TEMPORAL SMOOTHING
            # ----------------------------------

            occupied = 0

            for index, zone in enumerate(zones):

                zx1, zy1, zx2, zy2 = zone

                # Deteksi pada frame saat ini
                detected_now = check_seat_occupancy(
                    zone,
                    people
                )

                # Menyimpan hasil deteksi
                seat_history[index].append(detected_now)

                # Menghitung deteksi terisi pada riwayat frame
                detected_count = sum(seat_history[index])

                # Minimal 3 dari 7 frame harus mendeteksi orang
                is_occupied = (
                    detected_count >= MIN_OCCUPIED_FRAMES
                )

                if is_occupied:

                    occupied += 1
                    color = (0, 0, 255)
                    seat_status = "TERISI"

                else:

                    color = (0, 255, 0)
                    seat_status = "KOSONG"

                # Menampilkan kotak area kursi
                cv2.rectangle(
                    frame,
                    (zx1, zy1),
                    (zx2, zy2),
                    color,
                    3
                )

                cv2.putText(
                    frame,
                    f"Kursi {index + 1}: {seat_status}",
                    (zx1, max(20, zy1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            # ----------------------------------
            # PERHITUNGAN OKUPANSI
            # ----------------------------------

            empty = total - occupied

            percentage = (occupied / total) * 100

            if percentage < 40:

                density = "NOT BUSY"
                status_color = (0, 255, 0)

            elif percentage < 80:

                density = "MODERATE"
                status_color = (0, 255, 255)

            else:

                density = "BUSY"
                status_color = (0, 0, 255)

            # ----------------------------------
            # SIMPAN DATA MONITORING
            # ----------------------------------

            save_monitoring_data(
                kursi_terisi=occupied,
                kursi_kosong=empty,
                jumlah_pengunjung=len(people),
                okupansi=round(percentage, 1),
                status=density,
                monitoring_active=True,
                monitoring_state="BERJALAN"
            )

            last_occupied = occupied
            last_empty = empty
            last_people = len(people)
            last_percentage = round(percentage, 1)
            last_density = density

            # ----------------------------------
            # TAMPILAN INFORMASI VIDEO
            # ----------------------------------

            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1], 175),
                (30, 30, 30),
                -1
            )

            info = [
                "SMART LIBRARY MONITORING",
                f"Jumlah Orang: {len(people)}",
                f"Total Kursi: {total}",
                f"Terisi: {occupied} | Kosong: {empty}",
                f"Okupansi: {percentage:.1f}%",
                f"Status: {density}"
            ]

            for i, line in enumerate(info):

                cv2.putText(
                    frame,
                    line,
                    (15, 25 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    status_color if i == 5 else (255, 255, 255),
                    2
                )

            # Menyimpan frame hasil deteksi untuk website
            frame_path = BASE_DIR / "static" / "hasil_deteksi.jpg"
            cv2.imwrite(str(frame_path), frame)

            cv2.imshow(
                "SMART LIBRARY MONITORING",
                frame
            )

            if cv2.waitKey(delay) & 0xFF == ord("q"):

                print("Monitoring dihentikan.")
                break

    except Exception as error:

        print("Terjadi kesalahan:", error)

        save_monitoring_data(
            kursi_terisi=last_occupied,
            kursi_kosong=last_empty,
            jumlah_pengunjung=last_people,
            okupansi=last_percentage,
            status=last_density,
            monitoring_active=False,
            monitoring_state="ERROR"
        )

        return

    finally:

        cap.release()
        cv2.destroyAllWindows()

    # ======================================
    # 11. MENYELESAIKAN MONITORING
    # ======================================

    save_monitoring_data(
        kursi_terisi=last_occupied,
        kursi_kosong=last_empty,
        jumlah_pengunjung=last_people,
        okupansi=last_percentage,
        status=last_density,
        monitoring_active=False,
        monitoring_state="SELESAI"
    )

    print("Monitoring selesai.")
    print("Data berhasil disimpan.")


if __name__ == "__main__":
    main()
