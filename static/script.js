
// ==========================================
// SMART LIBRARY MONITORING
// VIDEO REKAMAN + KOORDINAT TERSIMPAN
// ==========================================


// ==========================================
// 1. UPDATE STATUS KERAMAIAN
// ==========================================

function updateBusyStatus(percentage) {

    const status = document.getElementById("busy-status");
    const description = document.getElementById("status-description");

    if (!status || !description) return;

    status.className = "status";

    if (
        percentage === null ||
        percentage === undefined ||
        !Number.isFinite(Number(percentage)) ||
        Number(percentage) < 0 ||
        Number(percentage) > 100
    ) {

        status.textContent = "BELUM ADA DATA";
        description.textContent = "Menunggu hasil deteksi YOLO";

        return;
    }

    percentage = Number(percentage);

    if (percentage < 40) {

        status.textContent = "NOT BUSY";
        status.classList.add("not-busy");

        description.textContent =
            "Area perpustakaan relatif sepi.";

    } else if (percentage < 80) {

        status.textContent = "MODERATE";
        status.classList.add("moderate");

        description.textContent =
            "Area perpustakaan cukup ramai.";

    } else {

        status.textContent = "BUSY";
        status.classList.add("busy");

        description.textContent =
            "Area perpustakaan sedang ramai.";
    }
}


// ==========================================
// 2. UPDATE DATA DASHBOARD
// ==========================================

function updateDashboard(data) {

    const jumlahPengunjung =
        document.getElementById("jumlah-pengunjung");

    const kursiTerisi =
        document.getElementById("kursi-terisi");

    const kursiKosong =
        document.getElementById("kursi-kosong");

    const persentaseKursi =
        document.getElementById("persentase-kursi");

    const progressLabel =
        document.getElementById("progress-label");

    const occupancyProgress =
        document.getElementById("occupancy-progress");

    const kapasitasInfo =
        document.getElementById("kapasitas-info");

    const aiStatus =
        document.getElementById("ai-status");

    const videoStatus =
        document.getElementById("video-status");

    const lastUpdate =
        document.getElementById("last-update");


    // --------------------------------------
    // A. JUMLAH PENGUNJUNG
    // --------------------------------------

    if (jumlahPengunjung) {
        jumlahPengunjung.textContent =
            data.jumlah_pengunjung ?? "-";
    }


    // --------------------------------------
    // B. KURSI TERISI
    // --------------------------------------

    if (kursiTerisi) {
        kursiTerisi.textContent =
            data.kursi_terisi ?? "-";
    }


    // --------------------------------------
    // C. KURSI KOSONG
    // --------------------------------------

    if (kursiKosong) {
        kursiKosong.textContent =
            data.kursi_kosong ?? "-";
    }


    // --------------------------------------
    // D. PERSENTASE OKUPANSI
    // --------------------------------------

    const percentage = Number(data.okupansi);

    const validPercentage =
        data.okupansi !== null &&
        data.okupansi !== undefined &&
        Number.isFinite(percentage) &&
        percentage >= 0 &&
        percentage <= 100;

    if (validPercentage) {

        if (persentaseKursi) {
            persentaseKursi.textContent =
                percentage + "%";
        }

        if (progressLabel) {
            progressLabel.textContent =
                percentage + "%";
        }

        if (occupancyProgress) {
            occupancyProgress.style.width =
                percentage + "%";
        }

        if (kapasitasInfo) {
            kapasitasInfo.textContent =
                "Okupansi kursi saat ini";
        }

        updateBusyStatus(percentage);

    } else {

        if (persentaseKursi) {
            persentaseKursi.textContent = "-";
        }

        if (progressLabel) {
            progressLabel.textContent = "-";
        }

        if (occupancyProgress) {
            occupancyProgress.style.width = "0%";
        }

        if (kapasitasInfo) {
            kapasitasInfo.textContent =
                "Menunggu data okupansi";
        }

        updateBusyStatus(null);
    }


    // --------------------------------------
    // E. STATUS YOLO
    // --------------------------------------

    if (aiStatus) {

        if (data.monitoring_active === true) {

            aiStatus.textContent = "YOLO AKTIF";

        } else if (data.monitoring_state === "SELESAI") {

            aiStatus.textContent = "VIDEO SELESAI";

        } else if (data.monitoring_state === "ERROR") {

            aiStatus.textContent = "TERJADI KESALAHAN";

        } else {

            aiStatus.textContent = "YOLO TIDAK AKTIF";
        }
    }


    // --------------------------------------
    // F. STATUS VIDEO
    // --------------------------------------

    if (videoStatus) {

        if (data.monitoring_active === true) {

            videoStatus.textContent =
                "Video rekaman sedang diproses oleh YOLO";

        } else if (data.monitoring_state === "SELESAI") {

            videoStatus.textContent =
                "Pemrosesan video telah selesai";

        } else if (data.monitoring_state === "ERROR") {

            videoStatus.textContent =
                data.status || "Terjadi kesalahan";

        } else {

            videoStatus.textContent =
                "Menunggu proses monitoring";
        }
    }


    // --------------------------------------
    // G. WAKTU PEMBARUAN
    // --------------------------------------

    if (lastUpdate) {

        if (data.waktu_update) {

            const updateTime = new Date(data.waktu_update);

            lastUpdate.textContent =
                Number.isNaN(updateTime.getTime())
                    ? "-"
                    : updateTime.toLocaleTimeString("id-ID");

        } else {

            lastUpdate.textContent = "-";
        }
    }
}


// ==========================================
// 3. MENGAMBIL DATA DARI FLASK API
// ==========================================

async function fetchMonitoringData() {

    try {

        const response = await fetch(
            "/api/monitoring",
            {
                cache: "no-store"
            }
        );

        if (!response.ok) {
            throw new Error(
                "Gagal mengambil data dari Flask"
            );
        }

        const data = await response.json();

        console.log(
            "Data monitoring:",
            data
        );

        updateDashboard(data);

    } catch (error) {

        console.error(
            "Monitoring Error:",
            error
        );

        updateBusyStatus(null);

        const aiStatus =
            document.getElementById("ai-status");

        const videoStatus =
            document.getElementById("video-status");

        if (aiStatus) {
            aiStatus.textContent =
                "KONEKSI TERGANGGU";
        }

        if (videoStatus) {
            videoStatus.textContent =
                "Gagal mengambil data dari server";
        }
    }
}


// ==========================================
// 4. MENJALANKAN DASHBOARD
// ==========================================

fetchMonitoringData();

setInterval(fetchMonitoringData, 2000);


// ==========================================
// 5. INFORMASI SISTEM
// ==========================================

console.log(
    "SMART LIBRARY MONITORING BERHASIL DIMUAT"
);
