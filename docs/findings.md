# TempoBIS — catatan temuan per fase

Semua angka di sini berasal dari output run Kaggle yang nyata. Jangan isi dengan estimasi.

## Fase 0 — Audit dataset (4 Nov 2026)

**Ringkasan:** 1.600 video, 32 gloss × 50 video, 5 signer. Tidak ada file unreadable,
duplikat ID, duplikat konten, atau nama file yang tidak ter-parse.

| Signer | Video | Gloss tersedia |
|---|---|---|
| 0 | 120 | 12 (10 video/gloss) |
| 1 | 420 | 32 (10 atau 15/gloss) |
| 2 | 420 | 32 (10 atau 15/gloss) |
| 3 | 320 | 32 (10/gloss) |
| 4 | 320 | 32 (10/gloss) |

- **Signer 0 hanya punya 12 gloss:** Air, Belajar, Cari, Hari, Ingat, Lagi, Maaf, Makan,
  Motor, Saya, Terima kasih, Tuli (`empty_label_signer_cells = 20`, semuanya di signer 0).
  Ke-12 gloss ini juga satu-satunya yang berjumlah 10 di signer 1/2 (gloss lain 15). Kemungkinan
  data direkam dalam dua tahap.
  - **Dampak:** `experiment.py:128` menghitung macro-F1 dengan `labels=range(32)` dan
    `zero_division=0`. Pada fold test = signer 0, 20 kelas yang absen otomatis F1 = 0, jadi
    macro-F1 maksimal 12/32 ≈ 0,375. Rata-rata LOSO dan uji Wilcoxon ikut bias.
  - **Rencana:** macro-F1 dihitung atas kelas yang ada di `y_test`. Fold signer 0 dilaporkan
    sebagai "12-way efektif". Rata-rata 5 fold dilaporkan bersama rata-rata 4 fold (signer 1–4).
    Confusion matrix / classification report pooled (`report.py`) tidak terdampak.
  - **Status:** belum diimplementasikan.
- **FPS:** 1.159/1.600 video persis 30 fps. Sisanya 24,87–29,98 fps dengan angka desimal yang
  tidak umum (indikasi rekaman HP / VFR). Resampling temporal berbasis indeks frame tidak
  terpengaruh. **TODO:** crosstab fps<30 × signer dan resolusi × signer untuk cek confound domain.
- **Resolusi:** 1920×1080 (1.353), 1280×720 (247).
- **Panjang klip:** 42–173 frame (mean 64,9 ± 12,5; median 63). Durasi 1,40–5,88 s
  (median 2,14 s). Minimum 42 > T = 32, jadi tidak pernah upsampling. Outlier 173 frame
  dicek di analisis error.

## Fase 1 — Pilot MediaPipe, 10 video (4 Nov 2026)

| video_id | gloss | frames | pose | lhand | rhand | any_hand |
|---|---|---|---|---|---|---|
| signer2_label0_sample8 | Air | 70 | 1.0 | 0.000 | 0.586 | 0.586 |
| signer0_label1_sample2 | Belajar | 87 | 1.0 | 0.023 | 0.609 | 0.609 |
| signer0_label2_sample7 | Cari | 57 | 1.0 | 0.018 | 0.737 | 0.737 |
| signer3_label3_sample6 | Hari | 62 | 1.0 | 1.000 | 0.694 | 1.000 |
| signer0_label4_sample4 | Ingat | 68 | 1.0 | 0.044 | 0.662 | 0.662 |
| signer0_label5_sample9 | Lagi | 58 | 1.0 | 0.069 | 0.569 | 0.569 |
| signer0_label6_sample2 | Maaf | 73 | 1.0 | 0.041 | 0.603 | 0.603 |
| signer1_label7_sample9 | Makan | 84 | 1.0 | 0.036 | 0.690 | 0.690 |
| signer4_label8_sample6 | Motor | 63 | 1.0 | 0.492 | 0.476 | 0.524 |
| signer1_label9_sample8 | Saya | 59 | 1.0 | 0.000 | 0.661 | 0.661 |

Catatan: pilot hanya mencakup 10 gloss pertama (label 0–9), dan 5 dari 10 videonya dari signer 0.

Cek visual `signer0_label1_sample2` (Belajar):
- Pose terdeteksi di semua frame. Tangan kanan (magenta) menempel di tangan yang terangkat ke dahi
  (frame 28, 57). Penetapan kiri/kanan memakai pergelangan pose terdekat, dan hasilnya benar
  (tangan kanan anatomis signer = `rhand`).
- Frame 0 dan 86 (tangan istirahat di bawah): tidak ada tangan terdeteksi.
- Titik kuning di bawah gambar = 33 landmark pose mentah (pinggul/lutut/kaki di luar frame,
  y > 1). Hanya kosmetik plot; fitur memakai 7 titik pose saja.
- Segmen aktif (tinggi pergelangan) ≈ frame 17–74, trim ≈ 14–81. Keduanya menutupi isyarat.
- Energi gerak memuncak di fase angkat (~20) dan turun (~72), hampir 0 saat tangan ditahan di dahi
  (~25–65).

Deteksi tangan di dalam vs di luar segmen aktif:

| video | active_frac | lhand in | rhand in | lhand out | rhand out |
|---|---|---|---|---|---|
| signer0_label1_sample2 | 0.67 | 0.03 | 0.91 | 0.0 | 0.00 |
| signer0_label2_sample7 | 0.79 | 0.02 | 0.93 | 0.0 | 0.00 |
| signer0_label4_sample4 | 0.71 | 0.06 | 0.94 | 0.0 | 0.00 |
| signer0_label5_sample9 | 0.62 | 0.11 | 0.92 | 0.0 | 0.00 |
| signer0_label6_sample2 | 0.66 | 0.06 | 0.92 | 0.0 | 0.00 |
| signer1_label7_sample9 | 0.67 | 0.05 | 0.98 | 0.0 | 0.11 |
| signer1_label9_sample8 | 0.64 | 0.00 | 0.95 | 0.0 | 0.14 |
| signer2_label0_sample8 | 0.66 | 0.00 | 0.89 | 0.0 | 0.00 |
| signer3_label3_sample6 | 0.65 | 1.00 | 0.62 | 1.0 | 0.82 |
| signer4_label8_sample6 | 0.56 | 0.89 | 0.86 | 0.0 | 0.00 |

- Hipotesis terbukti: tangan dominan terdeteksi 0,86–0,98 di dalam segmen aktif (9/10 video),
  dan ≈0 di luar (tangan istirahat di bawah frame). Fallback ke pergelangan pose memadai.
- `lhand` ≈ 0 pada isyarat satu tangan. Motor (dua tangan) terdeteksi 0,89/0,86.
- **Anomali:** signer3 Hari. lhand terdeteksi 1,0 di seluruh video termasuk saat istirahat,
  rhand justru lebih rendah di segmen aktif (0,62) daripada di luarnya (0,82). Dugaan: tangan
  signer 3 tetap terlihat saat istirahat (framing lebih lebar?) dan/atau kedua tangan saling
  menutupi saat isyarat. Perlu dicek visual sebelum ekstraksi penuh.
- **Hasil cek visual signer3 Hari:** framing signer 3 lebih jauh (badan kecil, kedua tangan
  terlihat di bawah saat istirahat). Itu sebabnya lhand = 1,0 dan rhand_out = 0,82 (tangan
  istirahat ikut terdeteksi). Kiri/kanan benar (magenta = tangan kanan signer, di sisi kiri
  gambar). Tangan kanan tetap terdeteksi saat diangkat (frame 20) dan saat melintang di dada
  (frame 40). rhand_in 0,62 kemungkinan dari frame yang hilang saat gerak cepat. Segmen aktif ≈ 11–50 dan trim ≈ 6–54
  menutupi isyarat. Onset aktif (11) sedikit setelah puncak gerak angkat (10), wajar untuk
  ambang tinggi pergelangan.
  - **Confound per signer:** pada signer yang tangannya keluar frame saat istirahat, fitur tangan di
    fase istirahat = fallback pergelangan, flag deteksi = 0. Pada signer 3 = bentuk tangan asli,
    flag = 1. Fitur fase istirahat dan flag deteksi bisa membawa "identitas framing" signer.
    Dicek di Fase 6 (fold signer 3). Opsi mitigasi bila perlu: samakan perlakuan tangan di luar
    segmen aktif, atau ablasi tanpa flag deteksi.
  - **Keputusan:** Fase 1 lolos. Ekstraksi penuh pakai config sekarang (lite, conf 0,5).

Interpretasi awal (sebelum dicek):
- `rhand_rate` ≈ 0,6 kemungkinan setara proporsi segmen aktif (57/87 ≈ 0,66 untuk Belajar),
  artinya tangan hilang terutama saat istirahat. Kalau benar, fallback ke pergelangan pose memadai.
  **Perlu dicek:** detection rate di dalam vs di luar segmen aktif.
- `lhand` ≈ 0 di sebagian besar video, kecuali Hari (signer 3, 1,0) dan Motor (signer 4, 0,49).
  Perlu dipastikan gloss dua tangan memang terdeteksi kedua tangannya.
- **Risiko riset `motion_aware`:** pada isyarat "tahan" seperti Belajar, densitas gerak
  menaruh sebagian besar timestep di fase angkat/turun (epentesis), bukan di pose tahan yang
  informatif. α = 0,3 menahan sebagian. Ini hipotesis yang perlu diuji di Fase 6, bukan bug.

## Fase 2 — Ekstraksi penuh (4 Nov 2026)

Config: `pose_model: lite`, `min_detection_confidence: 0.5`, `min_tracking_confidence: 0.5`.
Sempat dihentikan di ≈850 video, lalu dilanjutkan (resume).

- **1600/1600 video ter-extract.** `landmark_stats.csv` dibangun dengan me-load setiap `.npz`,
  jadi tidak ada file korup (kalau ada, `np.load` akan error).
- Statistik `frames` identik dengan `decoded_frames` di audit (mean 64,888125; min 42; median 63;
  max 173). Setiap file berisi seluruh frame video, tidak ada yang terpotong.

| | pose_rate | lhand_rate | rhand_rate | any_hand_rate |
|---|---|---|---|---|
| mean | 1.0 | 0.164 | 0.648 | 0.665 |
| std | 0.0 | 0.295 | 0.122 | 0.142 |
| min | 1.0 | 0.000 | 0.212 | 0.212 |
| 25% | 1.0 | 0.000 | 0.560 | 0.567 |
| 50% | 1.0 | 0.024 | 0.652 | 0.657 |
| 75% | 1.0 | 0.082 | 0.727 | 0.737 |
| max | 1.0 | 1.000 | 0.949 | 1.000 |

- Pose 100% di semua video.
- `rhand_rate` mean 0,65 konsisten dengan pilot (tangan hilang saat istirahat, bukan gagal deteksi).
- `lhand_rate` median 0,02: mayoritas isyarat satu tangan; ekor atas (max 1,0) kemungkinan
  signer 3 (framing lebar) + gloss dua tangan.
- **TODO:** cek video dengan `rhand_rate` rendah (min 0,21) dan rata-rata per signer × gloss,
  serta `rhand_rate` di dalam segmen aktif.
- **Backup:** `/kaggle/working/outputs` (landmarks/, audit/, pilot/, landmark_stats.csv) diunggah
  sebagai Kaggle Dataset privat `maximusquinnhertada/tempobis-landmarks` (CC BY-NC 4.0) via
  `kaggle datasets create --dir-mode zip`.

## Fase 3 — Quick run (protokol `si_signer4`, 1 seed)

Clean macro-F1 (core): uniform 0,625 · trim_uniform 0,771 · motion_aware 0,676.
Drop core: 0,005 / 0,001 / 0,003. n = 1, tanpa uji statistik. Pipeline belajar jauh di atas 1/32.

## Fase 4–5 — Eksperimen penuh (GRU, LOSO 5 fold × 3 seed)

**Peringatan:** metrik masih memakai `labels=range(32)`, jadi fold signer 0 dibatasi maksimal 12/32.
Semua rata-rata di bawah ikut bias ke bawah, dan std antar-fold (±0,29) membengkak.

Clean macro-F1, mean ± std atas fold:
uniform 0,605 ± 0,289 · trim_uniform 0,639 ± 0,290 · motion_aware 0,608 ± 0,299 ·
uniform_speedaug 0,630 ± 0,304.

Drop (clean − rata-rata terperturbasi):
- global: 0,001 / −0,000 / 0,000 / −0,000
- core: 0,000 / 0,000 / 0,000 / 0,002
- rentang core uniform di semua faktor: 0,598–0,611

Paired vs uniform, n = 15 pasangan (fold, seed):
- Δclean: trim +0,034 (p = 0,0084) · motion_aware +0,003 (p = 0,80) · speedaug +0,025 (p = 0,107)
- Δdrop: semuanya |Δ| ≤ 0,002, p ≥ 0,15

Run per fold yang terlihat di log (macro-F1 clean, uniform/trim/motion/speedaug):
- signer 2 seed 2: 0,870 / 0,889 / 0,906 / 0,924
- signer 3 seed 0–2: 0,271–0,342 / 0,310–0,444 / 0,275–0,308 / 0,286–0,415
- signer 4 seed 0–2: 0,645–0,726 / 0,733–0,772 / 0,739–0,768 / 0,743–0,778

**Interpretasi sementara:**
1. Pada rentang 0,5–1,5×, perturbasi kecepatan hampir tidak menurunkan performa metode mana pun,
   termasuk baseline. Hipotesis "motion_aware lebih tahan" tidak bisa diuji karena baseline
   tidak terganggu. Perlu dipastikan dulu bahwa perturbasi core benar-benar mengubah input.
2. Trim memberi kenaikan clean yang konsisten. Tapi n = 15 berisi 3 seed per fold (tidak
   independen). Dengan uji tingkat fold (n = 5), p minimum dua sisi = 0,0625.
3. Fold signer 3 jauh lebih rendah (≈0,27–0,44). Konsisten dengan confound framing
   (tangan istirahat terlihat) dari Fase 1.

### Diagnosis setelah Fase 5

Akurasi clean (faktor 1,0), rata-rata 3 seed:

| test_signer | motion_aware | trim_uniform | uniform | uniform_speedaug |
|---|---|---|---|---|
| 0 | 0.764 | 0.769 | 0.803 | 0.750 |
| 1 | 0.833 | 0.886 | 0.876 | 0.885 |
| 2 | 0.909 | 0.914 | 0.893 | 0.911 |
| 3 | 0.357 | 0.429 | 0.378 | 0.410 |
| 4 | 0.764 | 0.766 | 0.691 | 0.771 |

Perturbasi vs input uniform (rata-rata |Δ| fitur setelah resample T = 32, per signer):

| signer | fallback | core_frac | d_core 0,5× | d_core 1,5× | d_global 0,5× |
|---|---|---|---|---|---|
| 0 | 0.0 | 0.649 | 0.098 | 0.071 | 0.0 |
| 1 | 0.0 | 0.694 | 0.093 | 0.071 | 0.0 |
| 2 | 0.0 | 0.710 | 0.089 | 0.068 | 0.0 |
| 3 | 0.0 | 0.676 | 0.099 | 0.074 | 0.0 |
| 4 | 0.0 | 0.636 | 0.096 | 0.069 | 0.0 |

- **Bug metrik terkonfirmasi:** akurasi fold signer 0 = 0,75–0,80, padahal macro-F1-nya dibatasi ≤ 0,375.
  Fold yang benar-benar sulit hanya signer 3 (0,36–0,43).
- `active_segment` tidak pernah fallback. Segmen isyarat ≈ 64–71% klip.
- Perturbasi global terhadap uniform = 0 persis. Ini sesuai desain (pemeriksaan kewajaran):
  resample linier dari resample linier di posisi yang sama.
- Perturbasi core memang mengubah input (≈0,07–0,10), tapi model hampir tidak terpengaruh.
  Skala 0,07–0,10 belum punya pembanding (mis. jarak antar-sampel kelas sama / antar-kelas).
- Kesimpulan sementara: dengan uniform resampling + GRU, perubahan kecepatan segmen isyarat
  0,5–1,5× bukan masalah nyata di dataset ini. Belum ada "kerentanan" untuk diperbaiki
  motion_aware.

### Perubahan setelah diagnosis (belum dijalankan di Kaggle)

- **Metrik:** macro-F1 sekarang dirata-rata atas kelas yang ada di test signer
  (`experiment.macro_f1_present`). `results.csv` mencatat `n_test_classes` dan `n_classes`.
  `summary.md` menandai fold yang cakupan kelasnya berkurang dan menampilkan clean macro-F1
  dengan dan tanpa fold tersebut. **Angka Fase 4–5 di atas memakai metrik lama.**
- **Stress test lebih berat** (`configs/stress.yaml`, hasil ke `outputs/results_stress/`):
  faktor 0,25–4×, ditambah `warp` (setengah awal isyarat s×, setengah akhir 1/s×) dan `hold`
  (jeda di puncak isyarat, tinggi pergelangan maksimum; hanya s < 1).
- Test lokal: 32 lulus, 1 skip (GRU, butuh PyTorch).

## Fase 4–5 ulang dengan metrik yang diperbaiki (5 Nov 2026)

Config default (faktor 0,5–1,5×, global + core), GRU, LOSO 5 fold × 3 seed.
Bukan run stress test 5b.

- Macro-F1 per run identik dengan run lama untuk fold signer 2–4 (mis. signer4 seed0 uniform
  0,726). Pipeline deterministik per seed, dan fix metrik hanya mengubah fold signer 0.

Clean macro-F1 (mean ± std atas fold):

| Method | semua fold | tanpa signer 0 |
|---|---|---|
| Uniform | 0.706 ± 0.240 | 0.681 ± 0.270 |
| Trim + uniform | 0.737 ± 0.217 | 0.726 ± 0.249 |
| Motion-aware | 0.701 ± 0.237 | 0.691 ± 0.272 |
| Uniform + speed aug | 0.722 ± 0.230 | 0.719 ± 0.265 |

- Drop global/core tetap ≈0 (|drop| ≤ 0,002) untuk semua metode.
- Paired vs uniform (n = 15, fold×seed):
  - trim Δclean +0,031 (p = 0,041)
  - motion_aware Δclean −0,004 (p = 0,98)
  - speedaug Δclean +0,016 (p = 0,28)
- Δdrop semua |·| ≤ 0,002, dan tidak ada yang p < 0,05.
- Fold signer 0 (12-way) lebih mudah daripada rata-rata fold lain: menghapusnya menurunkan mean.

## Fase 5b — Stress test berat (`configs/stress.yaml`, 5 Nov 2026)

GRU, LOSO 5 fold × 3 seed, faktor 0,25–4×. Clean sama dengan run Fase 4–5 ulang.
Bagian `global` tidak ikut tertempel lengkap. Ringkasannya (dari potongan): drop motion_aware
−0,003, trim 0,001, speedaug −0,000.

Drop = clean − rata-rata terperturbasi; worst = faktor terburuk (mean ± std atas fold):

| Perturbasi | Uniform | Trim | Motion-aware | Speed aug |
|---|---|---|---|---|
| core drop | 0.019 ± 0.020 | 0.005 ± 0.006 | −0.003 ± 0.005 | 0.012 ± 0.016 |
| core worst | 0.603 | 0.699 | 0.690 | 0.653 |
| warp drop | 0.048 ± 0.023 | 0.055 ± 0.025 | −0.003 ± 0.009 | 0.049 ± 0.022 |
| warp worst | 0.556 | 0.569 | 0.684 | 0.574 |
| hold drop | 0.060 ± 0.036 | 0.079 ± 0.028 | −0.003 ± 0.035 | 0.061 ± 0.046 |
| hold worst | 0.583 | 0.580 | 0.691 | 0.605 |

Titik ekstrem (macro-F1):
- core 4×: uniform 0,612 · motion_aware 0,709
- warp 4×: uniform 0,569 · motion_aware 0,712
- hold 0,25×: uniform 0,583 · motion_aware 0,696

Paired Δdrop vs uniform (n = 15 fold×seed, Wilcoxon):

| | core | warp | hold |
|---|---|---|---|
| motion_aware | −0,022 (p = 4,3e-4) | −0,051 (p = 6,1e-5) | −0,063 (p = 6,1e-5) |
| trim | −0,014 (p = 0,026) | +0,007 (p = 0,25) | +0,019 (p = 0,048) |
| speedaug | −0,007 (p = 0,026) | +0,001 (p = 0,80) | +0,001 (p = 0,80) |

**Interpretasi:**
1. Baseline akhirnya rusak. Penyebabnya bukan kecepatan rata pada rentang wajar, tapi tempo yang
   tidak rata (warp), jeda (hold), dan percepatan segmen yang ekstrem (core ≥ 2×).
   Motion_aware datar di semua kondisi, dengan clean cost −0,004 (p = 0,98, tidak signifikan).
2. p = 6,1e-5 adalah p minimum Wilcoxon dua sisi untuk n = 15: ke-15 pasangan searah.
   Pasangan dalam satu fold tidak independen. Di tingkat fold (n = 5), p minimum = 0,0625.
   Laporkan keduanya.
3. **Bukan kebetulan, sesuai mekanisme:** komponen (1−α) motion_aware adalah parametrisasi
   panjang-lintasan gerak tangan, yang invarian terhadap time-warp monoton, dan frame beku
   tidak punya massa gerak. Jadi robustness ini sebagian dijamin oleh konstruksi untuk warp dan hold.
   Klaim yang jujur: "invarian terhadap reparametrisasi waktu, tanpa biaya akurasi clean",
   bukan "lebih baik secara umum".
4. Pembanding speedaug kurang adil: augmentasinya hanya global/core 0,6–1,6×, tidak mencakup
   warp/hold atau faktor ekstrem. Perlu pembanding yang dilatih dengan augmentasi warp + hold.
5. Trim justru lebih rapuh terhadap hold (Δdrop +0,019, p = 0,048): jendela trim lebih pendek,
   jadi porsi frame beku lebih besar.
6. Uniform tahan di core lambat (0,25×) tapi jatuh di core cepat (4×): isyarat yang dipercepat
   hanya mendapat sedikit dari 32 timestep.
- **Backup:** dataset `maximusquinnhertada/tempobis-landmarks` diperbarui (versi baru) dengan
  `results/` (metrik diperbaiki) dan `results_stress/`, termasuk model dan prediksi.

### Pembanding adil: `uniform_fullaug` (kode siap, belum dijalankan)

- Uniform + augmentasi training: 2 salinan per video, jenis acak dari core/warp/hold, faktor
  log-uniform 0,25–4× (hold dibalik ke < 1). Global tidak dipakai karena uniform invarian
  terhadapnya. Seed dan split validasi sama dengan metode lain, jadi tetap berpasangan.
- Diaktifkan di `configs/stress.yaml` (`model.train_full_aug: true`). Run lain di
  `results_stress/` dilewati (resume), jadi hanya 15 model baru yang dilatih.
- Catatan: pembanding ini melihat jenis gangguan yang sama dengan test-nya, jadi ini ujian terberat
  untuk motion_aware.
- Test lokal: 34 lulus, 1 skip (GRU).

## Fase 5c — Pembanding adil `uniform_fullaug` (8 Des 2026)

Dijalankan via Kaggle API (script kernel `maximusquinnhertada/tempobis-stress-fullaug`,
commit `1b29fe3`, GPU). 1600 npz restored, 35 test lulus (termasuk GRU). Hanya 15 run
`uniform_fullaug` yang baru dilatih; run lain di-resume dari `results_stress`.
Output lokal: `Maxi/Project/TempoBIS_outputs/stress_fullaug/`.

Uniform + full tempo aug (vs uniform): clean 0,727 ± 0,240.
Drop core 0,006 · warp 0,022 · hold 0,020. Worst core 0,697 · warp 0,653 · hold 0,682.
Δdrop vs uniform: core −0,013 (p = 0,022) · warp −0,026 (p = 1,8e-4) · hold −0,040 (p = 1,2e-4).

**Motion-aware − full aug, berpasangan** (n = 15 fold×seed; per fold = rata-rata 3 seed):

| | clean | core pert. | warp pert. | hold pert. | warp drop | hold drop | warp worst |
|---|---|---|---|---|---|---|---|
| Δ mean | −0,025 | −0,017 | −0,000 | −0,003 | −0,025 | −0,023 | +0,031 |
| p (n = 15) | 0,041 | 0,23 | 0,93 | 0,89 | 6,1e-5 | 0,0043 | 0,055 |
| fold MA lebih baik | 2/5 | 2/5 | 2/5 | 2/5 | 5/5 (drop lebih kecil) | 5/5 | 4/5 |

Titik ekstrem: warp 4× MA 0,712 vs FA 0,666 · hold 0,25× 0,696 vs 0,685 · core 4× 0,709 vs 0,706.

**Interpretasi:**
1. Augmentasi yang mencakup jenis gangguan yang sama menutup sebagian besar celah. F1 rata-rata
   di bawah gangguan setara antara MA dan full aug (warp 0,704 vs 0,705; hold 0,704 vs 0,707).
   Di core, full aug sedikit lebih tinggi (tidak signifikan).
2. MA lebih invarian: drop lebih kecil di semua 5 fold untuk warp dan hold. Tapi full aug punya clean
   lebih tinggi (+0,025, p = 0,041; terutama fold signer 1, −0,08), jadi performa absolutnya impas.
3. MA unggul di kasus terburuk warp (+0,031, 4/5 fold, p = 0,055) dan di warp 4×.
4. **Klaim yang didukung data:** motion-aware memberi ketahanan setara augmentasi tempo yang
   lengkap, tanpa perlu tahu jenis gangguan saat training dan tanpa data tambahan, dengan
   kurva yang paling datar. Klaim "lebih akurat dari augmentasi" tidak didukung.
5. Langkah alami berikutnya (opsional): motion_aware + full aug, untuk melihat apakah keduanya
   saling melengkapi (clean dari aug + invariansi dari MA).

## Fase 5d — Motion-aware + full tempo aug (8 Des 2026)

Kernel `maximusquinnhertada/tempobis-stress-mafullaug`, commit `b0d4151`. Hasil
`uniform_fullaug` di-overlay dari kernel sebelumnya; 36 test lulus; hanya 15 run baru.
Output lokal: `Maxi/Project/TempoBIS_outputs/stress_mafullaug/` (summary, CSV, figure, log).

Rata-rata atas fold:

| Metode | clean | warp pert. | hold pert. | warp drop | hold drop | warp worst |
|---|---|---|---|---|---|---|
| uniform | 0.706 | 0.657 | 0.646 | 0.048 | 0.060 | 0.556 |
| uniform_fullaug | 0.727 | 0.705 | 0.707 | 0.022 | 0.020 | 0.653 |
| motion_aware | 0.701 | 0.704 | 0.704 | −0.003 | −0.003 | 0.684 |
| motion_aware_fullaug | 0.694 | 0.698 | 0.701 | −0.004 | −0.007 | 0.677 |

**MA+aug − MA** (n = 15): semua |Δ| ≤ 0,009, p ≥ 0,36, arah per fold campur.
Augmentasi tidak menambah apa pun pada motion-aware.

**MA+aug − uniform+aug:** clean −0,033 (p = 0,0015, 0/5 fold) · core pert. −0,024 (p = 0,041) ·
warp pert. −0,007 (p = 0,49) · hold pert. −0,006 (p = 0,76) · drop warp −0,026 (p = 1,2e-4) ·
drop hold −0,027 (p = 0,008) · worst warp +0,025 (p = 0,083, 4/5 fold).

Titik ekstrem: warp 4× MA 0,712 · MA+aug 0,706 · U+aug 0,666 · U 0,569.

**Interpretasi:**
1. Tidak saling melengkapi. Keuntungan clean dari augmentasi (+0,021 pada uniform) tidak
   muncul pada motion-aware.
2. Ini konsisten dengan mekanisme: kalau normalisasi motion-aware (hampir) invarian terhadap
   core/warp/hold, salinan augmentasi menjadi hampir duplikat setelah dinormalisasi. Model praktis
   tidak melihat data baru. (Dugaan; bisa diverifikasi dengan jarak fitur augmented vs asli.)
3. Kenaikan clean uniform+aug kemungkinan berasal dari keragaman input (efek regularisasi), yang
   hilang ketika input sudah dinormalisasi invarian.
4. Gambaran akhir:
   - **uniform + full aug:** clean tertinggi di antara metode robust, tapi butuh tahu jenis
     gangguan dan 3× data latih; masih turun di ekstrem (warp 4× 0,666).
   - **motion-aware:** tanpa augmentasi, kurva paling datar, worst-case terbaik; clean −0,025
     terhadap uniform+aug.

## Fase 6 — Analisis error (8 Des 2026)

Kernel CPU `maximusquinnhertada/tempobis-phase6` (v3), skrip `scripts/phase6_analysis.py`,
input: landmarks + prediksi clean `results_stress` (90 run). Output lokal:
`Maxi/Project/TempoBIS_outputs/phase6/phase6/` (`phase6_report.md` + CSV A–G).

**Signer 3 = confound framing/visibilitas, bukan kecepatan:**
- Tangan terdeteksi saat istirahat: signer 3 median 0,89; signer lain 0,00–0,05.
  64% video signer 3 punya tangan terlihat saat istirahat, signer lain 0%.
- Flag deteksi di luar segmen aktif (yang dilihat model): signer 3 0,47, lainnya 0,00–0,03.
- Pergeseran fitur vs signer lain (|Δmean|/std): fase istirahat flags **4,32** (lainnya 0,28–0,43),
  lhand 1,18, rhand 0,96. Di fase isyarat, flags 0,64 dan tangan 0,10–0,24 (setara signer lain).
- Akurasi menurut proporsi frame dengan tangan terdeteksi (uniform): >0,95 → 0,156 (110 video).
  **Semua 110 video itu milik signer 3.** 0,8–0,95 → 0,552 (78/104 signer 3).
- 16/32 kelas recall < 0,2 di signer 3 (signer lain: 0). Prediksi salah menumpuk ke beberapa kelas
  "sink": Pagi 242, Siang 163, Hijau 145, Datang 127, Kuning 111. Tanda pergeseran sistematis.
- Kecepatan bukan penyebab: durasi segmen isyarat signer 3 1,20 s; signer 4 1,17 s, tapi signer 4
  akurasinya 0,69–0,77.
- Framing: lebar bahu / lebar gambar signer 3 0,159 (signer 1 0,163; 4 0,149), jadi tidak ekstrem.
  Yang beda adalah tangan yang tetap di dalam frame saat istirahat.

**Kelas sulit (pooled, semua fold):** Cari, Lagi, Pagi. Pasangan tertukar terbanyak:
Lagi→Berangkat, Sore↔Siang, Cari→Keluarga, Hari→Malam (konsisten di ketiga metode).
Motion-aware punya sink "Pagi" (precision 0,25; mis. Siapa/Merah/Saya/Kapan → Pagi).

**Kecepatan alami (kuartil durasi di dalam signer):** pola U terbalik lemah, sama untuk semua
metode (uniform 0,70/0,75/0,78/0,73; MA 0,70/0,75/0,77/0,73). Spearman ρ ≈ +0,05–0,06.
Variasi kecepatan alami di dataset ini kecil pengaruhnya; perbedaan metode hanya muncul di
bawah gangguan sintetis.

**Cek duplikat augmentasi (300 video, random_tempo ×2):** jarak salinan augmentasi ke aslinya
dibagi jarak rata-rata antar video sekelas: uniform 0,52, motion-aware **0,23**. Salinan
augmentasi di bawah motion-aware 2,3× lebih dekat ke aslinya (bukan duplikat persis, tapi jauh
lebih mirip). Ini mendukung penjelasan kenapa augmentasi tidak menambah apa pun pada MA (Fase 5d).

### Fase 6b — Kontrol confound fase istirahat (kode siap, belum dijalankan)

- `features.rest_hands: collapse` (`configs/rest_collapse.yaml`): di luar segmen isyarat
  (`active_segment`, berbasis tinggi pergelangan), titik tangan ditempel ke pergelangan pose dan flag
  deteksi = 0, untuk semua signer.
- `features.detection_flags: false` (`configs/rest_noflags.yaml`): kedua flag deteksi di-nol-kan.
- Masing-masing: uniform + motion_aware, LOSO 5 fold × 3 seed, stress test sama dengan
  `results_stress`. Split dan seed identik, jadi bisa dipasangkan dengan run "keep" yang sudah ada.
- Test lokal: 38 lulus, 1 skip.
