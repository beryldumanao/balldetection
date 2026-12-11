# Ball Color Detection (Python + OpenCV)

Aplikasi sederhana berbasis Python dan OpenCV untuk mendeteksi warna bola menggunakan kamera secara real-time.

Program mendeteksi objek berdasarkan warna dan memberikan label sesuai hasil deteksi:

- 🔴 **Merah** → Kotak merah dengan label `RED BALL`.
- 🔵 **Biru** → Kotak biru dengan label `BLUE BALL`.
- 🟡 **Warna lain** → Kotak kuning dengan label `OTHER BALL`.
- Jika tidak ada objek yang terdeteksi, program tidak menampilkan kotak deteksi.

Proses deteksi warna menggunakan ruang warna **HSV (Hue, Saturation, Value)** dengan bantuan library OpenCV.

## 1. Features

- Real-time color detection menggunakan webcam.
- Deteksi bola berwarna merah dan biru.
- Identifikasi objek dengan warna lain.
- Bounding box untuk menandai objek yang terdeteksi.
- Label otomatis berdasarkan warna objek.
- Pengaturan sumber kamera melalui parameter `--source`.

## 2. Requirements

Pastikan perangkat sudah memiliki:

- Python 3.9 atau lebih baru.
- Webcam atau kamera USB.
- pip (Python Package Installer).
- OpenCV.
- NumPy.

## 3. Installation

Clone repository GitHub:

```bash
git clone https://github.com/beryl dumanao/balldetection.git
```

Masuk ke direktori project:

```bash
cd balldetection
```

Install semua dependency:

```bash
python -m pip install -r requirements.txt
```

Jika instalasi melalui `requirements.txt` tidak tersedia, gunakan:

```bash
python -m pip install opencv-python numpy
```

## 4. How to Run

Jalankan program menggunakan kamera default:

```bash
python balldetection.py
```

### Menggunakan USB Camera

Jika menggunakan kamera eksternal, jalankan:

```bash
python balldetection.py --source 1
```

Keterangan:

- `--source 0` : Menggunakan kamera utama/default.
- `--source 1` : Menggunakan kamera USB atau kamera eksternal.

**Catatan:** Pastikan kamera tidak sedang digunakan oleh aplikasi lain.

Untuk menghentikan program, tekan tombol **Q** pada jendela kamera.

## 5. How It Works

Program bekerja melalui beberapa tahapan:

1. **Camera Initialization**

   Program membuka kamera menggunakan fungsi `cv2.VideoCapture()`.

2. **Frame Capture**

   Kamera mengambil gambar secara terus-menerus untuk diproses secara real-time.

3. **Color Space Conversion**

   Setiap frame dikonversi dari format BGR menjadi HSV agar proses identifikasi warna lebih mudah dilakukan.

4. **Color Detection**

   Program menggunakan `cv2.inRange()` untuk membuat mask berdasarkan rentang warna merah dan biru.

5. **Noise Reduction**

   Operasi morfologi digunakan untuk mengurangi noise pada hasil deteksi.

6. **Contour Detection**

   Fungsi `cv2.findContours()` digunakan untuk menemukan area objek berdasarkan mask yang dihasilkan.

7. **Object Identification**

   Kontur dengan luas terbesar yang memenuhi batas minimum dipilih sebagai objek yang terdeteksi.

8. **Bounding Box and Label**

   Program menggambar kotak di sekitar objek dan memberikan label:
   - `RED BALL`
   - `BLUE BALL`
   - `OTHER BALL`

## 6. Configuration

Pengaturan deteksi dapat disesuaikan melalui kode Python.

Contoh parameter:

```python
CAMERA_INDEX = 0
MIN_CONTOUR_AREA = 800
```

Penjelasan:

- `CAMERA_INDEX`: Menentukan sumber kamera yang digunakan.
- `MIN_CONTOUR_AREA`: Menentukan luas minimum objek agar dianggap valid.

Semakin besar nilai `MIN_CONTOUR_AREA`, semakin besar objek yang harus terdeteksi.

Rentang HSV juga dapat disesuaikan dengan kondisi pencahayaan dan warna bola.

## 7. Notes and Limitations

Beberapa faktor yang dapat memengaruhi hasil deteksi:

- Intensitas dan kondisi pencahayaan.
- Pantulan cahaya pada permukaan bola.
- Jarak antara kamera dan objek.
- Kesamaan warna objek dengan latar belakang.
- Noise pada gambar kamera.

Deteksi `OTHER BALL` merupakan pendekatan sederhana untuk mengenali objek dengan warna selain merah dan biru. Program belum menggunakan pengenalan bentuk untuk memastikan bahwa objek tersebut benar-benar berbentuk bola.

Jika terdapat beberapa objek sekaligus, program versi ini memilih kandidat berdasarkan kontur dengan luas terbesar.

## 8. Project Structure

```text
balldetection/
│
├── README.md
├── balldetection.py
├── balldetection.jpg
└── requirements.txt
```

## 9. Technologies Used

- **Python** – Programming language.
- **OpenCV** – Image processing and computer vision.
- **NumPy** – Numerical computation.
- **HSV Color Space** – Color identification.
- **Contour Detection** – Object detection.

## 10. Author

Developed by **beryl dumanao**.

GitHub Repository:

https://github.com/beryl dumanao/balldetection
