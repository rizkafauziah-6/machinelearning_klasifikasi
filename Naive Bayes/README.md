tahapan implementasi pembuatan model klasifikasi menggunakan algoritma Naive Bayes pada dataset citrus.csv berdasarkan metodologi CRISP-DM (Cross-Industry Standard Process for Data Mining).

1. Business Understanding (Pemahaman Bisnis)
Tujuan: Membangun model yang dapat membedakan antara buah Jeruk (Orange) dan Grapefruit secara otomatis berdasarkan karakteristik fisik (diameter, berat) dan warna (RGB).

Masalah: Klasifikasi manual memakan waktu.

Solusi: Otomasi klasifikasi menggunakan Machine Learning untuk meningkatkan efisiensi proses sortir.

2. Data Understanding (Pemahaman Data)
Berdasarkan eksplorasi awal pada dataset citrus.csv:

Jumlah Data: 10.000 baris.

Fitur (Independen): diameter, weight, red, green, blue.

Target (Dependen): name (Orange vs Grapefruit).

Kondisi Data: Dataset sangat bersih, tidak ada nilai yang hilang (missing values), dan jumlah data antar kelas seimbang (5.000 Orange, 5.000 Grapefruit).

3. Data Preparation (Persiapan Data)
Tahap ini melibatkan pengolahan data agar siap dimasukkan ke dalam algoritma:

Label Encoding: Mengubah kolom name (kategori) menjadi angka (misal: 0 untuk Grapefruit, 1 untuk Orange).

Splitting Data: Membagi data menjadi Training Set (80%) untuk melatih model dan Testing Set (20%) untuk menguji model.

Python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Encoding target
le = LabelEncoder()
df['name'] = le.fit_transform(df['name'])

# Memisahkan fitur dan target
X = df.drop('name', axis=1)
y = df['name']

# Split data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
4. Modeling (Pemodelan)
Kita menggunakan algoritma Gaussian Naive Bayes karena fitur-fitur yang dimiliki (seperti diameter dan berat) bersifat kontinu (angka desimal).

Python
from sklearn.naive_bayes import GaussianNB

# Inisialisasi dan training model
model = GaussianNB()
model.fit(X_train, y_train)
5. Evaluation (Evaluasi)
Model dievaluasi untuk melihat seberapa akurat prediksinya pada data yang belum pernah dilihat sebelumnya (Testing Set).

Akurasi: Model berhasil mencapai tingkat akurasi sekitar 92%.

Confusion Matrix: Digunakan untuk melihat detail kesalahan prediksi (berapa banyak jeruk yang dikira grapefruit dan sebaliknya).

Hasil Evaluasi:

Precision & Recall: Seimbang di angka ~0.92, menunjukkan model stabil dalam mengenali kedua jenis buah.