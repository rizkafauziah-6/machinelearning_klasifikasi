tahapan implementasi untuk membuat model klasifikasi menggunakan algoritma Support Vector Machine (SVM) pada dataset citrus.csv berdasarkan metodologi CRISP-DM.

1. Business Understanding
Tujuan: Mengembangkan model prediktif yang mampu membedakan antara buah Orange dan Grapefruit secara akurat berdasarkan parameter fisik dan warna. SVM dipilih karena efektivitasnya dalam menangani ruang fitur berdimensi tinggi dan kemampuannya mencari hyperplane optimal yang memisahkan kedua kelas.

2. Data Understanding
Berdasarkan dataset yang diunggah:

Fitur: diameter, weight, red, green, blue.

Target: name (Orange, Grapefruit).

Karakteristik: Data numerik kontinu pada fitur memerlukan perhatian khusus (skalasi) karena SVM sangat sensitif terhadap rentang nilai (misal: nilai weight ratusan, sedangkan diameter satuan).

3. Data Preparation
Tahapan krusial untuk SVM:

Label Encoding: Mengubah target kategori menjadi numerik (0 dan 1).

Feature Scaling (Standardization): Ini wajib untuk SVM. Fitur harus diskalakan agar memiliki rata-rata 0 dan standar deviasi 1 menggunakan StandardScaler. Tanpa ini, fitur dengan rentang besar akan mendominasi model.

Train-Test Split: Membagi data (misal 80:20).

Python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Encoding target
le = LabelEncoder()
df['name'] = le.fit_transform(df['name'])

X = df.drop('name', axis=1)
y = df['name']

# Scaling fitur (Wajib untuk SVM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
4. Modeling
Menggunakan SVC (Support Vector Classification). Kita dapat memilih kernel (seperti linear atau rbf) sesuai dengan sebaran data.

Python
from sklearn.svm import SVC

# Inisialisasi model dengan kernel RBF (default)
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale')

# Training model
svm_model.fit(X_train, y_train)
5. Evaluation
Mengevaluasi sejauh mana hyperplane yang dibuat mampu menggeneralisasi data baru.

Python
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = svm_model.predict(X_test)

print(f"Akurasi SVM: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
