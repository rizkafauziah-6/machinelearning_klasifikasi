Tahapan pembuatan model klasifikasi menggunakan algoritma Decision Tree (Pohon Keputusan) dengan dataset citrus.csv, yang disusun berdasarkan tahapan CRISP-DM.

1. Business Understanding
Tujuan proyek ini adalah membangun model prediktif yang mampu mengklasifikasikan jenis buah sitrus (Orange atau Grapefruit) berdasarkan fitur fisik. Berbeda dengan Naive Bayes yang berbasis probabilitas, Decision Tree akan mencari aturan pemisahan (splitting rules) yang paling optimal untuk mengelompokkan data.

2. Data Understanding
Berdasarkan analisis sebelumnya, dataset memiliki 10.000 sampel dengan fitur diameter, weight, serta nilai warna red, green, dan blue. Algoritma Decision Tree sangat baik dalam menangani hubungan non-linear antar fitur-fitur ini.

3. Data Preparation
Sama seperti sebelumnya, kita perlu melakukan encoding pada target dan membagi data menjadi set pelatihan dan pengujian.

Python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Memuat dataset
df = pd.read_csv('citrus.csv')

# Encoding target: grapefruit -> 0, orange -> 1
le = LabelEncoder()
df['name'] = le.fit_transform(df['name'])

# Memisahkan Fitur dan Target
X = df.drop('name', axis=1)
y = df['name']

# Split data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
4. Modeling
Pada tahap ini, kita menggunakan DecisionTreeClassifier. Kita bisa mengatur parameter seperti max_depth untuk mencegah model menjadi terlalu kompleks (overfitting).

Python
# Inisialisasi model Decision Tree
# Kita batasi kedalaman pohon (max_depth) agar mudah divisualisasikan
dt_model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)

# Melatih model
dt_model.fit(X_train, y_train)
5. Evaluation
Kami mengevaluasi performa model menggunakan metrik akurasi dan melihat bagaimana struktur pohon keputusan yang terbentuk.

Shutterstock

Python
# Prediksi
y_pred = dt_model.predict(X_test)

# Evaluasi Akurasi
accuracy = accuracy_score(y_test, y_pred)
print(f"Akurasi Decision Tree: {accuracy * 100:.2f}%")

# Confusion Matrix
plt.figure(figsize=(7,5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix - Decision Tree')
plt.show()

# Visualisasi Struktur Pohon
plt.figure(figsize=(15,10))
plot_tree(dt_model, feature_names=X.columns, class_names=le.classes_, filled=True)
plt.title("Visualisasi Aturan Decision Tree")
plt.show()
6. Deployment
Model Decision Tree memberikan keunggulan berupa Interpretability (mudah dijelaskan). Kita bisa melihat fitur mana yang paling berpengaruh (misalnya diameter biasanya menjadi pemisah utama).

Python
# Melihat fitur yang paling penting
importances = pd.DataFrame({'feature': X.columns, 'importance': dt_model.feature_importances_})
importances = importances.sort_values('importance', ascending=False)
print("\nFitur Paling Berpengaruh:")
print(importances)