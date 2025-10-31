# 🎤 PANDUAN PENGGUNAAN SISTEM MFCC

## 📋 Yang Ada Sekarang (Sangat Sederhana):

### File Yang Dipakai:
1. **mfcc_extractor_simple.py** - Sistem utama MFCC
2. **demo_final.py** - Demo script 
3. **suarasaya.wav** - File audio contoh Anda
4. **requirements.txt** - Dependencies
5. **README_ID.md** - Dokumentasi

## 🚀 CARA MENGGUNAKAN:

### 1. Instalasi
```bash
pip install -r requirements.txt
```

### 2. Jalankan Demo
```bash
python3 demo_final.py
```

### 3. Hasil Yang Dihasilkan:
```
final_demo_mfcc.npy         - Data MFCC mentah (13×115 matriks)
final_demo_features.csv     - Format tabel untuk analisis
final_demo_ml_vector.npy    - Vektor untuk machine learning
```

## 💻 Cara Pakai dalam Code:

### Contoh 1: Dasar
```python
from mfcc_extractor_simple import MFCCExtractor

# Inisialisasi
extractor = MFCCExtractor()

# Ekstrak MFCC dari file
hasil = extractor.extract_from_file("suarasaya.wav")

# Simpan hasil
extractor.save_results(hasil, "output_name")
```

### Contoh 2: Custom Parameters
```python
# Pakai sample rate dan MFCC koefisien custom
extractor = MFCCExtractor(sr=22050, n_mfcc=20)
hasil = extractor.extract_from_file("audio.wav")
```

## 📊 Output Yang Didapat:

Setelah menjalankan `demo_final.py`, Anda mendapat:

```
✅ HASIL EKSTRAKSI:
   📁 File: suarasaya.wav
   ⏱️ Durasi: 3.67 detik
   📐 Bentuk MFCC: (13, 115)
   📊 Mean: -15.1655
   📊 Std: 88.8224

🎯 Koefisien MFCC:
   MFCC  1: -268.1844
   MFCC  2: 124.2091
   MFCC  3: 15.2881
   MFCC  4: 4.4291
   MFCC  5: -17.7031
```

## 📁 Cara baca output:

### 1. File .npy (NumPy Array)
```python
import numpy as np

# Load data MFCC mentah
mfcc_data = np.load("final_demo_mfcc.npy")
print(f"Shape: {mfcc_data.shape}")  # (13, 115)

# Load vektor ML
ml_vector = np.load("final_demo_ml_vector.npy")
print(f"Feature vector size: {len(ml_vector)}")  # 30 features
```

### 2. File .csv (Excel/CSV)
```python
import pandas as pd

# Baca data tabular
df = pd.read_csv("final_demo_features.csv")
print(df.head())
```

## 🔧 Parameters Yang Bisa Diubah:

```python
MFCCExtractor(
    sr=16000,        # Sample rate (Hz)
    n_mfcc=13        # Jumlah koefisien MFCC
)
```

## 📖 Dokumentasi Pydoc:

Karena sistem sederhana ini menggunakan satu kelas, dokumentasi bisa diakses dengan:

```python
# Di Python console
from mfcc_extractor_simple import MFCCExtractor
help(MFCCExtractor)
```

Atau jalankan:
```bash
python3 -c "from mfcc_extractor_simple import MFCCExtractor; help(MFCCExtractor)"
```

## 🎯 Untuk Machine Learning:

File `final_demo_ml_vector.npy` berisi 30 fitur siap pakai:
- 26 fitur: mean & std dari 13 koefisien MFCC
- 4 fitur tambahan: global mean, std, duration, sample rate

```python
import numpy as np

# Load untuk ML
features = np.load("final_demo_ml_vector.npy")
print(f"Ready for ML: {features.shape}")  # (30,)
```

## ⚡ QUICK START:

1. **Demo**: `python3 demo_final.py`
2. **Baca output**: Lihat file yang dihasilkan
3. **Gunakan data**: Load file .npy atau .csv untuk analisis

## 🎉 SUDAH SIAP!

Sistem ini sudah production-ready dan sangat mudah digunakan!