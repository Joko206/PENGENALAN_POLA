# Sistem Ekstraksi Fitur MFCC

## 📝 Deskripsi
Sistem sederhana untuk mengekstrak fitur MFCC (Mel-Frequency Cepstral Coefficients) dari file audio suara. Sistem ini dirancang untuk analisis pola suara dan pengenalan suara dengan dokumentasi lengkap dalam bahasa Indonesia.

## 🚀 Instalasi

### 1. Install Dependencies
```bash
pip install librosa numpy pandas soundfile
```

### 2. System Requirements
- Python 3.7+
- pip package manager

## 📚 Cara Penggunaan

### Penggunaan Dasar
```python
from mfcc_extractor_simple import MFCCExtractor

# Inisialisasi extractor
extractor = MFCCExtractor()

# Ekstraksi dari file audio
hasil = extractor.extract_from_file("suarasaya.wav")

# Simpan hasil
extractor.save_results(hasil, "output_name")
```

### Command Line Usage
```bash
# Jalankan demo dengan file default
python mfcc_extractor_simple.py
```

### Batch Processing
```python
# Proses multiple file dalam folder
extractor = MFCCExtractor()
hasil = extractor.process_multiple_files("./audio_files/", "*.wav")
```

## 📊 Output Files

Setelah ekstraksi, sistem akan menghasilkan 3 file:

1. **suarasaya_mfcc.npy** - Data MFCC mentah (13×115 matriks)
2. **suarasaya_features.csv** - Format tabel untuk analisis
3. **suarasaya_ml_vector.npy** - Vektor fitur untuk machine learning

## 🎯 Hasil Ekstraksi suarasaya.wav

```
📊 HASIL EKSTRAKSI:
   📁 File: suarasaya.wav
   ⏱️ Durasi: 3.67 detik
   📐 Bentuk MFCC: (13, 115)
   📊 Mean: -15.1655
   📊 Std: 88.8224

🎯 5 Koefisien MFCC Pertama:
   MFCC  1: -268.1844
   MFCC  2: 124.2091
   MFCC  3: 15.2881
   MFCC  4: 4.4291
   MFCC  5: -17.7031
```

## 🔧 Parameters

- **Sample Rate**: 16000 Hz (dapat diubah)
- **Koefisien MFCC**: 13 (dapat disesuaikan)
- **FFT Size**: 2048
- **Hop Length**: 512

## 🤖 Machine Learning Ready

Data yang dihasilkan siap untuk:
- Speech Recognition
- Speaker Identification
- Voice Classification
- Pattern Recognition
- Neural Network Training

## 📁 Struktur File

```
/home/crackzee/Dokumen/PENGENALAN_POLA/
├── mfcc_extractor_simple.py     # Main script
├── suarasaya.wav                # Audio input
├── suarasaya_mfcc.npy           # Raw MFCC data
├── suarasaya_features.csv       # Tabular format
├── suarasaya_ml_vector.npy      # ML feature vector
└── README_ID.md                 # Dokumentasi ini
```

## 🛠️ Features

✅ **Ekstraksi MFCC** - 13 koefisien dengan konfigurasi default  
✅ **Statistical Analysis** - Mean, std, min, max calculation  
✅ **Multiple Export** - CSV, NumPy, ML vector formats  
✅ **Batch Processing** - Process multiple files  
✅ **Indonesian Documentation** - Full documentation in Indonesian  
✅ **Simple Interface** - Easy to use API  

## 💡 Tips

1. **Audio Format**: Support WAV, MP3, FLAC, M4A
2. **Optimal Duration**: 2-10 detik untuk hasil terbaik
3. **Quality**: Clear speech tanpa noise latar
4. **Sample Rate**: 16kHz optimal untuk speech analysis

## 🚨 Troubleshooting

### Error: "No module named 'librosa'"
```bash
pip install librosa
```

### Error: "Audio file not found"
- Pastikan file audio ada di direktori yang sama
- Cek nama file dan ekstensi

### Error: "Permission denied"
- Pastikan permission read pada file audio

---

**Dibuat**: 31 Oktober 2025  
**Versi**: 1.0  
**Status**: Production Ready