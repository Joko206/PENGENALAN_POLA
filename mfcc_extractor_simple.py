#!/usr/bin/env python3
"""
Sistem Ekstraksi Fitur MFCC untuk Voice - Bahasa Indonesia
========================================================

Sistem sederhana untuk mengekstrak fitur MFCC dari file audio suara.
Digunakan untuk analisis pola suara dan pengenalan suara.

Instalasi Dependencies:
pip install librosa numpy pandas soundfile

Cara Penggunaan:
python mfcc_extractor_simple.py

Hasil akan disimpan dalam format:
- CSV untuk analisis data
- NumPy array untuk machine learning
"""

import librosa
import numpy as np
import pandas as pd
import os
from datetime import datetime


class MFCCExtractor:
    """
    Kelas sederhana untuk ekstraksi fitur MFCC dari audio.
    
    Fungsi utama:
    - Ekstraksi MFCC dari file audio
    - Analisis statistik fitur
    - Penyimpanan hasil dalam berbagai format
    """
    
    def __init__(self, sr=16000, n_mfcc=13):
        """
        Inisialisasi ekstraktor MFCC.
        
        Args:
            sr (int): Sample rate (default: 16000)
            n_mfcc (int): Jumlah koefisien MFCC (default: 13)
        """
        self.sr = sr
        self.n_mfcc = n_mfcc
        print(f"✅ MFCC Extractor siap - Sample Rate: {sr}Hz, Koefisien: {n_mfcc}")
    
    def extract_from_file(self, audio_path):
        """
        Ekstrak MFCC dari file audio.
        
        Args:
            audio_path (str): Path ke file audio
            
        Returns:
            dict: Hasil ekstraksi MFCC
        """
        try:
            print(f"📁 Memuat audio: {audio_path}")
            
            # Load audio
            y, sr = librosa.load(audio_path, sr=self.sr)
            duration = len(y) / sr
            
            print(f"✅ Audio berhasil dimuat - Durasi: {duration:.2f}s")
            
            # Ekstraksi MFCC
            print("🔧 Mengekstrak fitur MFCC...")
            mfccs = librosa.feature.mfcc(
                y=y, 
                sr=sr, 
                n_mfcc=self.n_mfcc,
                n_fft=2048,
                hop_length=512
            )
            
            # Hitung statistik
            mfcc_mean = np.mean(mfccs)
            mfcc_std = np.std(mfccs)
            mfcc_min = np.min(mfccs)
            mfcc_max = np.max(mfccs)
            
            # Koefisien rata-rata
            coef_means = [np.mean(mfccs[i, :]) for i in range(self.n_mfcc)]
            
            hasil = {
                'filename': os.path.basename(audio_path),
                'duration': duration,
                'sample_rate': sr,
                'mfcc_shape': mfccs.shape,
                'mfcc_mean': mfcc_mean,
                'mfcc_std': mfcc_std,
                'mfcc_min': mfcc_min,
                'mfcc_max': mfcc_max,
                'mfcc_data': mfccs,
                'coefficient_means': coef_means
            }
            
            print(f"✅ MFCC berhasil diekstrak - Bentuk: {mfccs.shape}")
            
            return hasil
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def save_results(self, hasil, base_name):
        """
        Simpan hasil ekstraksi dalam berbagai format.
        
        Args:
            hasil (dict): Hasil ekstraksi MFCC
            base_name (str): Nama dasar file output
        """
        if not hasil:
            print("❌ Tidak ada data untuk disimpan")
            return
        
        try:
            print("💾 Menyimpan hasil...")
            
            # 1. Simpan array MFCC
            mfcc_file = f"{base_name}_mfcc.npy"
            np.save(mfcc_file, hasil['mfcc_data'])
            print(f"   ✅ Data MFCC: {mfcc_file}")
            
            # 2. Simpan CSV
            csv_file = f"{base_name}_features.csv"
            self._save_to_csv(hasil, csv_file)
            print(f"   ✅ CSV fitur: {csv_file}")
            
            # 3. Simpan vektor ML
            ml_file = f"{base_name}_ml_vector.npy"
            self._save_ml_vector(hasil, ml_file)
            print(f"   ✅ Vektor ML: {ml_file}")
            
            print("✅ Semua file berhasil disimpan!")
            
        except Exception as e:
            print(f"❌ Error menyimpan file: {e}")
    
    def _save_to_csv(self, hasil, filename):
        """Simpan hasil ke file CSV."""
        data = {
            'filename': [hasil['filename']],
            'duration': [hasil['duration']],
            'sample_rate': [hasil['sample_rate']],
            'mfcc_mean': [hasil['mfcc_mean']],
            'mfcc_std': [hasil['mfcc_std']],
            'mfcc_min': [hasil['mfcc_min']],
            'mfcc_max': [hasil['mfcc_max']],
            'num_coefficients': [hasil['mfcc_shape'][0]],
            'num_frames': [hasil['mfcc_shape'][1]]
        }
        
        # Tambah koefisien rata-rata
        for i, coef_mean in enumerate(hasil['coefficient_means']):
            data[f'mfcc_{i+1}_mean'] = [coef_mean]
        
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False)
    
    def _save_ml_vector(self, hasil, filename):
        """Simpan vektor fitur untuk machine learning."""
        feature_vector = []
        
        # Tambah mean dan std untuk setiap koefisien
        for i in range(hasil['mfcc_shape'][0]):
            coef_data = hasil['mfcc_data'][i, :]
            feature_vector.extend([np.mean(coef_data), np.std(coef_data)])
        
        # Tambah statistik global
        feature_vector.extend([
            hasil['mfcc_mean'],
            hasil['mfcc_std'],
            hasil['duration'],
            hasil['sample_rate']
        ])
        
        np.save(filename, np.array(feature_vector))
    
    def process_multiple_files(self, folder_path, pattern="*.wav"):
        """
        Proses multiple file audio dalam folder.
        
        Args:
            folder_path (str): Path ke folder
            pattern (str): Pola file (default: "*.wav")
        """
        import glob
        
        files = glob.glob(os.path.join(folder_path, pattern))
        if not files:
            print(f"❌ Tidak ada file ditemukan: {pattern}")
            return []
        
        print(f"📁 Ditemukan {len(files)} file untuk diproses")
        
        results = []
        for i, file_path in enumerate(files, 1):
            print(f"\n📂 Memproses file {i}/{len(files)}")
            
            hasil = self.extract_from_file(file_path)
            if hasil:
                base_name = f"file_{i:03d}"
                self.save_results(hasil, base_name)
                results.append(hasil)
        
        print(f"\n🎉 Selesai! {len(results)} file berhasil diproses")
        return results


def main():
    """Fungsi utama untuk menjalankan demo."""
    print("🎤 SISTEM EKSTRAKSI FITUR MFCC")
    print("=" * 50)
    print("Sistem sederhana untuk analisis pola suara")
    
    # Inisialisasi extractor
    extractor = MFCCExtractor()
    
    # Cek file suara
    audio_file = "suarasaya.wav"
    if not os.path.exists(audio_file):
        print(f"❌ File {audio_file} tidak ditemukan")
        return
    
    print(f"\n🔧 Memproses {audio_file}...")
    
    # Ekstraksi MFCC
    hasil = extractor.extract_from_file(audio_file)
    
    if hasil:
        print("\n📊 HASIL EKSTRAKSI:")
        print(f"   📁 File: {hasil['filename']}")
        print(f"   ⏱️ Durasi: {hasil['duration']:.2f} detik")
        print(f"   📐 Bentuk MFCC: {hasil['mfcc_shape']}")
        print(f"   📊 Mean: {hasil['mfcc_mean']:.4f}")
        print(f"   📊 Std: {hasil['mfcc_std']:.4f}")
        
        print(f"\n🎯 5 Koefisien MFCC Pertama:")
        for i in range(5):
            print(f"   MFCC {i+1:2d}: {hasil['coefficient_means'][i]:>8.4f}")
        
        # Simpan hasil
        extractor.save_results(hasil, "suarasaya")
        
        print(f"\n🚀 Data siap untuk machine learning!")
        print(f"📋 File yang dihasilkan:")
        print(f"   • suarasaya_mfcc.npy - Data MFCC mentah")
        print(f"   • suarasaya_features.csv - Format tabel")
        print(f"   • suarasaya_ml_vector.npy - Vektor ML")
    
    else:
        print("❌ Gagal memproses file audio")


if __name__ == "__main__":
    main()