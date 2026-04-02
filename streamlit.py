import streamlit as st
import pandas as pd
import joblib

# Judul Aplikasi
st.title("🎓 Aplikasi Prediksi Kelulusan Mahasiswa")
st.write("Silakan upload file CSV data mahasiswa untuk melihat hasil prediksinya.")

# Import Model dan Label Encoder
model = joblib.load('model_rf.joblib')
le = joblib.load('label_encoder.joblib')

# Upload file
uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

# Cek dan Jalankan fungsi prediksi jika ada file data
if uploaded_file is not None:
    
    # Baca datanya
    df = pd.read_csv(uploaded_file, sep=';')
    
    st.write("Data yang diupload (5 baris pertama):")
    st.dataframe(df.head())

    # Munculkan tombol prediksi
    if st.button("Mulai Prediksi"):
        
        # Buat salinan data agar data aslinya tidak rusak
        df_proses = df.copy()

        # Hapus kolom Status
        df_proses = df_proses.drop('Status', axis=1)

        # Lakukan prediksi menggunakan model
        prediksi_angka = model.predict(df_proses)
        
        # Kembalikan label
        prediksi_teks = le.inverse_transform(prediksi_angka)
        
        # Tambahkan kolom baru di data asli yang berisi hasil prediksi
        df['Prediksi_Status'] = prediksi_teks
        
        st.success("Prediksi Selesai!")
        
        # Tampilkan hasilnya
        st.write("Data Hasil Prediksi (5 baris pertama)):")
        st.dataframe(df.head())

        # Fitur untuk download hasil
        csv_hasil = df.to_csv(sep=';', index=False)
        
        st.download_button(
            label="⬇️ Download File Hasil Prediksi",
            data=csv_hasil,
            file_name="hasil_prediksi_mahasiswa.csv",
            mime="text/csv"
        )