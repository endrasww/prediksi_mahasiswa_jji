import pandas as pd
import joblib

# Import model dan label encoding
model = joblib.load('model_rf.joblib')
le = joblib.load('label_encoder.joblib')

# Import Data
df = pd.read_csv('data.csv', sep=';')
df_processed = df.copy() # Salin untuk digunakan

#Preprocessing: Hapus kolom Target/Status agar jumlah fitur pas 36 kolom
df_processed = df_processed.drop('Status', axis=1)

# Prediksi output
predictions_encoded = model.predict(df_processed)

# Kembalikan label asli data
predictions_label = le.inverse_transform(predictions_encoded)

# Tempelkan hasil prediksi ke dataframe asli
df['Prediksi_Status'] = predictions_label

 # Simpan hasilnya ke CSV baru
output_file = 'hasil_prediksi.csv'
df.to_csv(output_file, sep=';', index=False)