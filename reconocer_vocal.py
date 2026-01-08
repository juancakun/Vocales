import sounddevice as sd
import soundfile as sf
import numpy as np
import librosa
import joblib

# =========================
# CONFIGURACIÓN
# =========================
fs = 16000
duracion = 2
archivo = "vocal_test.wav"

# =========================
# GRABAR NUEVA VOCAL
# =========================
input("Presiona ENTER y pronuncia una vocal...")
audio = sd.rec(int(duracion * fs), samplerate=fs, channels=1)
sd.wait()
sf.write(archivo, audio, fs)

# =========================
# EXTRAER CARACTERÍSTICAS
# =========================
y, sr = librosa.load(archivo, sr=fs)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
caracteristicas = np.mean(mfcc, axis=1).reshape(1, -1)

# =========================
# CARGAR MODELO Y PREDECIR
# =========================
modelo = joblib.load("modelo_vocales.pkl")
prediccion = modelo.predict(caracteristicas)

print("Vocal detectada:", prediccion[0])
