import tkinter as tk
from tkinter import ttk
import sounddevice as sd
import soundfile as sf
import numpy as np
import librosa
import librosa.display
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =========================
# CONFIGURACIÓN
# =========================
fs = 16000
duracion = 2
archivo = "vocal_temp.wav"

modelo = joblib.load("modelo_vocales.pkl")

# =========================
# FUNCIÓN PRINCIPAL
# =========================
def grabar_y_analizar():
    # Grabación
    audio = sd.rec(int(duracion * fs), samplerate=fs, channels=1)
    sd.wait()
    sf.write(archivo, audio, fs)

    # Cargar audio
    y, sr = librosa.load(archivo, sr=fs)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    caracteristicas = np.mean(mfcc, axis=1).reshape(1, -1)

    # Predicción
    vocal = modelo.predict(caracteristicas)[0]
    resultado_label.config(text=f"Vocal detectada: {vocal.upper()}")

    # Espectrograma
    ax.clear()
    S = librosa.stft(y, n_fft=512, hop_length=128)
    S_db = librosa.amplitude_to_db(np.abs(S))
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz', ax=ax)
    ax.set_title("Espectrograma")
    ax.set_ylim(0, 4000)
    canvas.draw()

# =========================
# INTERFAZ GRÁFICA
# =========================
ventana = tk.Tk()
ventana.title("Reconocimiento de Vocales")
ventana.geometry("700x500")

boton = ttk.Button(ventana, text="🎙️ Grabar vocal", command=grabar_y_analizar)
boton.pack(pady=10)

resultado_label = ttk.Label(ventana, text="Vocal detectada: ---", font=("Arial", 14))
resultado_label.pack(pady=10)

# Figura matplotlib
fig, ax = plt.subplots(figsize=(6, 3))
canvas = FigureCanvasTkAgg(fig, master=ventana)
canvas.get_tk_widget().pack()

ventana.mainloop()
