import sounddevice as sd
import soundfile as sf
import numpy as np
import os

# =========================
# CONFIGURACIÓN
# =========================
fs = 16000
duracion = 2  # segundos
muestras_por_vocal = 30
vocales = ['a', 'e', 'i', 'o', 'u']
base_dir = "dataset"

# =========================
# CREAR CARPETAS
# =========================
os.makedirs(base_dir, exist_ok=True)

for vocal in vocales:
    os.makedirs(os.path.join(base_dir, vocal), exist_ok=True)

# =========================
# GRABACIÓN AUTOMÁTICA
# =========================
print("=== CREACIÓN DEL DATASET DE VOCALES ===")

for vocal in vocales:
    print(f"\nPronuncia la vocal '{vocal.upper()}'")
    
    for i in range(1, muestras_por_vocal + 1):
        input(f"Presiona ENTER para grabar ({i}/{muestras_por_vocal})...")
        
        print("Grabando...")
        audio = sd.rec(int(duracion * fs), samplerate=fs, channels=1)
        sd.wait()
        
        nombre_archivo = f"{vocal}{i}.wav"
        ruta = os.path.join(base_dir, vocal, nombre_archivo)
        sf.write(ruta, audio, fs)
        
        print(f"Guardado: {ruta}")

print("\n Dataset completado")
