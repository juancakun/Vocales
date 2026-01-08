import os
import numpy as np
import librosa
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# =========================
# CONFIGURACIÓN
# =========================
dataset_dir = "dataset"
vocales = ['a', 'e', 'i', 'o', 'u']
fs = 16000

X = []  # características
y = []  # etiquetas

# =========================
# EXTRAER CARACTERÍSTICAS
# =========================
def extraer_mfcc(archivo):
    audio, sr = librosa.load(archivo, sr=fs)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc, axis=1)

# =========================
# LEER DATASET
# =========================
for vocal in vocales:
    carpeta = os.path.join(dataset_dir, vocal)
    
    for archivo in os.listdir(carpeta):
        if archivo.endswith(".wav"):
            ruta = os.path.join(carpeta, archivo)
            caracteristicas = extraer_mfcc(ruta)
            
            X.append(caracteristicas)
            y.append(vocal)

X = np.array(X)
y = np.array(y)

# =========================
# ENTRENAR MODELO
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelo = SVC(kernel='linear')
modelo.fit(X_train, y_train)

# =========================
# GUARDAR MODELO
# =========================
joblib.dump(modelo, "modelo_vocales.pkl")
print("Modelo guardado como modelo_vocales.pkl")
