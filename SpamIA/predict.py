# app.py
# Librerias base para limpieza de texto y manipulacion de datos.
import re
import pandas as pd

# FastAPI para exponer el modelo como servicio HTTP.
from fastapi import FastAPI
from pydantic import BaseModel
from deep_translator import GoogleTranslator

# Herramientas de machine learning para vectorizacion y clasificacion.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack, csr_matrix

# Carga del dataset y estandarizacion de nombres de columnas.
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df = df.rename(columns={"v1": "etiqueta", "v2": "mensaje"})

# Codificacion binaria de etiquetas para entrenamiento supervisado.
df["etiqueta"] = df["etiqueta"].map({"ham": 0, "spam": 1})

# Limpia texto: minusculas, elimina simbolos y normaliza espacios.
def limpiar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r"[^a-z\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

# Ingenieria de caracteristicas: texto limpio y longitud del mensaje.
df["mensaje_limpio"] = df["mensaje"].apply(limpiar_texto)
df["longitud_palabras"] = df["mensaje_limpio"].apply(lambda x: len(x.split()))

# Vectorizacion TF-IDF del texto.
vectorizador = TfidfVectorizer(stop_words="english", max_features=1000)
X_texto = vectorizador.fit_transform(df["mensaje_limpio"])

# Transformacion de longitud a matriz dispersa para combinar con TF-IDF.
X_longitud = csr_matrix(df["longitud_palabras"].values.reshape(-1, 1))

# Matriz final de entrada y variable objetivo.
X = hstack([X_texto, X_longitud])
y = df["etiqueta"].values

# Entrenamiento del clasificador lineal de SVM.
modelo = LinearSVC(random_state=42)
modelo.fit(X, y)

# Inicializa la aplicacion web.
app = FastAPI()

# Traductor para convertir entradas en espanol a ingles antes de predecir.
traductor = GoogleTranslator(source="es", target="en")

# Esquema de entrada JSON del endpoint.
class Mensaje(BaseModel):
    text: str


# Traduce texto de espanol a ingles; si falla, devuelve el original.
def traducir_es_a_en(texto: str):
    try:
        traduccion = traductor.translate(texto)
        if traduccion and isinstance(traduccion, str):
            return traduccion, True
    except Exception:
        pass
    return texto, False


# Filtro de seguridad: palabras clave comunes en spam (es/en).
SPAM_KEYWORDS = [
    "gana", "dinero", "haz clic", "clic", "premio", "ganado", "oferta",
    "gratis", "comprar", "descuento", "reclama", "suscríbete", "suscribete",
    "click here", "claim", "winner", "won", "free", "buy now", "limited time",
]


def es_spam_por_reglas(texto: str) -> bool:
    t = texto.lower()
    for kw in SPAM_KEYWORDS:
        if kw in t:
            return True
    return False

# Endpoint de prediccion: transforma el texto y devuelve clase final.
@app.post("/predict")
def predict(msg: Mensaje):
    texto_original = msg.text.strip()

    # Primera línea de defensa: reglas simples por palabras clave
    if es_spam_por_reglas(texto_original):
        return {
            "prediction": "SPAM",
            "input_text": texto_original,
            "translated_text": texto_original,
            "translation_ok": False,
            "explanation": "matched_keyword_rule",
        }

    texto_en, traduccion_ok = traducir_es_a_en(texto_original)
    t = limpiar_texto(texto_en)
    x_tfidf = vectorizador.transform([t])
    long_t = len(t.split())
    x_long = csr_matrix([[long_t]])
    x_final = hstack([x_tfidf, x_long])
    pred = modelo.predict(x_final)[0]
    return {
        "prediction": "SPAM" if pred == 1 else "NO_SPAM",
        "input_text": texto_original,
        "translated_text": texto_en,
        "translation_ok": traduccion_ok,
    }
