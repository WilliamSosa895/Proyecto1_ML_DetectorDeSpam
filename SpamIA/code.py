# Librerias para analisis de datos, graficas, limpieza y persistencia.
import pandas as pd
import matplotlib.pyplot as plt
import re 
from collections import Counter
import joblib
from deep_translator import GoogleTranslator

# Carga dataset y renombra columnas para trabajar con nombres semanticos.
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df.rename(columns={"v1": "etiqueta", "v2": "mensaje"})

# Vista inicial del dataset.
print("Primeros datos")
print(df.head())

# Informacion de estructura del dataframe.
print("\nInformacion: ")
print(df.info)

# Distribucion de clases (ham/spam).
print("\nConteo: ")
conteo = df['etiqueta'].value_counts()
print(conteo)

# Grafica de barras para visualizar balance de clases.
conteo.plot(kind='bar', title='Conteo de etiquetas')
plt.xlabel('Etiquetas')
plt.ylabel('Frecuencia')
plt.show()

# Estadisticas descriptivas generales.
print(df.describe)

# Convierte etiquetas a formato numerico para entrenar modelos.
df['etiqueta'] = df['etiqueta'].map({'ham': 0, 'spam': 1})

print(df.head())

# Limpieza basica de texto: minusculas y solo letras/espacios.
def limpiar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r'[^a-z\s]', '', texto)  
    return texto


# Traductor para convertir entradas de consola en espanol a ingles.
traductor = GoogleTranslator(source="es", target="en")


def traducir_es_a_en(texto):
    try:
        traduccion = traductor.translate(texto)
        if traduccion and isinstance(traduccion, str):
            return traduccion, True
    except Exception:
        pass
    return texto, False

# Genera columna de texto limpio para procesamiento NLP.
df['mensaje_limpio'] = df['mensaje'].apply(limpiar_texto)

print(df.head())

# Feature adicional: longitud del mensaje en palabras.
df['longitud_palabras'] = df['mensaje_limpio'].apply(lambda x: len(x.split()))
print(df[['mensaje_limpio', 'longitud_palabras']].head())

# Conteo de palabras mas frecuentes para analisis exploratorio.
todas_palabras = ' '.join(df['mensaje_limpio']).split()
frecuencias = Counter(todas_palabras)
palabras_comunes = frecuencias.most_common(20)

print("\nPalabras más comunes:")
for palabra, freq in palabras_comunes:
    print(f"{palabra}: {freq}")

METRIC_LABEL = "Exactitud:"

# Vectoriza el texto con TF-IDF para convertir texto en variables numericas.
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizador = TfidfVectorizer(stop_words='english', max_features=1000)
X_texto = vectorizador.fit_transform(df['mensaje_limpio'])
print("Matriz de texto (TF-IDF): ", X_texto.shape)

# Prepara feature de longitud en formato columna.
X_longitud = df['longitud_palabras'].values.reshape(-1, 1)

# Combina TF-IDF y longitud en una sola matriz de entrenamiento.
from scipy.sparse import hstack
X = hstack([X_texto, X_longitud])

# Etiqueta objetivo.
y = df['etiqueta']

# Divide datos en entrenamiento y prueba para evaluar generalizacion.
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("El tamaño del conjunto de entrenamiento: ", X_train.shape)
print("EL tamaño del conjunto de prueba: ", X_test.shape)

# Importa modelos y metricas de evaluacion.
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Entrena y evalua Naive Bayes.
modelo_nb = MultinomialNB()
modelo_nb.fit(X_train, y_train)
y_pred_nb = modelo_nb.predict(X_test)

print('\nNaive Bayes')
print(METRIC_LABEL, accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

# Entrena y evalua Regresion Logistica.
modelo_rl = LogisticRegression(max_iter=1000)
modelo_rl.fit(X_train, y_train)
y_pred_rl = modelo_rl.predict(X_test)

print('\nRegresion logistica')
print(METRIC_LABEL, accuracy_score(y_test, y_pred_rl))
print(classification_report(y_test, y_pred_rl))

# Entrena y evalua SVM lineal.
modelo_svm = LinearSVC(random_state=42)
modelo_svm.fit(X_train, y_train)
y_pred_svm = modelo_svm.predict(X_test)

print('\nSVM: Linear SVC')
print(METRIC_LABEL, accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# Selecciona el mejor modelo (en este caso SVM).
mejor_modelo = modelo_svm

# Guarda el modelo y el vectorizador para reutilizarlos en futuras ejecuciones.
joblib.dump(mejor_modelo, "modelo_spam.joblib")
joblib.dump(vectorizador, "vectorizador_spam.joblib")

# Carga los artefactos guardados para predecir sin depender de variables en memoria.
modelo_cargado = joblib.load("modelo_spam.joblib")
vectorizador_cargado = joblib.load("vectorizador_spam.joblib")

# Predice una frase individual aplicando el mismo pipeline de features.
def predecir_texto(texto, modelo, vectorizador_modelo):
    texto_en, traduccion_ok = traducir_es_a_en(texto)
    t = limpiar_texto(texto_en)
    x_tfidf = vectorizador_modelo.transform([t])
    long_t = len(t.split())
    x_long = [[long_t]]
    x_final = hstack([x_tfidf, x_long])
    pred = modelo.predict(x_final)[0]
    etiqueta = "SPAM" if pred == 1 else "NO SPAM"
    return etiqueta, texto_en, traduccion_ok

# Bucle interactivo por consola para clasificar mensajes ingresados por el usuario.
while True:
    mensaje = input("\nEscribe un mensaje para clasificar (o 'salir'): ")
    if mensaje.lower() == "salir":
        break
    clasificacion, texto_en, traduccion_ok = predecir_texto(mensaje, modelo_cargado, vectorizador_cargado)
    if traduccion_ok:
        print("Texto traducido al ingles:", texto_en)
    else:
        print("No se pudo traducir; se uso el texto original.")
    print("Clasificación:", clasificacion)
