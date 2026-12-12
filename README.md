# RSNA Knee Abnormality Detection
Usuario de kaggle: [Kevin Eduardo Rivera Osuna](https://www.kaggle.com/zekkinity)

## 1. Problema

Para cada estudio de resonancia magnética (MRI) de rodilla (`StudyInstanceUID`), el objetivo es predecir la probabilidad de presencia de 12 hallazgos clínicos simultáneos (clasificación multi-etiqueta): `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion` y `Fracture`.

* **Datos disponibles:** Imágenes médicas en formato DICOM organizadas por estudio y serie en distintos planos anatómicos (`Sagittal`, `Coronal`, `Axial`), acompañadas de metadatos de adquisición (`train_series.csv`, `test_series.csv`)[cite: 3, 4, 5]. En entrenamiento se incluye el reporte radiológico en texto libre (`Report`), mientras que en prueba dicho texto no existe.
* **Métrica de evaluación:** Promedio macro del área bajo la curva ROC (Macro ROC-AUC) sobre las 12 etiquetas:
  $$\text{Score} = \frac{1}{12}\sum_{i=0}^{11} \text{AUC}_i$$
* **Por qué tiene sentido:** El AUC evalúa la capacidad del modelo para ordenar casos positivos por encima de negativos sin depender de un umbral fijo de decisión, y el promedio macro otorga el mismo peso tanto a patologías frecuentes (como derrame articular) como a lesiones poco comunes (como fracturas o desgarros de MCL). Su principal limitación es que no mide calibración de probabilidades ni distingue el costo clínico diferencial entre falsos positivos y falsos negativos.

Para cada estudio de resonancia de rodilla se predice la probabilidad de 12 hallazgos: ACL, MCL, menisco medial, menisco lateral, artrosis (OA) medial, lateral y patelofemoral, derrame, sinovitis, quiste de Baker, contusion y fractura. Un estudio puede tener varios a la vez.

Datos: series DICOM en varios planos. En entrenamiento hay ademas el reporte radiologico, y solo una parte de los estudios tiene etiquetas.

Metrica: promedio del AUC ROC de las 12 etiquetas. El AUC mide si los casos positivos reciben puntuaciones mas altas que los negativos, sin elegir un umbral. El promedio macro da el mismo peso a cada hallazgo, sea comun o raro. Limitaciones: no mide si las probabilidades estan calibradas ni el costo clinico de cada tipo de error.

## 2. Datos
La exploración inicial de los archivos (`train.csv`, `train_series.csv`, `test.csv`, `test_series.csv`) reveló características críticas que definieron toda la arquitectura de la solución:

* **Escasez extrema de etiquetas manuales (58 de 4,407 estudios):** De los 4,407 estudios esal yodada n `train.csv`, únicamente **58 estudios** cuentan con las 12 etiquetas clínicas anotadas por especialistas; los 4,349 estudios restantes tienen valores faltantes (`NaN`) en las columnas objetivo.

* **Estructura jerárquica y selección de secuencias:** Cada estudio contiene múltiples series DICOM en distintos planos (`Sagittal`, `Coronal`, `Axial`) .

* **Variabilidad de brillo entre escáneres:** Las resonancias magnéticas no poseen una escala absoluta de intensidad (a diferencia de las unidades Hounsfield en tomografía), por lo que fue necesario normalizar cada volumen usando sus percentiles 1 y 99 (`np.percentile(vol, [1, 99])`) en lugar de valores mínimo y máximo absolutos.

* **Restricción anatómica de simetría:** Seis de los doce objetivos distinguen compartimentos `Medial` vs. `Lateral` o ejes superior/inferior (`PF OA`), por lo que aplicar *flips* horizontales o verticales durante el entrenamiento corrompería la correspondencia anatómica con las etiquetas.

## 3. Validación

* **Estrategia de partición:** En el modelo inicial se utilizó una partición aleatoria 80/20 (`test_size=0.2, random_state=42`) sobre los 58 estudios anotados (46 entrenamiento / 12 validación). A partir de la segunda iteración se adoptó validación cruzada de 5 pliegues (**5-Fold Cross-Validation**, `KFold(n_splits=5, shuffle=True, random_state=42)`) aplicada exclusivamente sobre los 58 estudios con etiquetas reales.
* **Cero fuga entre texto e imagen:** En cada pliegue, el modelo de texto (`TfidfVectorizer` + `LogisticRegression`) se ajustó **únicamente** con los 46 reportes de entrenamiento de ese pliegue para generar etiquetas suaves sobre los estudios no anotados, manteniendo los 12 estudios anotados de validación completamente aislados tanto del modelo de texto como de la CNN.

| Versión | Descripción | Validación Local (Macro AUC) | Public LB | Private LB |
| :--- | :--- | :---: | :---: | :---: |
| **1** | CNN 2D básica (1 corte sagital, 58 estudios, split 80/20) | `0.5071` | `0.535` | `0.520` |
| **2** | CNN 2.5D regularizada (5 cortes sagitales `Fluid_Sensitive`, 4,407 estudios con etiquetas TF-IDF, 5-Fold CV) | `0.6081` | `0.554` | `0.554` |
| **3** | ResNet18 3 vistas (15 canales: 5 Sagittal + 5 Coronal + 5 Axial, 4,407 estudios, 5-Fold CV) | `0.6106` | `0.558` | `0.543` |

**¿Por qué difieren la validación local y el leaderboard público/privado?**
1. **Tamaño reducido de la referencia anotada (58 estudios):** Con solo 11–12 estudios anotados por pliegue, el error estándar de la estimación de AUC es alto ($\pm 0.06$), por lo que variaciones pequeñas en unos pocos pacientes mueven el promedio local varios puntos.
2. **Cambio de dominio entre hospitales (`train` vs. `test`):** El conjunto de prueba contiene estudios de centros clínicos y equipos distintos a los de entrenamiento, con variaciones en campo de visión (*pixel spacing*) y orientación izquierda/derecha de la rodilla (*laterality*) que introducen ruido en el conjunto oculto.
3. **Sobreajuste leve en la versión 3:** Aunque `ResNet18` (11.2M de parámetros) mejoró el Public LB a `0.558`, su mayor capacidad ajustó ligeramente el ruido de las etiquetas débiles generadas por TF-IDF, cayendo ligeramente en Private LB (`0.543`) frente a la CNN compacta de la versión 2 (`0.554`).

## 4. Linea Base y Ruta de Mejora

#### Primer Modelo — Línea Base 2D (`BasicKneeCNN` v1)
* **Arquitectura y datos:** Red convolucional clásica de 3 bloques (`Conv2d` + `ReLU` + `MaxPool2d`) seguida de `Flatten` y capas densas (`Linear(16384, 128)` $\rightarrow$ `Linear(128, 12)`), entrenada durante 15 épocas (`Adam`, `lr=1e-3`, `batch_size=8`) usando únicamente el corte central en plano sagital (`1 x 128 x 128`) de los 58 estudios etiquetados.
* **Diagnóstico:** Sufrió sobreajuste severo (la pérdida de entrenamiento bajó de `0.6027` a `0.1427` mientras el AUC de validación se estancó en **`0.5071`**) debido a los más de 2 millones de parámetros en la capa densa para solo 46 imágenes de entrenamiento y a la imposibilidad de observar estructuras fuera del plano central (como meniscos y ligamentos colaterales).

#### Segundo Modelo — Supervisión Débil + 5 Cortes 2.5D (`BasicKneeCNN` v2)
* **Cambios aplicados:**
  1. **Escalamiento de datos (46 $\rightarrow$ 4,395 estudios por pliegue):** Se entrenó un clasificador multilingüe `TfidfVectorizer(ngram_range=(1, 2), max_features=3000)` + `LogisticRegression` sobre los reportes radiológicos para generar probabilidades objetivo en los 4,349 estudios sin etiquetas.
  2. **Representación 2.5D y selección de contraste:** Se extrajeron 5 cortes equidistantes del 20% al 80% del volumen en series `Sagittal` (`5 x 128 x 128`), normalizados por percentiles 1–99.
  3. **Control de sobreajuste:** Se añadió `BatchNorm2d`, `AdaptiveAvgPool2d(4)` y `Dropout(0.5)` (reduciendo el modelo a **36,396 parámetros**), junto con aumento de datos seguro (variación de brillo `0.85–1.15` y desplazamientos de $\pm 4$ píxeles sin flips) y promedio por rangos en 5 pliegues.
* **Resultado:** El AUC fuera de pliegue subió de `0.5071` a **`0.6081`** (destacando `Medial OA: 0.7550`, `Medial Meniscus: 0.6965`, `Lateral Meniscus: 0.6578` y `Effusion: 0.6578`), y el puntaje privado en Kaggle subió de `0.520` a **`0.554`**. El punto débil siguió siendo `MCL` (`0.5397`), poco visible en el plano sagital.

#### Tercer Modelo — ResNet18 (`KneeResNet18` v3)
* **Cambios aplicados:** Se incorporaron los **3 planos anatómicos** (`5 Sagittal + 5 Coronal + 5 Axial = 15 canales` de `128 x 128`) y se reemplazó la CNN de 3 capas por `timm.create_model("resnet18", pretrained=False, in_chans=15, num_classes=12, drop_rate=0.3)`.
* **Resultado y análisis:** El AUC local subió ligeramente a **`0.6106`** y el Public LB alcanzó **`0.558`**, logrando que `MCL` subiera de `0.5397` a **`0.6338`** y `Contusion` a **`0.6390`** gracias al plano coronal. Sin embargo, en el Private LB obtuvo **`0.543`** (ligeramente inferior al `0.554` de la v2), evidenciando que un modelo de 11.2M de parámetros sin pesos preentrenados tiende a sobreajustar el ruido de las etiquetas débiles TF-IDF cuando los cortes por plano son pocos.

## 5. Modelo final
El modelo final corresponde a la **Versión 3 (`KneeResNet18` multi-vista de 15 canales en ensamble de 5 pliegues)** (junto con la Versión 2 como alternativa más compacta y mejor generalizada en el conjunto privado):

* **Arquitectura:** `ResNet18` (`11,220,300` parámetros) adaptado en su primera capa convolucional para recibir **15 canales** correspondientes a 5 cortes equidistantes (entre el 20% y 80% de cada pila) de los planos `Sagittal`, `Coronal` y `Axial` redimensionados a 128 x 128 píxeles.
* **Hiperparámetros y justificación:**
  * `EPOCHS = 12` con selección del mejor *checkpoint* por pliegue según el AUC en validación anotada.
  * `BATCH_SIZE = 32` para estabilizar los gradientes sobre las etiquetas suaves de los 4,395 estudios.
  * `LR = 3e-4` con `AdamW` (`weight_decay = 1e-2`) y planificador `CosineAnnealingLR(T_max=12, eta_min=1e-6)` para converger suavemente sin oscilar sobre etiquetas ruidosas.
  * `drop_rate = 0.3` y aumento de datos sin *flips* (brillo `±15%`, traslación `±5` px) para preservar la orientación izquierda/derecha y superior/inferior de la rodilla.
  * `TfidfVectorizer(ngram_range=(1, 2), max_features=3500, sublinear_tf=True)` + `LogisticRegression(C=2.0)` para generar supervisión débil multilingüe.
* **Tiempo de entrenamiento y ejecución (Kaggle GPU NVIDIA Tesla T4):**
  * Lectura y cacheo en RAM de los 4,407 estudios: **20.3 minutos** .
  * Entrenamiento completo de los 5 pliegues (12 épocas por pliegue): **6.90 minutos** (~1.38 min por pliegue).
  * Tiempo total de ejecución del notebook de extremo a extremo: **27.6 minutos**.


## 6. Resultado
* **Puntuación final obtenida:**
  * Mejor puntaje en **Leaderboard Privado:** **`0.554`** (Versión 2; Versión 3 obtuvo `0.543`).
  * Mejor puntaje en **Leaderboard Público:** **`0.558`** (Versión 3; Versión 2 obtuvo `0.554`).
* **Posición equivalente:** Lugar **5,837** (tomando como referencia `0.554` en el leaderboard privado).
* **Evidencia gráfica:** Tabla de leaderboard se encuentra en `leaderboard/`.

## 7. Qué harían con más tiempo.
- Hacer una inspeccion profunda de lo que usan los primeros lugares para mejorar el modelo o el enfoque que toman.
- Intentar hacer 3 modelos, uno para cada plano para especializar los modelos y no confundirlos con distintas alineaciones espaciales.
- Hacer mas pruebas, intentando subir la resolucion y subir la cantidad de cortes.

## 8. Equipo y uso de IA.
Se uso IA para hacer la funcion de cargar los volumenes de planos y aclarar que opciones se tenian para aumentar la efectividad del modelo.

## 9. Reproducir
- Dado que el conjunto completo de imágenes DICOM ocupa ~570 GB, no creo que sea posible correrlo de manera local, se podria correr copiando la notebook a kaggle y usar sus recursos.
