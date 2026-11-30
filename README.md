# Trabajo Final Integrador — Probabilidad y Estadística

**Integrantes:** Duarte, José Esteban · Díaz, Juan Ignacio  
**Dataset:** *Dev pay survey* (encuesta de pago de desarrolladores)  
**Pregunta central:** ¿Existen diferencias salariales entre desarrolladores de distintos países?

## Descripción del proyecto

El proyecto analiza los salarios anuales de desarrolladores a partir de la encuesta *Dev pay survey*. Se construyó una base limpia de **15.311 registros** y **75 países**, con una mediana salarial de **73.375 USD**. El análisis se organiza en tres fases dentro del notebook:

1. **Fase 1:** limpieza, inspección, estadística descriptiva, distribuciones, medidas de tendencia central y dispersión, valores atípicos y comparación salarial por país.
2. **Fase 2:** análisis combinatorio, probabilidad condicional, teorema de Bayes y clasificador Naive Bayes para predecir si el salario supera la mediana.
3. **Fase 3:** variables aleatorias discretas y modelos de probabilidad (uniforme, Bernoulli, binomial, geométrica, binomial negativa, hipergeométrica y Poisson).

## Dataset y fuente

La base original se distribuye a través de Hugging Face:

- **Dataset original:** `joseduarte99/Dev_pay_survey`
- **Dataset limpio:** `joseduarte99/Dev_pay_survey_TPI`

### Aclaración sobre `datos/Dev_pay_survey.csv`

El archivo `datos/Dev_pay_survey.csv` **se consume directamente desde Hugging Face** porque pesa **137.592 KB** (aproximadamente **134 MB**) y GitHub no permite cargar archivos de ese tamaño en el repositorio.

Por ese motivo, la base original no se incluye en GitHub. La base limpia `datos/Dev_pay_survey_TPI.csv` sí está incluida en el proyecto porque su tamaño es manejable.

Para cargar la base original desde el notebook se utiliza:

```python
from datasets import load_dataset

dataset = load_dataset("joseduarte99/Dev_pay_survey", token=TOKEN_HF)
df_crudo = pd.DataFrame(dataset["train"])
```

En Google Colab, el token se configura como secreto con el nombre `HF_TOKEN`.

## Token de Hugging Face (`HF_TOKEN`)

Para ejecutar la celda que carga el dataset desde Hugging Face se necesita un token de acceso personal de Hugging Face asociado a la variable `HF_TOKEN`.

Por seguridad, **el valor real del token no se escribe en este README ni en el notebook**, ya que el repositorio puede ser público y el token quedaría expuesto. El token debe configurarse fuera del código:

- **En Google Colab:** `Secretos` → crear `HF_TOKEN` → pegar el token.
- **En local:** definir la variable de entorno `HF_TOKEN` antes de ejecutar el notebook.

Ejemplo de configuración local:

```bash
export HF_TOKEN="hf_..."
```

Si el token ya fue compartido o publicado por error, conviene revocarlo y generar uno nuevo desde la configuración de Hugging Face.

## Estructura del proyecto

```text
proyecto/
├── datos/
│   ├── Dev_pay_survey.csv          # base original (se consume desde Hugging Face)
│   ├── Dev_pay_survey_TPI.csv      # base limpia usada en el análisis
│   └── parametros.json             # parámetros, filtros y valores del proyecto
├── notebook/
│   └── tfi_legajo_26216-y-31147.ipynb
├── funciones.py                    # funciones propias del trabajo
├── requirements.txt
├── README.md
├── Presentacion_Fase1_y_Fase2_Dev_pay_survey.html
└── Informe TFI - Dev_pay_survey.pdf
```

## Variables principales de la base limpia

| Variable | Descripción |
|---|---|
| `ConvertedCompYearly` | Salario anual convertido a USD. |
| `Country` | País declarado por la persona encuestada. |
| `RemoteWork` | Modalidad de trabajo remoto. |
| `WorkExp` | Años de experiencia laboral. |
| `YearsCode` | Años programando. |
| `EdLevel` | Nivel educativo alcanzado. |
| `DevType` | Tipo de rol o perfil de desarrollo. |
| `LanguageHaveWorkedWith` | Lenguajes de programación utilizados. |
| `OrgSize` | Tamaño de la organización. |

## Funciones propias

El archivo `funciones.py` contiene las funciones utilizadas actualmente en el trabajo:

- `get_iso_code(country_name)`: convierte el nombre de un país a su código ISO Alpha-3.
- `entrenar_naive_bayes(...)`: prepara las variables y entrena el clasificador Naive Bayes.
- `predecir(fila, modelo=None)`: predice si un registro queda “Sobre mediana” o “Hasta mediana”.

Ejemplo de uso:

```python
from funciones import entrenar_naive_bayes, predecir

modelo = entrenar_naive_bayes(df_limpio, mediana_salario=73375.0)
resultado = predecir(df_limpio.iloc[0], modelo)
```

## Reproducibilidad y semilla

La semilla utilizada es **42**:

```python
rng = np.random.default_rng(42)
rng = random.Random(42)
```

Al ejecutar el notebook de principio a fin con “Reiniciar y ejecutar todo” se obtienen los mismos resultados.

## Requisitos e instalación

Instalar las dependencias con:

```bash
pip install -r requirements.txt
```

Dependencias principales: `datasets`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `pycountry`, `ipython` y `jupyterlab`.

## Cómo ejecutar el proyecto

1. Clonar o descargar el proyecto.
2. Crear un entorno virtual e instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Abrir el notebook `notebook/tfi_legajo_26216-y-31147.ipynb` en Jupyter o Google Colab.
4. En Google Colab, configurar el secreto `HF_TOKEN` con un token de Hugging Face.
5. Ejecutar las celdas en orden.

## Resultados principales

- Población limpia: **15.311 registros**.
- Países analizados: **75**.
- Mediana salarial: **73.375 USD**.
- Casos con salario superior a la mediana: **7.639**.
- Casos con salario hasta la mediana: **7.672**.
- Clasificador Naive Bayes: **80,05 %** de exactitud, frente a una regla base de **50,33 %**.

## Informe

El informe escrito se encuentra en:

```text
Informe TFI - Dev_pay_survey.pdf
```

## Presentación

La presentación de las Fases 1 y 2 se puede ver online:

**[Abrir presentación](https://raw.githack.com/JoseDuarte99/tpi-estadistica-dev-pay-survey/main/Presentacion_Fase1_y_Fase2_Dev_pay_survey.html)**

También está incluida en el repositorio como [`Presentacion_Fase1_y_Fase2_Dev_pay_survey.html`](Presentacion_Fase1_y_Fase2_Dev_pay_survey.html). Para navegar: flechas del teclado o botones inferiores; `F` activa pantalla completa.

## Autores

- [Ignaciodiaz23](https://github.com/Ignaciodiaz23)
- [JoseDuarte99](https://github.com/JoseDuarte99)
