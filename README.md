# Repositorio de trabajos de grado: análisis y recuperación con PLN

Aplicación Streamlit para explorar, buscar y analizar temáticamente el repositorio institucional de trabajos de grado.

- **Panorama, Tendencias y Temáticas:** distribución del corpus y temáticas (NMF o K-Means con k = 3 a 12).
- **Explorar y buscar:** búsqueda léxica (TF-IDF) y semántica (Sentence Transformers).
- **Modelos y Metodología:** métricas de evaluación y descripción del pipeline.
- **Asistente:** consulta del corpus en lenguaje natural (modo público).

## Ejecutar

```
pip install -r requirements.txt
streamlit run app/web_app_final.py
```

No incluye credenciales. El archivo `.env` está excluido por `.gitignore`.
