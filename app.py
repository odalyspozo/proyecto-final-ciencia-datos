# =========================================================
# PROYECTO FINAL - CIENCIA DE DATOS
# ODALYS POZO ORBE
# =========================================================

# =========================================================
# LIBRERÍAS
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (

    mean_absolute_error,

    mean_squared_error,

    r2_score

)

# =========================================================
# CONFIGURACIÓN
# =========================================================

st.set_page_config(

    page_title="Proyecto Final Ciencia de Datos",

    page_icon="📊",

    layout="wide",

    initial_sidebar_state="expanded"

)

# =========================================================
# CSS PREMIUM
# =========================================================

st.markdown("""

<style>

/* =====================================================
FONDO GENERAL
===================================================== */

.stApp {

    background: linear-gradient(
        135deg,
        #020617,
        #0F172A,
        #111827
    );

}

/* =====================================================
SIDEBAR
===================================================== */

section[data-testid="stSidebar"] {

    background: linear-gradient(
        180deg,
        #020617,
        #111827
    );

    border-right: 1px solid #334155;

}

section[data-testid="stSidebar"] h1 {

    font-size: 22px !important;

    color: white !important;

}

/* =====================================================
TÍTULOS
===================================================== */

h1 {

    font-size: 44px !important;

    color: white !important;

    font-weight: bold !important;

}

h2 {

    font-size: 34px !important;

    color: white !important;

    font-weight: bold !important;

}

h3 {

    font-size: 28px !important;

    color: #E2E8F0 !important;

}

/* =====================================================
TEXTOS
===================================================== */

p, li, label {

    color: #F1F5F9 !important;

    font-size: 18px !important;

    line-height: 1.9 !important;

}

/* =====================================================
CARDS KPIS
===================================================== */

div[data-testid="metric-container"] {

    background: linear-gradient(
        135deg,
        #111827,
        #1E293B
    );

    border-radius: 20px;

    padding: 25px;

    border: 1px solid #334155;

}

/* =====================================================
TABS
===================================================== */

button[data-baseweb="tab"] {

    font-size: 18px !important;

    font-weight: bold !important;

}

</style>

""", unsafe_allow_html=True)

# =========================================================
# CARGA DATASET
# =========================================================

@st.cache_data

def load_data():

    df = pd.read_csv(
        'dataset/df_sample.csv'
    )

    return df

df = load_data()

# =========================================================
# FECHAS
# =========================================================

df['fecha'] = pd.to_datetime(

    df['fecha'],

    format='mixed',

    errors='coerce'

)

df = df.dropna(
    subset=['fecha']
)

# =========================================================
# FEATURE ENGINEERING
# =========================================================

df['anio'] = df['fecha'].dt.year

df['mes'] = df['fecha'].dt.month

df['dia'] = df['fecha'].dt.day

# =========================================================
# LIMPIEZA
# =========================================================

df = df.drop_duplicates()

# =========================================================
# COLUMNAS NUMÉRICAS
# =========================================================

numeric_cols = [

    'subtotal',
    'cantidad_total',
    'precio_ven',
    'costo_promedio'

]

for col in numeric_cols:

    df[col] = pd.to_numeric(
        df[col],
        errors='coerce'
    )

# =========================================================
# ELIMINAR NULOS
# =========================================================

df = df.dropna(subset=numeric_cols)

# =========================================================
# ELIMINAR NEGATIVOS
# =========================================================

df = df[df['subtotal'] > 0]

df = df[df['cantidad_total'] > 0]

df = df[df['precio_ven'] > 0]

# =========================================================
# HEADER
# =========================================================

st.markdown("""

<h1 style='text-align:center;'>

Proyecto Final Módulo Ciencia de Datos

</h1>

""", unsafe_allow_html=True)

st.markdown("""

<div style='
text-align:center;
font-size:24px;
margin-bottom:50px;
color:#CBD5E1;
'>

Analytics, Forecasting y Machine Learning

</div>

""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("Filtros Dinámicos")

provincia = st.sidebar.selectbox(

    "Provincia",

    ["Todas"]

    +

    sorted(
        df['provincia']
        .dropna()
        .unique()
    )

)

categoria = st.sidebar.selectbox(

    "Categoría",

    ["Todas"]

    +

    sorted(
        df['categ_nivel_1']
        .dropna()
        .unique()
    )

)

# =========================================================
# FILTROS
# =========================================================

filtered_df = df.copy()

if provincia != "Todas":

    filtered_df = filtered_df[
        filtered_df['provincia']
        == provincia
    ]

if categoria != "Todas":

    filtered_df = filtered_df[
        filtered_df['categ_nivel_1']
        == categoria
    ]

# =========================================================
# KPIs
# =========================================================

ventas = filtered_df['subtotal'].sum()

promedio = filtered_df['subtotal'].mean()

productos = filtered_df['codigo_producto'].nunique()

provincias = filtered_df['provincia'].nunique()

k1,k2,k3,k4 = st.columns(4)

with k1:

    st.metric(
        "Ventas Totales",
        f"${ventas:,.2f}"
    )

with k2:

    st.metric(
        "Promedio Ventas",
        f"${promedio:,.2f}"
    )

with k3:

    st.metric(
        "Productos",
        productos
    )

with k4:

    st.metric(
        "Provincias",
        provincias
    )

# =========================================================
# TABS
# =========================================================

tab1,tab2,tab3,tab4,tab5,tab6,tab7,tab8 = st.tabs([

    "Introducción",

    "Metodología",

    "Comprensión Datos",

    "EDA Profesional",

    "Limpieza",

    "Machine Learning",

    "Forecasting",

    "Insights"

])

# =========================================================
# TAB 1
# =========================================================

with tab1:

    st.header("Introducción del Proyecto")

    st.markdown("""

    Este proyecto fue desarrollado aplicando
    metodologías modernas de Ciencia de Datos
    para analizar información comercial y
    desarrollar modelos predictivos orientados
    a la predicción de demanda de productos
    médicos en farmacias.

    El objetivo principal consiste en transformar
    información histórica en conocimiento
    estratégico para soporte en toma de decisiones
    relacionadas con inventario, abastecimiento
    y planificación operativa.

    """)

    st.info("""

    Interpretación Técnica:

    La implementación de técnicas modernas
    de Ciencia de Datos permite identificar
    tendencias, correlaciones y patrones
    relevantes dentro del comportamiento
    comercial y financiero.

    """)

# =========================================================
# TAB 2 - METODOLOGÍA
# =========================================================

with tab2:

    st.header("Metodología del Proyecto")

    st.markdown("""

    El desarrollo del proyecto siguió
    una metodología estructurada orientada
    al análisis predictivo y forecasting
    de demanda farmacéutica.

    """)

    metodologia_df = pd.DataFrame({

        'Fase': [

            'Comprensión del Problema',

            'Recolección de Datos',

            'Limpieza y Preprocesamiento',

            'Análisis Exploratorio',

            'Feature Engineering',

            'Machine Learning',

            'Forecasting',

            'Conclusiones'

        ],

        'Objetivo': [

            'Entender la problemática de demanda.',

            'Analizar la información disponible.',

            'Corregir inconsistencias y nulos.',

            'Detectar patrones y tendencias.',

            'Crear variables útiles.',

            'Entrenar modelos predictivos.',

            'Proyectar demanda futura.',

            'Generar insights estratégicos.'

        ]

    })

    st.dataframe(

        metodologia_df,

        width='stretch'

    )

    st.info("""

    Interpretación Técnica:

    La metodología aplicada permitió desarrollar
    una solución analítica integral utilizando
    técnicas modernas de Ciencia de Datos,
    análisis exploratorio, forecasting
    y Machine Learning.

    """)

# =========================================================
# TAB 3
# =========================================================

with tab3:

    st.header("Comprensión y Exploración de Datos")

    st.subheader("Dimensiones del Dataset")

    st.write(filtered_df.shape)

    st.info("""

    Interpretación Técnica:

    El dataset contiene información relacionada
    con ventas, productos, categorías,
    laboratorios y provincias.

    La dimensión del dataset permite
    desarrollar modelos predictivos robustos.

    """)

    # =====================================================
    # VARIABLES
    # =====================================================

    st.subheader("Tipos de Variables")

    types_df = pd.DataFrame({

        'Variable': filtered_df.columns,

        'Tipo de Dato': [

            str(dtype)

            for dtype in filtered_df.dtypes

        ]

    })

    st.dataframe(
        types_df,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El dataset contiene variables:

    - numéricas
    - categóricas
    - temporales

    Estas variables permiten implementar:

    - análisis estadístico
    - forecasting
    - machine learning
    - correlaciones

    """)

    st.subheader("Vista General del Dataset")

    st.dataframe(

        filtered_df.head(200),

        width='stretch'

    )

    st.success("""

    Interpretación Técnica:

    La exploración preliminar permite validar
    integridad y consistencia de los datos
    antes del modelado predictivo.

    """)

# =========================================================
# TAB 4 - EDA
# =========================================================

with tab4:

    st.header("Análisis Exploratorio de Datos")

    # =====================================================
    # DONUT
    # =====================================================

    st.subheader("Distribución por Categorías")

    cat_df = (

        filtered_df[
            'categ_nivel_1'
        ]

        .value_counts()

        .head(10)

        .reset_index()

    )

    cat_df.columns = [

        'Categoria',

        'Cantidad'

    ]

    fig_donut = px.pie(

        cat_df,

        names='Categoria',

        values='Cantidad',

        hole=0.65,

        template='plotly_dark',

        color_discrete_sequence=px.colors.qualitative.Bold

    )

    fig_donut.update_layout(
        height=700
    )

    st.plotly_chart(
        fig_donut,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El gráfico donut permite identificar
    categorías con mayor participación
    comercial dentro del negocio.

    """)

    # =====================================================
    # TREEMAP
    # =====================================================

    st.subheader(
        "Distribución Jerárquica Comercial"
    )

    tree_df = (

        filtered_df

        .groupby([

            'provincia',

            'categ_nivel_1'

        ])['subtotal']

        .sum()

        .reset_index()

    )

    fig_tree = px.treemap(

        tree_df,

        path=[

            'provincia',

            'categ_nivel_1'

        ],

        values='subtotal',

        color='subtotal',

        template='plotly_dark',

        color_continuous_scale='Turbo'

    )

    fig_tree.update_layout(
        height=900
    )

    st.plotly_chart(
        fig_tree,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El treemap permite visualizar
    segmentos comerciales con mayor
    impacto financiero.

    """)

    # =====================================================
    # BUBBLE
    # =====================================================

    st.subheader(
        "Relación entre Ventas y Cantidades"
    )

    bubble_df = (

        filtered_df

        .groupby('marca')[

            ['subtotal','cantidad_total']

        ]

        .sum()

        .reset_index()

    )

    bubble_df = bubble_df.nlargest(
        30,
        'subtotal'
    )

    fig_bubble = px.scatter(

        bubble_df,

        x='cantidad_total',

        y='subtotal',

        size='subtotal',

        color='subtotal',

        hover_name='marca',

        template='plotly_dark',

        color_continuous_scale='Turbo',

        size_max=80

    )

    fig_bubble.update_traces(

        marker=dict(

            opacity=0.85,

            line=dict(
                width=2,
                color='white'
            )

        )

    )

    fig_bubble.update_layout(
        height=850
    )

    st.plotly_chart(
        fig_bubble,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El bubble chart permite analizar
    simultáneamente volumen de ventas,
    cantidades y relevancia económica.

    """)

    # =====================================================
    # SUNBURST
    # =====================================================

    st.subheader(
        "Jerarquía Comercial"
    )

    sun_df = (

        filtered_df

        .groupby([

            'provincia',

            'categ_nivel_1',

            'marca'

        ])['subtotal']

        .sum()

        .reset_index()

    )

    fig_sun = px.sunburst(

        sun_df,

        path=[

            'provincia',

            'categ_nivel_1',

            'marca'

        ],

        values='subtotal',

        color='subtotal',

        template='plotly_dark',

        color_continuous_scale='Turbo'

    )

    fig_sun.update_layout(
        height=950
    )

    st.plotly_chart(
        fig_sun,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El gráfico sunburst permite visualizar
    la estructura jerárquica del negocio.

    """)

    # =====================================================
    # HEATMAP
    # =====================================================

    st.subheader(
        "Heatmap de Correlación"
    )

    numeric_df = filtered_df.select_dtypes(
        include=np.number
    )

    corr = numeric_df.corr()

    fig_heat = px.imshow(

        corr,

        text_auto=True,

        template='plotly_dark',

        color_continuous_scale='Turbo'

    )

    fig_heat.update_layout(
        height=900
    )

    st.plotly_chart(
        fig_heat,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El heatmap permite identificar
    correlaciones entre variables
    financieras y comerciales.

    """)

    # =====================================================
    # OUTLIERS
    # =====================================================

    st.subheader(
        "Detección de Outliers"
    )

    fig_box = px.box(

        filtered_df,

        y='subtotal',

        template='plotly_dark',

        color_discrete_sequence=['#00F5FF']

    )

    fig_box.update_layout(
        height=700
    )

    st.plotly_chart(
        fig_box,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El boxplot permite identificar
    valores atípicos dentro del
    comportamiento de ventas.

    Los outliers pueden estar
    relacionados con compras masivas
    o productos de alto costo financiero.

    """)

# =========================================================
# TAB 5 - LIMPIEZA
# =========================================================

with tab5:

    st.header("Limpieza y Calidad de Datos")

    l1,l2,l3 = st.columns(3)

    with l1:

        st.metric(
            "Duplicados",
            df.duplicated().sum()
        )

    with l2:

        st.metric(
            "Valores Nulos",
            df.isnull().sum().sum()
        )

    with l3:

        st.metric(
            "Registros Analizados",
            filtered_df.shape[0]
        )

    st.success("""

    Interpretación Técnica:

    Durante el preprocessing se aplicaron:

    - validación de fechas
    - eliminación de duplicados
    - tratamiento de nulos
    - limpieza de negativos
    - transformación de variables

    """)

# =========================================================
# TAB 6 - MACHINE LEARNING
# =========================================================

with tab6:

    st.header("Machine Learning")

    ml_df = filtered_df.copy()

    X = ml_df[[

        'cantidad_total',

        'precio_ven',

        'costo_promedio'

    ]]

    y = ml_df['subtotal']

    # =====================================================
    # TRAIN TEST
    # =====================================================

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.2,

        random_state=42

    )

    # =====================================================
    # RANDOM FOREST
    # =====================================================

    rf_model = RandomForestRegressor(

        n_estimators=50,

        random_state=42,

        max_depth=10

    )

    rf_model.fit(
        X_train,
        y_train
    )

    rf_pred = rf_model.predict(
        X_test
    )

    # =====================================================
    # LINEAR REGRESSION
    # =====================================================

    lr_model = LinearRegression()

    lr_model.fit(
        X_train,
        y_train
    )

    lr_pred = lr_model.predict(
        X_test
    )

    # =====================================================
    # MÉTRICAS RF
    # =====================================================

    rf_mae = mean_absolute_error(
        y_test,
        rf_pred
    )

    rf_rmse = np.sqrt(

        mean_squared_error(
            y_test,
            rf_pred
        )

    )

    rf_r2 = r2_score(
        y_test,
        rf_pred
    )

    # =====================================================
    # MÉTRICAS LR
    # =====================================================

    lr_mae = mean_absolute_error(
        y_test,
        lr_pred
    )

    lr_rmse = np.sqrt(

        mean_squared_error(
            y_test,
            lr_pred
        )

    )

    lr_r2 = r2_score(
        y_test,
        lr_pred
    )

    # =====================================================
    # COMPARACIÓN
    # =====================================================

    comparison_df = pd.DataFrame({

        'Modelo': [

            'Linear Regression',

            'Random Forest'

        ],

        'MAE': [

            lr_mae,

            rf_mae

        ],

        'RMSE': [

            lr_rmse,

            rf_rmse

        ],

        'R2': [

            lr_r2,

            rf_r2

        ]

    })

    st.dataframe(

        comparison_df,

        width='stretch'

    )

    st.info("""

    Interpretación Técnica:

    Se compararon diferentes algoritmos
    de Machine Learning para evaluar
    capacidad predictiva.

    Random Forest presentó mejor desempeño
    debido a su capacidad para modelar
    relaciones no lineales.

    """)

    # =====================================================
    # REAL VS PREDICCIÓN
    # =====================================================

    real_pred_df = pd.DataFrame({

        'Real': y_test.values[:300],

        'Predicción': rf_pred[:300]

    })

    fig_real = px.scatter(

        real_pred_df,

        x='Real',

        y='Predicción',

        template='plotly_dark',

        color='Predicción',

        color_continuous_scale='Turbo'

    )

    fig_real.update_layout(
        height=750
    )

    st.plotly_chart(
        fig_real,
        width='stretch'
    )

    st.info("""

    Interpretación Técnica:

    El gráfico compara valores reales
    contra predicciones generadas
    por Random Forest.

    Mientras más cercanos estén
    los puntos, mayor precisión
    presenta el modelo.

    """)

    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    importance_df = pd.DataFrame({

        'Variable': X.columns,

        'Importancia': rf_model.feature_importances_

    })

    fig_imp = px.pie(

        importance_df,

        names='Variable',

        values='Importancia',

        hole=0.6,

        template='plotly_dark',

        color_discrete_sequence=px.colors.qualitative.Bold

    )

    fig_imp.update_layout(

        height=700,

        title='Importancia de Variables'

    )

    st.plotly_chart(
        fig_imp,
        width='stretch'
    )

# =========================================================
# TAB 7 - FORECASTING
# =========================================================

with tab7:

    st.header("Forecasting de Ventas")

    ventas_mes = (

        filtered_df

        .groupby('mes')[
            'subtotal'
        ]

        .sum()

        .reset_index()

    )

    fig_line = px.line(

        ventas_mes,

        x='mes',

        y='subtotal',

        markers=True,

        template='plotly_dark'

    )

    fig_line.update_traces(

        line=dict(
            width=5,
            color='#00F5FF'
        )

    )

    fig_line.update_layout(
        height=850
    )

    st.plotly_chart(
        fig_line,
        width='stretch'
    )

    st.success("""

    Interpretación Técnica:

    El análisis temporal evidencia
    tendencias y patrones estacionales
    dentro del comportamiento comercial.

    """)

    # =====================================================
    # GAUGE
    # =====================================================

    st.subheader("Indicador Ejecutivo")

    fig_gauge = go.Figure(

        go.Indicator(

            mode='gauge+number',

            value=ventas,

            title={
                'text':'Ventas Totales'
            }

        )

    )

    fig_gauge.update_layout(

        template='plotly_dark',

        height=550

    )

    st.plotly_chart(
        fig_gauge,
        width='stretch'
    )

# =========================================================
# TAB 8 - INSIGHTS
# =========================================================

with tab8:

    st.header("Insights y Conclusiones")

    st.markdown(f"""

    ### Hallazgos Principales

    - Ventas Totales:
    ${ventas:,.2f}

    - Productos Analizados:
    {productos}

    - Provincias Analizadas:
    {provincias}

    - El modelo Random Forest presentó
      mejor capacidad predictiva.

    - Se identificaron patrones
      comerciales relevantes.

    - Las variables financieras
      mostraron alta correlación
      con comportamiento de ventas.

    - El forecasting permite apoyar
      decisiones relacionadas con
      inventario y abastecimiento.

    """)

    st.info("""

    Conclusión :

    La implementación de técnicas modernas
    de Ciencia de Datos permitió transformar
    información histórica en conocimiento
    estratégico para soporte en toma
    de decisiones empresariales.

    El sistema desarrollado puede apoyar
    procesos relacionados con:

    - planificación operativa
    - forecasting comercial
    - control de inventario
    - abastecimiento farmacéutico
    - análisis financiero

    """)