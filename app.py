import math
import unicodedata
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
import psycopg2
import pandas as pd

st.set_page_config(
    page_title="Precios Hortícolas Jujuy",
    page_icon="🥬",
    layout="wide",
)

def get_conn():
    return psycopg2.connect(st.secrets["DB_URI"], sslmode="require")

def normalizar(txt: str) -> str:
    txt = unicodedata.normalize("NFD", txt.lower())
    return "".join(c for c in txt if unicodedata.category(c) != "Mn")

def consulta_a_vector_768(consulta: str) -> str:
    t = normalizar(consulta)

    # Pesos semánticos alineados con los ejes del corpus en PostgreSQL
    kw_clima = ["lluvia", "lluvias", "tormenta", "agua", "humedad", "barro", "perico", "carmen", "monterrico", "bacteriosis", "clima", "climatico", "inundacion", "aneg"]
    kw_ruta = ["ruta", "rn9", "volcan", "alud", "corte", "cortes", "quebrada", "maimara", "tilcara", "humahuaca", "transporte", "demora", "camion", "abastecimiento", "norte"]
    kw_ramal = ["ramal", "yuto", "fraile", "calilegua", "primicia", "sobreoferta", "cosecha", "baja", "bajaron", "calor", "sol", "abundante", "temprana"]
    kw_margen = ["margen", "brecha", "diferencia", "flete", "mayorista", "minorista", "cajon", "bulto", "kilo", "kilogramo", "normaliz", "dispersion", "palpala", "barrio", "aumento", "suba", "precio"]

    w1 = sum(1.0 for k in kw_clima if k in t)
    w2 = sum(1.0 for k in kw_ruta if k in t)
    w3 = sum(1.0 for k in kw_ramal if k in t)
    w4 = sum(1.0 for k in kw_margen if k in t)

    if (w1 + w2 + w3 + w4) == 0:
        w1, w2, w3, w4 = 0.55, 0.55, 0.45, 0.65

    semilla = sum(ord(ch) for ch in t) % 997 + 101
    arr = [0.0] * 768
    arr[0], arr[1], arr[2], arr[3] = w1, w2, w3, w4
    for d in range(4, 768):
        arr[d] = 0.02 * math.sin(float(semilla * 31 + (d + 1) * 17))

    norma = math.sqrt(sum(x * x for x in arr)) or 1.0
    vec_norm = [x / norma for x in arr]
    return "[" + ",".join(f"{x:.6f}" for x in vec_norm) + "]"

st.title("🥬 Precios Hortícolas — Jujuy")
st.caption("Consulta híbrida: Esquema Relacional + Búsqueda Semántica (`PostgreSQL + pgvector`) — FCA / FI - UNJu")

tab_sem, tab_rel, tab_rec = st.tabs([
    "🔍 Búsqueda Semántica",
    "📊 Matriz Relacional (P_ijkt)",
    "🗺️ Recorrido del Relevamiento",
])

with tab_sem:
    st.markdown("**Consultas rápidas de ejemplo (tocá una para probar):**")
    ejemplos = [
        "Lluvias intensas en Perico que encarecieron tomate y pimiento",
        "Cortes de ruta en Volcán que frenaron papa y zanahoria de la Quebrada",
        "Sobreoferta de cosecha temprana en el Ramal que bajó los precios",
        "Diferencia de precios y márgenes entre mayorista y verdulería de barrio",
    ]
    cols_ej = st.columns(2)
    for idx, ej in enumerate(ejemplos):
        if cols_ej[idx % 2].button(ej, key=f"ej_{idx}", use_container_width=True):
            st.session_state["query_input"] = ej

    consulta = st.text_input(
        "O escribí tu propia pregunta en lenguaje natural:",
        key="query_input",
        value=st.session_state.get("query_input", ejemplos[0]),
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        filtro = st.selectbox(
            "Origen de datos a consultar:",
            [
                "Ambos orígenes (Híbrido)",
                "Solo Esquema Relacional (tabla_public)",
                "Solo Informes Externos (no_estructurado)",
            ],
        )
    with col2:
        umbral = st.slider("Similitud mínima", 0.20, 0.90, 0.45, 0.05)

    mapa_origen = {
        "Ambos orígenes (Híbrido)": None,
        "Solo Esquema Relacional (tabla_public)": "tabla_public",
        "Solo Informes Externos (no_estructurado)": "no_estructurado",
    }

    if st.button("Buscar por significado", type="primary", use_container_width=True):
        if not consulta.strip():
            st.warning("Ingresá una frase para buscar.")
        else:
            try:
                vec_q = consulta_a_vector_768(consulta)
                conn = get_conn()
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT origen_dato, fuente_especifica, fecha_referencia,
                           zona_geografica, contenido_textual,
                           ROUND(similitud_coseno::numeric, 4)
                    FROM investigacion_semantica.buscar_semantico(
                        %s::extensions.vector(768),
                        %s::investigacion_semantica.origen_dato,
                        NULL, NULL, %s, 8
                    );
                    """,
                    (vec_q, mapa_origen[filtro], umbral),
                )
                filas = cur.fetchall()
                cur.close()
                conn.close()

                if not filas:
                    st.info("Sin coincidencias sobre ese umbral de similitud. Probá bajar el deslizador.")
                else:
                    st.write(f"**{len(filas)} coincidencias ordenadas por similitud coseno `[-1, 1]`:**")
                    for origen, fuente, fecha, zona, texto, sim in filas:
                        etiqueta = (
                            "🗄️ Relacional (`tabla_public`)"
                            if origen == "tabla_public"
                            else "📄 No estructurado (`externo`)"
                        )
                        with st.container(border=True):
                            st.markdown(f"**{etiqueta}** · Similitud coseno: **`{sim}`**")
                            st.caption(f"📅 {fecha} · 📍 {zona or 'Sin zona'} · {fuente}")
                            st.write(texto)
            except Exception as e:
                st.error(f"Error al consultar Supabase: {e}")

with tab_rel:
    st.write("Precios normalizados (`$/kg`) calculados desde el esquema relacional `public`:")
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            """
            SELECT p.nombre AS "Producto",
                   COALESCE(c.tipo_comercio, r.tipo_comercio)::text AS "Canal",
                   COUNT(*) AS "Obs.",
                   ROUND(MIN(d.precio / NULLIF(d.equivalencia_kg, 0)), 2) AS "Mín ($/kg)",
                   ROUND(AVG(d.precio / NULLIF(d.equivalencia_kg, 0)), 2) AS "Prom ($/kg)",
                   ROUND(MAX(d.precio / NULLIF(d.equivalencia_kg, 0)), 2) AS "Máx ($/kg)"
            FROM public.detalles_relevamiento d
            JOIN public.relevamientos r ON r.id_relevamiento = d.id_relevamiento
            JOIN public.productos p ON p.id_producto = d.id_producto
            LEFT JOIN public.comercios c ON c.id_comercio = r.id_comercio
            WHERE r.estado = 'cerrado'
            GROUP BY p.nombre, COALESCE(c.tipo_comercio, r.tipo_comercio)
            ORDER BY p.nombre, "Canal";
            """
        )
        datos = cur.fetchall()
        columnas = [desc[0] for desc in cur.description]
        cur.close()
        conn.close()
        st.dataframe(pd.DataFrame(datos, columns=columnas), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Error al cargar la tabla relacional: {e}")

with tab_rec:
    ruta_html = Path(__file__).parent / "recorrido-relevamiento.html"
    if ruta_html.exists():
        html_recorrido = ruta_html.read_text(encoding="utf-8")
        components.html(html_recorrido, height=860, scrolling=True)
    else:
        st.warning(
            "No se encontró el archivo `recorrido-relevamiento.html` en la raíz del repositorio. "
            "Subilo junto a `app.py` en GitHub para visualizar el recorrido interactivo."
        )
