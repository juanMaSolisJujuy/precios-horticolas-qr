import streamlit as st
import psycopg2
import pandas as pd
from google import genai
from google.genai import types

st.set_page_config(page_title="Precios Hortícolas Jujuy", page_icon="🥬", layout="centered")

# Modelo de embeddings de texto (768 dimensiones compatibles con vector(768))
MODELO = "gemini-embedding-001"

@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

def get_conn():
    return psycopg2.connect(st.secrets["DB_URI"], sslmode="require")

def texto_a_vector(texto: str) -> str:
    resp = get_client().models.embed_content(
        model=MODELO,
        contents=texto,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    return "[" + ",".join(str(v) for v in resp.embeddings[0].values) + "]"

st.title("🥬 Precios Hortícolas | Jujuy")
st.caption("Consulta híbrida: Esquema Relacional + Búsqueda Semántica (`PostgreSQL + pgvector`) — FCA / FI - UNJu")

tab_sem, tab_rel = st.tabs(["🔍 Búsqueda Semántica", "📊 Matriz Relacional (P_ijkt)"])

with tab_sem:
    consulta = st.text_input(
        "Escribí tu pregunta en lenguaje natural:",
        value="Lluvias o problemas climáticos que afectaron la cosecha en Perico",
        placeholder="Ej: cortes de ruta que afectaron el abastecimiento desde la Quebrada..."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        filtro = st.selectbox(
            "Origen de datos a consultar:",
            [
                "Ambos orígenes (Híbrido)",
                "Solo Esquema Relacional (tabla_public)",
                "Solo Informes Externos (no_estructurado)"
            ]
        )
    with col2:
        umbral = st.slider("Similitud mínima", 0.20, 0.90, 0.40, 0.05)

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
                with st.spinner("Buscando coincidencias semánticas en Supabase..."):
                    vec_q = texto_a_vector(consulta)
                    conn = get_conn()
                    cur = conn.cursor()
                    cur.execute("""
                        SELECT origen_dato, fuente_especifica, fecha_referencia,
                               zona_geografica, contenido_textual,
                               ROUND(similitud_coseno::numeric, 4)
                        FROM investigacion_semantica.buscar_semantico(
                            %s::extensions.vector(768),
                            %s::investigacion_semantica.origen_dato,
                            NULL, NULL, %s, 8
                        );
                    """, (vec_q, mapa_origen[filtro], umbral))
                    filas = cur.fetchall()
                    cur.close()
                    conn.close()

                if not filas:
                    st.info("No se encontraron registros por encima de ese umbral de similitud.")
                else:
                    st.write(f"**{len(filas)} coincidencias encontradas:**")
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
                st.error(f"Error al consultar la base de datos: {e}")

with tab_rel:
    st.write("Precios normalizados (`$/kg`) calculados desde el esquema relacional `public`:")
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute("""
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
        """)
        datos = cur.fetchall()
        columnas = [desc[0] for desc in cur.description]
        cur.close()
        conn.close()
        st.dataframe(pd.DataFrame(datos, columns=columnas), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Error al cargar la tabla relacional: {e}")
