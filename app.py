import streamlit as st
import psycopg2
import pandas as pd
from google import genai
from google.genai import types

st.set_page_config(page_title="Precios Hortícolas Jujuy", page_icon="🥬", layout="centered")
MODELO = "gemini-embedding-2"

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

st.title("🥬 Precios Hortícolas — Jujuy")
st.caption("Consulta híbrida: Esquema Relacional + Búsqueda Semántica (`PostgreSQL + pgvector`)")

# Botón en el menú lateral para llenar los vectores faltantes
with st.sidebar:
    st.subheader("⚙️ Panel de Control")
    if st.button("🔄 Vectorizar registros pendientes", use_container_width=True):
        with st.spinner("Calculando embeddings de 768 dimensiones..."):
            conn = get_conn()
            cur = conn.cursor()
            cur.execute("SELECT investigacion_semantica.sincronizar_desde_public();")
            cur.execute("SELECT id_registro, contenido_textual FROM investigacion_semantica.corpus_semantico WHERE embedding IS NULL;")
            pendientes = cur.fetchall()
            for id_reg, txt in pendientes:
                vec = texto_a_vector(txt)
                cur.execute("""
                    UPDATE investigacion_semantica.corpus_semantico
                    SET embedding = %s::extensions.vector(768),
                        embedding_modelo = %s,
                        embedding_updated_at = now()
                    WHERE id_registro = %s;
                """, (vec, MODELO, id_reg))
            conn.commit()
            cur.close()
            conn.close()
        st.success(f"¡Listo! {len(pendientes)} registros vectorizados.")

tab_sem, tab_rel = st.tabs(["🔍 Búsqueda Semántica", "📊 Datos Relacionales (P_ijkt)"])

with tab_sem:
    consulta = st.text_input(
        "Escribí tu pregunta en lenguaje natural:",
        value="Lluvias o problemas climáticos que afectaron la cosecha en Perico"
    )
    col1, col2 = st.columns([2, 1])
    with col1:
        filtro = st.selectbox("¿Dónde buscar?", [
            "En ambos orígenes (Híbrido)",
            "Solo Esquema Relacional (tabla_public)",
            "Solo Textos Externos (no_estructurado)"
        ])
    with col2:
        umbral = st.slider("Similitud mínima", 0.20, 0.90, 0.40, 0.05)

    mapa = {
        "En ambos orígenes (Híbrido)": None,
        "Solo Esquema Relacional (tabla_public)": "tabla_public",
        "Solo Textos Externos (no_estructurado)": "no_estructurado",
    }

    if st.button("Buscar por significado", type="primary", use_container_width=True):
        with st.spinner("Buscando en Supabase..."):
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
            """, (vec_q, mapa[filtro], umbral))
            filas = cur.fetchall()
            cur.close()
            conn.close()

        if not filas:
            st.warning("No hay resultados. Abrí el menú lateral (>) y tocá 'Vectorizar registros pendientes'.")
        else:
            st.write(f"**{len(filas)} coincidencias encontradas:**")
            for origen, fuente, fecha, zona, texto, sim in filas:
                badge = "🗄️ Relacional (`tabla_public`)" if origen == "tabla_public" else "📄 No estructurado (`externo`)"
                with st.container(border=True):
                    st.markdown(f"**{badge}** · Similitud coseno: **`{sim}`**")
                    st.caption(f"📅 {fecha} · 📍 {zona or 'Sin zona'} · {fuente}")
                    st.write(texto)

with tab_rel:
    st.write("Precios normalizados (`$/kg`) directos del esquema `public`:")
    conn = get_conn()
    df = pd.read_sql_query("""
        SELECT p.nombre AS "Producto",
               COALESCE(c.tipo_comercio, r.tipo_comercio)::text AS "Canal",
               COUNT(*) AS "Obs.",
               ROUND(AVG(d.precio / NULLIF(d.equivalencia_kg, 0)), 2) AS "Promedio ($/kg)"
        FROM public.detalles_relevamiento d
        JOIN public.relevamientos r ON r.id_relevamiento = d.id_relevamiento
        JOIN public.productos p ON p.id_producto = d.id_producto
        LEFT JOIN public.comercios c ON c.id_comercio = r.id_comercio
        WHERE r.estado = 'cerrado'
        GROUP BY p.nombre, COALESCE(c.tipo_comercio, r.tipo_comercio)
        ORDER BY p.nombre, "Canal";
    """, conn)
    conn.close()
    st.dataframe(df, use_container_width=True, hide_index=True)
