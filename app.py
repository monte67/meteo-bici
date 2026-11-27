from datetime import date, time
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from weather_core import (
    RaceEngineerAnalyzer,
    RaceEngineerCalculator,
    WeatherVisualizerPro,
)

st.set_page_config(
    page_title="Meteo & Fondo Bici",
    page_icon="🚴",
    layout="wide",
)

st.title("🚴 Analisi Meteo, Fondo & Gomme")
st.caption("Previsione microclimatica ad alta risoluzione (ICON-2I 2.2 km) lungo la tua traccia GPX.")


@st.cache_data(ttl=3600, show_spinner=False)
def run_terrain_analysis(gpx_bytes: bytes):
    analyzer = RaceEngineerAnalyzer(gpx_bytes)
    analyzer.analyze_data()
    calc = RaceEngineerCalculator(analyzer.terrain_summary)
    calc.calculate()
    return analyzer, calc.recommendation


@st.cache_data(ttl=1800, show_spinner=False)
def run_weather_analysis(gpx_bytes: bytes, date_str: str, time_str: str, avg_speed_kmh: float):
    analyzer, rec = run_terrain_analysis(gpx_bytes)
    plugin = WeatherVisualizerPro(analyzer, rec)
    plugin.setup_parameters(date_str, time_str, pump_temp=19.0, avg_speed_kmh=avg_speed_kmh)
    plugin.analyze_4d_weather()
    return plugin


# --- BARRA LATERALE ---
with st.sidebar:
    st.header("⚙️ Parametri Uscita")
    uploaded_gpx = st.file_uploader("Carica traccia .GPX", type=["gpx"])

    col_d, col_t = st.columns(2)
    with col_d:
        data_partenza = st.date_input("Data", value=date.today())
    with col_t:
        ora_partenza = st.time_input("Partenza", value=time(8, 30), step=1800)

    ritmo_kmh = st.slider(
        "Passo medio stimato (km/h)",
        min_value=14,
        max_value=36,
        value=22,
        help="Serve a calcolare l'orario esatto di passaggio su ogni tratto e il raffreddamento reale da vento.",
    )

    temp_casa = st.number_input(
        "Temperatura dove gonfi (°C)",
        min_value=-5,
        max_value=40,
        value=19,
        help="Temperatura dell'ambiente (casa/garage) in cui controlli la pressione prima di uscire.",
    )

    esposizione = st.select_slider(
        "Esposizione al vento del percorso",
        options=[1, 2, 3, 4, 5],
        value=3,
        format_func=lambda x: {
            1: "1 · Boschi/Riparato",
            2: "2 · Collina",
            3: "3 · Misto",
            4: "4 · Pianura aperta",
            5: "5 · Argini/Costa",
        }[x],
    )

    analizza_btn = st.button("🚀 Analizza Percorso", type="primary", use_container_width=True)

# --- CONTENUTO PRINCIPALE ---
if uploaded_gpx is None:
    st.info("👈 Carica un file **.GPX** nella barra laterale per iniziare l'analisi del percorso.")
    st.stop()

gpx_bytes = uploaded_gpx.getvalue()

if analizza_btn or "active_gpx_name" not in st.session_state or st.session_state["active_gpx_name"] != uploaded_gpx.name:
    st.session_state["active_gpx_name"] = uploaded_gpx.name
    st.session_state["ready"] = True

if st.session_state.get("ready"):
    with st.spinner("Analisi fondo stradale (OpenStreetMap) e previsione 4D (ICON-2I 2.2 km)..."):
        try:
            plugin = run_weather_analysis(
                gpx_bytes=gpx_bytes,
                date_str=str(data_partenza),
                time_str=ora_partenza.strftime("%H:%M"),
                avg_speed_kmh=float(ritmo_kmh),
            )
        except Exception as exc:
            st.error(f"Errore durante l'elaborazione dei dati meteo/GPX: {exc}")
            st.stop()

    # Aggiorna la temperatura di gonfiaggio in tempo reale senza rifare chiamate API
    plugin.pump_temp_c = float(temp_casa)
    phys = plugin.calculate_physics()
    briefing = plugin.build_rider_briefing(phys)
    stats = plugin.parent.terrain_summary

    # 1. BANNER PRINCIPALE DI SICUREZZA
    banner_fn = getattr(st, briefing["banner_type"], st.info)
    banner_fn(briefing["headline"])

    # 2. SCHEDE SINTETICHE PER CHI PEDALA
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Percorso & Dislivello",
        f"{stats['total_km']:.1f} km · {stats['elev_gain_m']} m+",
        delta=f"{stats['pct_gravel']:.0f}% sterrato" if stats["pct_gravel"] > 0 else "100% asfalto",
        delta_color="off",
    )
    m2.metric(
        "Aria / Percepita Min",
        f"{phys['ride_temp']:.1f}°C",
        delta=f"Min in sella: {phys['min_apparent']:.1f}°C",
        delta_color="off",
    )
    m3.metric(
        "Pressione (Meteo / Totale)",
        f"{phys['delta_meteo_bar']:+.2f} bar meteo",
        delta=f"Tot. con fondo: {phys['delta_total_bar']:+.2f} bar ({phys['delta_total_pct']:+.0f}%)",
        delta_color="off",
    )
    lens_parts = briefing["main_lens"].split(" (", 1)
    lens_title = lens_parts[0]
    lens_sub = lens_parts[1].rstrip(")") if len(lens_parts) > 1 else "Standard"
    m4.metric(
        "Lenti Consigliate",
        lens_title,
        delta=lens_sub,
        delta_color="off",
    )

    # 3. BRIEFING PRATICO (ABBIGLIAMENTO, FONDO, VENTO)
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown("**🧥 Come vestirsi**")
        st.write(briefing["clothing"])
    with b2:
        st.markdown("**🛞 Aderenza & Pressioni**")
        st.write(briefing["grip_summary"])
        for n in phys["notes"]:
            st.caption(n)
    with b3:
        st.markdown("**💨 Vento & Raffiche**")
        st.write(briefing["wind_summary"])

    # 4. MAPPA INTERATTIVA FOLIUM
    st.subheader("🗺️ Mappa Interattiva Fondo & Vento")
    st.caption("Clicca su un tratto del percorso per leggere temperatura del suolo, punto di brina e bagnato stradale. Fai zoom per esplodere i vettori vento.")
    mappa = plugin.generate_combined_map(exposure_level=esposizione)
    st_folium(mappa, use_container_width=True, height=540, returned_objects=[])

    # 5. SEZIONE AVANZATA NASCOSTA PER I PIÙ ESPERTI
    with st.expander("🔬 Telemetria Fisica Completa (Checkpoint ICON-2I, Punto di Brina, Nubi L/M/H, Pressioni Gravel)"):
        st.markdown(
            f"**Riferimento assoluto gravel tubeless 44–45 mm alla pompa ({temp_casa}°C):** "
            f"`ANT {phys['pump_ant']} bar` | `POST {phys['pump_post']} bar` "
            f"*(Target esercizio: `{phys['target_ant']} / {phys['target_post']} bar`)*"
        )

        rows_table = []
        for w in plugin.weather_checkpoints:
            rows_table.append({
                "Km": w["km"],
                "Ora": w["time"],
                "Fondo": w.get("surface_type", "asphalt"),
                "Stato": w["alarm_level"],
                "Aria (°C)": w["temp"],
                "Percepita (°C)": w["apparent_temp"],
                "Suolo (°C)": w["t_surf"],
                "Brina Tf (°C)": w["frost_point"],
                "W_road": w["w_road_idx"],
                "Soil": round(w["soil"], 3),
                "Vento / Raff. (km/h)": f"{w['wind']:.0f} / {w.get('wind_gusts', w['wind']):.0f}",
                "Nubi L/M/H (%)": f"{int(w['c_low'])}/{int(w['c_mid'])}/{int(w['c_high'])}",
                "Vis / Code": f"{w.get('visibility', 10000)}m / {w.get('weather_code', 0)}",
                "UV": w["uv"],
                "Lenti": w["lens_cat"],
                "Modello": w["model"],
            })

        st.dataframe(pd.DataFrame(rows_table), use_container_width=True, hide_index=True)
