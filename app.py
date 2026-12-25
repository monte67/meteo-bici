from datetime import date, datetime, time, timedelta
import hashlib
import html
from pathlib import Path
import re
import threading
import time as pytime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

import physics_engine
import weather_core

from weather_core import (
    EmptyWeatherResultError,
    RaceEngineerAnalyzer,
    RaceEngineerCalculator,
    WeatherVisualizerPro,
)

st.set_page_config(
    page_title="Meteo e Fondo Bici",
    page_icon="🚴",
    layout="wide",
)

st.title("🚴 Analisi Meteo, Fondo e Gomme")
st.caption("Previsione microclimatica ad alta risoluzione (ICON-2I 2.2 km) lungo la tua traccia GPX.")

# Orizzonte massimo in giorni del selettore data: allinealo al download meteo in weather_core.py
# (es. 2–3 giorni se usi solo ICON-2I/D2; 7 giorni se fai fallback su modelli globali/best_match)
MAX_FORECAST_DAYS = 7

# Alza CACHE_SCHEMA ("v2", "v3"...) solo se cambi logica in app.py
# che altera il risultato salvato in cache senza modificare weather_core.py o physics_engine.py
CACHE_SCHEMA = "v1"


def _today_rome() -> date:
    try:
        return datetime.now(ZoneInfo("Europe/Rome")).date()
    except ZoneInfoNotFoundError:
        return date.today()


def _compute_cache_version() -> str:
    hasher = hashlib.sha256()
    found_any = False
    for mod in (weather_core, physics_engine):
        try:
            # Hashing dei byte del file (non del timestamp): identico su PC, server e Cloud
            raw_bytes = Path(mod.__file__).read_bytes()
        except (OSError, TypeError, AttributeError):
            continue
        hasher.update(mod.__name__.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(raw_bytes)
        hasher.update(b"\0")
        found_any = True

    digest = hasher.hexdigest()[:12] if found_any else "static"
    return f"{CACHE_SCHEMA}-{digest}"


CACHE_VERSION = _compute_cache_version()

class OverpassUnavailableError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        analyzer=None,
        reason: str = "",
        skipped_analyze: bool = False,
    ):
        super().__init__(message)
        self.analyzer = analyzer
        self.reason = reason
        self.skipped_analyze = skipped_analyze


class OverpassIncompleteResult(RuntimeError):
    """Trasporta risultati parziali (strade incomplete o fontanelle KO)
    senza farli memorizzare da @st.cache_data per 12 ore."""
    def __init__(self, analyzer, rec):
        super().__init__("Risultato Overpass incompleto (escluso dalla cache 12h).")
        self.analyzer = analyzer
        self.rec = rec


OVERPASS_COOLDOWN_HARD_SEC = 90.0   # 429, 403, 502, 503, rete, cooldown globale
OVERPASS_COOLDOWN_SLOW_SEC = 45.0   # 504, ReadTimeout, timeout_remark


@st.cache_resource(show_spinner=False)
def _get_overpass_circuit_breaker() -> dict:
    # Solo metadati aggregati e timestamp monotonic (mai dati utente)
    return {"down_until": 0.0, "reason": "", "lock": threading.Lock()}


def _overpass_cooldown_info() -> tuple[float, str]:
    state = _get_overpass_circuit_breaker()
    with state["lock"]:
        rem = max(0.0, state["down_until"] - pytime.monotonic())
        return (rem, state["reason"]) if rem > 0 else (0.0, "")


def _classify_overpass_cooldown(diagnostics: list[dict]) -> tuple[float, str]:
    failed = [d for d in (diagnostics or []) if d.get("esito") not in ("ok", "cache_hit")]
    stati = [str(d.get("stato", "")) for d in failed]
    counts: dict[str, int] = {}
    for s in stati:
        counts[s] = counts.get(s, 0) + 1
    top = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))

    hard_tokens = ("429", "403", "502", "503", "cooldown", "Connect", "ConnectionError", "SSL")
    slow_tokens = ("504", "ReadTimeout", "timeout_remark")

    if any(tok in s for s in stati for tok in hard_tokens):
        return OVERPASS_COOLDOWN_HARD_SEC, top or "rate-limit / server offline"
    if any(tok in s for s in stati for tok in slow_tokens):
        return OVERPASS_COOLDOWN_SLOW_SEC, top or "mirror lenti / timeout"
    if not stati:
        return OVERPASS_COOLDOWN_SLOW_SEC, "risposta assente"
    # out_of_memory / HTTP 400 / budget_esaurito possono dipendere dalla singola traccia
    return 0.0, top


def _trip_overpass_cooldown(seconds: float, reason: str = "") -> None:
    if seconds <= 0:
        return
    state = _get_overpass_circuit_breaker()
    with state["lock"]:
        now = pytime.monotonic()
        if now >= state["down_until"]:
            state["down_until"] = now + seconds
            state["reason"] = reason


@st.cache_data(ttl=12 * 3600, max_entries=80, show_spinner=False)
def run_terrain_analysis(gpx_hash: str, _gpx_bytes: bytes, cache_ver: str):
    analyzer = RaceEngineerAnalyzer(_gpx_bytes)
    rem_s, cd_reason = _overpass_cooldown_info()

    if rem_s > 0:
        # Non bloccare tracce già presenti per intero nella cache disco locale
        cached_hit = None
        try:
            ck = analyzer._overpass_cache_key()
            cached_hit = analyzer._load_overpass_cache(ck)
        except Exception:
            cached_hit = None

        water_needed = float(analyzer.terrain_summary["total_km"]) >= max(
            0.0, weather_core.WATER_SEARCH_INTERVAL_KM - 0.5
        )
        ran_analyze = False
        if (
            cached_hit
            and isinstance(cached_hit.get("roads"), list)
            and cached_hit["roads"]
            and (
                (bool(cached_hit.get("water_ok")) and isinstance(cached_hit.get("water"), list))
                or not water_needed
            )
        ):
            ran_analyze = True
            analyzer.analyze_data(use_cache=True)
            if analyzer.overpass_ok:
                calc = RaceEngineerCalculator(analyzer.terrain_summary)
                calc.calculate()
                if not analyzer.overpass_partial and not analyzer.water_error:
                    return analyzer, calc.recommendation
                raise OverpassIncompleteResult(analyzer, calc.recommendation)

        msg = (
            f"OpenStreetMap Overpass in pausa temporanea (~{int(round(rem_s))} s residui)"
            + (f" — ultimo errore: {cd_reason}" if cd_reason else ".")
        )
        if not (ran_analyze and analyzer.overpass_error):
            analyzer.overpass_error = msg
        analyzer.overpass_ok = False
        raise OverpassUnavailableError(
            analyzer.overpass_error,
            analyzer=analyzer,
            reason=cd_reason,
            skipped_analyze=not ran_analyze,
        )

    analyzer.analyze_data()
    if not analyzer.overpass_ok:
        cd_sec, reason = _classify_overpass_cooldown(analyzer.overpass_diagnostics)
        _trip_overpass_cooldown(cd_sec, reason)
        msg = analyzer.overpass_error or "OpenStreetMap Overpass non disponibile."
        raise OverpassUnavailableError(
            msg,
            analyzer=analyzer,
            reason=reason,
            skipped_analyze=False,
        )

    calc = RaceEngineerCalculator(analyzer.terrain_summary)
    calc.calculate()

    # Non salvare in cache 12h risultati con strade incomplete o fontanelle fallite
    if getattr(analyzer, "overpass_partial", False) or getattr(analyzer, "water_error", None):
        raise OverpassIncompleteResult(analyzer, calc.recommendation)

    return analyzer, calc.recommendation


def _terrain_cache_signature(analyzer) -> str:
    stats = getattr(analyzer, "terrain_summary", {}) or {}
    partial_ok_count = (
        sum(
            1
            for d in (getattr(analyzer, "overpass_diagnostics", None) or ())
            if d.get("esito") in ("ok", "cache_hit")
        )
        if getattr(analyzer, "overpass_partial", False)
        else ""
    )
    return "|".join([
        str(bool(getattr(analyzer, "overpass_ok", False))),
        str(bool(getattr(analyzer, "overpass_partial", False))),
        str(bool(getattr(analyzer, "water_error", None))),
        str(bool(getattr(analyzer, "has_elevation", True))),
        str(getattr(analyzer, "elevation_source", "gpx")),
        str(len(getattr(analyzer, "smart_water_stops", None) or ())),
        str(len(getattr(analyzer, "all_water_nodes", None) or ())),
        f"{stats.get('pct_gravel', 0.0):.2f}",
        f"{stats.get('elev_gain_m', 0)}",
        str(partial_ok_count),
    ])


@st.cache_data(ttl=1800, max_entries=60, show_spinner=False)
def run_weather_analysis(
    gpx_hash: str,
    date_str: str,
    time_str: str,
    avg_speed_kmh: float,
    terrain_sig: str,
    cache_ver: str,
    _analyzer,
    _rec,
):
    plugin = WeatherVisualizerPro(_analyzer, _rec)
    plugin.setup_parameters(date_str, time_str, pump_temp=19.0, avg_speed_kmh=avg_speed_kmh)
    plugin.analyze_4d_weather()
    return plugin

def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def render_worst_scenario_box(briefing: dict) -> None:
    fallback_colors = {
        "error": "#e74c3c",
        "warning": "#e67e22",
        "success": "#2ecc71",
        "info": "#3498db",
    }
    raw_hex = str(
        briefing.get("banner_color")
        or fallback_colors.get(briefing.get("banner_type"), "#3498db")
    ).strip().lstrip("#")

    r, g, b = 52, 152, 219  # fallback #3498db se il codice fosse invalido
    if len(raw_hex) == 6:
        try:
            r, g, b = int(raw_hex[0:2], 16), int(raw_hex[2:4], 16), int(raw_hex[4:6], 16)
        except ValueError:
            pass

    # Su sfondo chiaro i toni più luminosi (giallo, ciano, verde, ambra) perdono stacco sul bordo:
    # scuri solo il contorno del 20%, mantenendo il riempimento fedelissimo alla palette mappa.
    if _relative_luminance((r, g, b)) > 0.40:
        br, bg, bb = (int(round(c * 0.80)) for c in (r, g, b))
    else:
        br, bg, bb = r, g, b

    headline = str(briefing.get("headline", "")).strip()
    if " — " in headline:
        title, detail = headline.split(" — ", 1)
        body_html = f"<strong>{html.escape(title)}</strong> — {html.escape(detail)}"
    else:
        body_html = f"<strong>{html.escape(headline)}</strong>"

    # Stringa HTML su una riga (zero indentazione) per evitare artefatti <pre><code> del parser Markdown
    banner_html = (
        f'<div style="'
        f'background-color: rgba({r}, {g}, {b}, 0.14);'
        f'border: 1px solid rgba({br}, {bg}, {bb}, 0.35);'
        f'border-left: 6px solid rgb({br}, {bg}, {bb});'
        f'border-radius: 8px;'
        f'padding: 14px 16px;'
        f'margin: 0 0 1rem 0;'
        f'color: inherit;'
        f'font-size: 0.98rem;'
        f'line-height: 1.45;'
        f'">{body_html}</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)

_MOBILE_UA_RE = re.compile(
    r"android|iphone|ipod|ipad|mobile|blackberry|iemobile|opera mini",
    re.IGNORECASE,
)


def _is_mobile_client() -> bool:
    try:
        headers = st.context.headers
        ua = headers.get("User-Agent") or headers.get("user-agent") or ""
        return bool(_MOBILE_UA_RE.search(str(ua)))
    except (AttributeError, KeyError, RuntimeError, TypeError):
        return False

def _format_open_meteo_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, requests.exceptions.Timeout):
        return (
            "I server meteo Open-Meteo hanno impiegato troppo tempo a rispondere (timeout).",
            "Di solito è un picco temporaneo. Attendi 10–20 secondi e premi di nuovo **🚀 Analizza Percorso**.",
        )
    if isinstance(exc, requests.exceptions.ConnectionError):
        return (
            "Impossibile raggiungere i server meteo Open-Meteo.",
            "Controlla la connessione o un eventuale blocco DNS/proxy, poi riprova.",
        )
    if isinstance(exc, requests.exceptions.HTTPError):
        code = getattr(exc.response, "status_code", None)
        if code == 429:
            return (
                "Limite di richieste raggiunto su Open-Meteo (HTTP 429).",
                "Attendi 1–2 minuti prima di rilanciare l'analisi.",
            )
        if code == 400:
            return (
                "Richiesta meteo rifiutata da Open-Meteo (HTTP 400).",
                "Verifica che data/ora siano nell'intervallo previsto dal modello e che la traccia abbia coordinate valide.",
            )
        if code in (500, 502, 503, 504):
            return (
                f"Errore temporaneo lato server Open-Meteo (HTTP {code}).",
                "Riprova tra qualche minuto premendo **🚀 Analizza Percorso**.",
            )
        return (
            f"Risposta HTTP inattesa da Open-Meteo (HTTP {code or 'N/D'}).",
            "Riprova tra poco o controlla i dettagli tecnici qui sotto.",
        )
    if isinstance(exc, ValueError):
        return (
            "Risposta non valida dal servizio meteo (formato dati inatteso).",
            "Riprova tra poco; se si ripete, controlla il dettaglio tecnico qui sotto.",
        )
    if isinstance(exc, requests.exceptions.RequestException):
        return (
            "Errore di comunicazione con i server meteo Open-Meteo.",
            "Riprova tra qualche secondo premendo **🚀 Analizza Percorso**.",
        )
    return (
        "Errore interno inatteso durante l'analisi meteo.",
        "Copia i dettagli tecnici qui sotto per il debug.",
    )


def _render_overpass_diagnostics(analyzer) -> None:
    diags = getattr(analyzer, "overpass_diagnostics", None) or []
    err = getattr(analyzer, "overpass_error", None)
    w_err = getattr(analyzer, "water_error", None)
    from_cache = bool(getattr(analyzer, "overpass_from_cache", False))
    partial = bool(getattr(analyzer, "overpass_partial", False))
    osm_ok = bool(getattr(analyzer, "overpass_ok", False))

    if not (diags or err or w_err or from_cache):
        return

    failed_count = sum(1 for d in diags if d.get("esito") not in ("ok", "cache_hit"))
    label = (
        f"🛠️ Diagnostica server Overpass ({failed_count} tentativi falliti/retry)"
        if failed_count
        else "🛠️ Diagnostica server Overpass"
    )
    with st.expander(label, expanded=False):
        st.caption(f"Stato: `ok={osm_ok}` · `partial={partial}` · `from_cache={from_cache}`")
        if err:
            st.markdown(f"**Strade / fondo:** {err}")
        if w_err:
            st.markdown(f"**Fontanelle:** {w_err}")
        if diags:
            st.dataframe(pd.DataFrame(diags), use_container_width=True, hide_index=True)

# --- BARRA LATERALE ---
with st.sidebar:
    st.header("⚙️ Parametri Uscita")
    uploaded_gpx = st.file_uploader("Carica traccia .GPX", type=["gpx"])

    today_it = _today_rome()
    max_date = today_it + timedelta(days=MAX_FORECAST_DAYS)

    col_d, col_t = st.columns(2)
    with col_d:
        data_partenza = st.date_input(
            "Data",
            value=today_it,
            min_value=today_it,
            max_value=max_date,
            format="DD/MM/YYYY",
        )
    with col_t:
        ora_partenza = st.time_input("Partenza", value=time(8, 30), step=1800)

    date_time_ok = (
        data_partenza is not None
        and ora_partenza is not None
        and today_it <= data_partenza <= max_date
    )
    if not date_time_ok:
        st.caption(
            f"⚠️ Inserisci un'ora e una data valide (tra **{today_it.strftime('%d/%m/%Y')}** "
            f"e **{max_date.strftime('%d/%m/%Y')}**)."
        )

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

    soglia_labels = {
        1: "1 · Soglia bassa (Segnala facilmente)",
        2: "2 · Soglia medio-bassa",
        3: "3 · Soglia media (Standard)",
        4: "4 · Soglia medio-alta",
        5: "5 · Soglia elevata (Solo vento forte)",
    }

    soglia_vento = st.slider(
        "Soglia allarme vento",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        help=(
            "Imposta l'asticella di intensità del vento oltre la quale far scattare gli allarmi e i vettori sulla mappa.\n\n"
            "• **1–2 · Soglia bassa (segnala facilmente):** consigliata in **luoghi per natura poco ventosi o calmi** "
            "(es. Pianura Padana), dove anche un vento moderato rappresenta una condizione straordinaria da segnalare "
            "e una soglia elevata non scatterebbe quasi mai.\n\n"
            "• **3 · Soglia media:** taratura bilanciata.\n\n"
            "• **4–5 · Soglia elevata (segnala solo vento forte):** consigliata sulla **costa o in luoghi per natura ventosi**, "
            "dove una brezza tesa è la normalità e una soglia bassa trasformerebbe l'intera mappa in un allarme continuo."
        ),
    )
    st.caption(f"Attuale: **{soglia_labels[soglia_vento]}**")

    analizza_btn = st.button(
        "🚀 Analizza Percorso",
        type="primary",
        use_container_width=True,
        disabled=not date_time_ok,
        help="Avvia l'analisi del percorso. I risultati restano in cache; se OpenStreetMap era offline, riprova automaticamente.",
    )
    
    modalita_mobile = st.toggle(
        "Modalità mobile (mappa leggera)",
        value=_is_mobile_client(),
        help="Riduce i vertici della traccia (~18 m), dirada le frecce vento (~550 m) e chiude la legenda.",
    )
    
    st.caption(f"Build cache: `{CACHE_VERSION}`")

MAX_GPX_BYTES = 10 * 1024 * 1024  # 10 MB


def _reset_gpx_session() -> None:
    st.session_state["ready"] = False
    st.session_state["loaded_gpx_id"] = None
    st.session_state.pop("applied_params", None)
    st.session_state.pop("osm_fallback_gpx_id", None)
    st.session_state.pop("osm_fallback_data", None)
    st.session_state.pop("osm_partial_gpx_id", None)
    st.session_state.pop("osm_partial_data", None)


# --- CONTENUTO PRINCIPALE ---
if uploaded_gpx is None:
    _reset_gpx_session()
    if _is_mobile_client():
        st.info("Apri il menu in alto a sinistra (`>>`) per caricare il tuo file **.GPX** e iniziare l'analisi.")
    else:
        st.info("👈 Carica un file **.GPX** nella barra laterale per iniziare l'analisi del percorso.")
    st.stop()

if uploaded_gpx.size == 0:
    _reset_gpx_session()
    st.error("Il file caricato è vuoto (0 byte). Controlla di aver esportato correttamente la traccia `.gpx`.")
    st.stop()

if uploaded_gpx.size > MAX_GPX_BYTES:
    _reset_gpx_session()
    size_mb = uploaded_gpx.size / (1024 * 1024)
    st.error(
        f"Il file è troppo grande ({size_mb:.1f} MB). Il limite massimo è "
        f"{MAX_GPX_BYTES // (1024 * 1024)} MB: carica un `.gpx` standard "
        "(di solito pesa da pochi KB a 2–3 MB)."
    )
    st.stop()

gpx_bytes = uploaded_gpx.getvalue()
if not gpx_bytes or len(gpx_bytes) > MAX_GPX_BYTES:
    _reset_gpx_session()
    st.error("Dimensione del file `.gpx` non valida. Prova a ricaricare la traccia.")
    st.stop()

gpx_hash = hashlib.sha256(gpx_bytes).hexdigest()
gpx_id = f"{uploaded_gpx.name}_{gpx_hash[:12]}"
fallback_key = f"{gpx_id}_{CACHE_VERSION}"

# Se viene caricato un nuovo file GPX, resta in attesa finché non viene premuto il pulsante
if st.session_state.get("loaded_gpx_id") != gpx_id:
    st.session_state["loaded_gpx_id"] = gpx_id
    st.session_state["ready"] = False
    st.session_state.pop("applied_params", None)
    st.session_state.pop("osm_fallback_gpx_id", None)
    st.session_state.pop("osm_fallback_data", None)
    st.session_state.pop("osm_partial_gpx_id", None)
    st.session_state.pop("osm_partial_data", None)

# Se l'utente preme il pulsante, azzera fallback e parziali locali della sessione
if analizza_btn and date_time_ok:
    st.session_state.pop("osm_fallback_gpx_id", None)
    st.session_state.pop("osm_fallback_data", None)
    st.session_state.pop("osm_partial_gpx_id", None)
    st.session_state.pop("osm_partial_data", None)
    st.session_state["ready"] = True

current_params = (
    {
        "date_str": data_partenza.isoformat(),
        "time_str": ora_partenza.strftime("%H:%M"),
        "avg_speed_kmh": float(ritmo_kmh),
    }
    if date_time_ok
    else None
)
params_to_run = (
    current_params
    if (analizza_btn and date_time_ok)
    else st.session_state.get("applied_params")
)

if not st.session_state.get("ready") or not params_to_run:
    if not date_time_ok:
        st.warning(
            f"Imposta una data valida (tra **{today_it.strftime('%d/%m/%Y')}** e "
            f"**{max_date.strftime('%d/%m/%Y')}**) e un'ora di partenza nella barra laterale per procedere."
        )
    else:
        st.info(
            f"📂 Traccia **{uploaded_gpx.name}** caricata. Imposta data, ora e parametri nella barra laterale, "
            "poi premi **🚀 Analizza Percorso** per avviare il calcolo."
        )
    st.stop()

if st.session_state.get("ready"):
    with st.spinner("Analisi fondo stradale (OpenStreetMap) e previsione 4D (ICON-2I 2.2 km)..."):
        analyzer = None
        rec = None

        # --- FASE 1: GPX + OVERPASS ---
        try:
            if st.session_state.get("osm_fallback_gpx_id") == fallback_key:
                analyzer, rec = st.session_state["osm_fallback_data"]
            elif st.session_state.get("osm_partial_gpx_id") == fallback_key:
                analyzer, rec = st.session_state["osm_partial_data"]
            else:
                try:
                    analyzer, rec = run_terrain_analysis(
                        gpx_hash=gpx_hash,
                        _gpx_bytes=gpx_bytes,
                        cache_ver=CACHE_VERSION,
                    )
                except OverpassIncompleteResult as partial_exc:
                    analyzer, rec = partial_exc.analyzer, partial_exc.rec
                    st.session_state["osm_partial_gpx_id"] = fallback_key
                    st.session_state["osm_partial_data"] = (analyzer, rec)
                except OverpassUnavailableError as osm_exc:
                    if osm_exc.analyzer is not None:
                        analyzer = osm_exc.analyzer
                        # Se analyze_data() non era partito (cooldown), prova il DEM qui
                        if osm_exc.skipped_analyze and not analyzer.has_elevation:
                            analyzer._backfill_elevation_from_dem()
                    else:
                        analyzer = RaceEngineerAnalyzer(gpx_bytes)
                        analyzer.overpass_ok = False
                        analyzer.overpass_error = str(osm_exc)
                        if not analyzer.has_elevation:
                            analyzer._backfill_elevation_from_dem()
                    calc = RaceEngineerCalculator(analyzer.terrain_summary)
                    calc.calculate()
                    rec = calc.recommendation
                    st.session_state["osm_fallback_gpx_id"] = fallback_key
                    st.session_state["osm_fallback_data"] = (analyzer, rec)
        except ValueError as exc:
            st.error(f"File `.gpx` non valido: {exc}")
            st.stop()
        except Exception as exc:
            st.error("Errore imprevisto durante la lettura della traccia GPX o l'analisi del fondo.")
            with st.expander("Dettagli tecnici per il debug"):
                st.code(f"{type(exc).__name__}: {exc}", language="text")
            st.stop()

        # --- FASE 2: OPEN-METEO 4D ---
        terrain_sig = _terrain_cache_signature(analyzer)
        try:
            plugin = run_weather_analysis(
                gpx_hash=gpx_hash,
                date_str=params_to_run["date_str"],
                time_str=params_to_run["time_str"],
                avg_speed_kmh=params_to_run["avg_speed_kmh"],
                terrain_sig=terrain_sig,
                cache_ver=CACHE_VERSION,
                _analyzer=analyzer,
                _rec=rec,
            )
            st.session_state["applied_params"] = dict(params_to_run)
        except EmptyWeatherResultError as exc:
            missing_kms = getattr(exc, "missing_kms", None) or []
            km_txt = (
                f" (checkpoint senza dati ai km: {', '.join(f'{k:.1f}' for k in missing_kms)})"
                if missing_kms
                else ""
            )
            st.error(
                "**Open-Meteo non ha restituito temperature valide per questa uscita**"
                f"{km_txt}. Controlla data/ora o riprova tra qualche minuto."
            )
            _render_overpass_diagnostics(analyzer)
            st.stop()
        except Exception as exc:
            title, hint = _format_open_meteo_error(exc)
            st.error(f"**{title}**\n\n{hint}")
            if analyzer is not None and not getattr(analyzer, "overpass_ok", True):
                st.caption("Nota: anche il rilevamento sterrato Overpass non era disponibile in questa esecuzione.")
            with st.expander("Dettagli tecnici per il debug"):
                detail_lines = [f"{type(exc).__name__}: {exc}"]
                resp = getattr(exc, "response", None)
                if resp is not None:
                    detail_lines.append(f"HTTP status: {resp.status_code}")
                    reason = ""
                    try:
                        payload = resp.json()
                        if isinstance(payload, dict):
                            reason = str(payload.get("reason") or payload.get("error") or "")
                    except ValueError:
                        reason = (resp.text or "")[:200].replace("\n", " ")
                    if reason:
                        detail_lines.append(f"Server reason: {reason[:250]}")
                st.code("\n".join(detail_lines), language="text")
            _render_overpass_diagnostics(analyzer)
            st.stop()

    osm_ok = bool(getattr(analyzer, "overpass_ok", False))
    osm_partial = bool(getattr(analyzer, "overpass_partial", False))
    osm_error = getattr(analyzer, "overpass_error", None)
    water_error = getattr(analyzer, "water_error", None)
    missing_temp_kms = getattr(plugin, "missing_temp_checkpoints", None) or []

    if not osm_ok:
        wait_s, _ = _overpass_cooldown_info()
        retry_hint = (
            f" Potrai riprovare premendo **🚀 Analizza Percorso** tra circa {int(round(wait_s))} s**."
            if wait_s > 0
            else " Premi **🚀 Analizza Percorso** nella barra laterale per riprovare."
        )
        cause_line = f"\n\n*Dettaglio:* {osm_error}" if osm_error else ""
        st.warning(
            "⚠️ **Server cartografici OpenStreetMap non disponibili:** il rilevamento automatico dello sterrato "
            "non è riuscito (il fondo viene mostrato come asfalto neutro). Previsioni meteo e compensazione termica restano attive."
            f"{retry_hint}{cause_line}"
        )
    elif osm_partial:
        cause_line = f"\n\n*Dettaglio:* {osm_error}" if osm_error else ""
        st.warning(
            "⚠️ **Copertura sterrato parziale (OpenStreetMap):** alcuni tratti della traccia non hanno ricevuto risposta da Overpass "
            "e sono mostrati come asfalto provvisorio. I tratti già scaricati restano in cache: premi **🚀 Analizza Percorso** "
            "per ritentare solo i settori mancanti."
            f"{cause_line}"
        )

    if osm_ok and water_error:
        st.info(
            "💧 **Fontanelle non completamente recuperate:** OpenStreetMap ha restituito un errore sulla ricerca acqua potabile. "
            "Fondo, meteo e pressioni restano validi."
        )

    if missing_temp_kms:
        st.warning(
            "⚠️ **Previsione meteo incompleta:** nessun modello ha fornito temperature valide ai km "
            f"{', '.join(f'{k:.1f}' for k in missing_temp_kms)} (checkpoint saltati)."
        )

    applied_params = st.session_state["applied_params"]
    applied_date_it = date.fromisoformat(applied_params["date_str"]).strftime("%d/%m/%Y")
    if current_params is None:
        st.warning(
            f"⚠️ Data o ora mancanti o fuori intervallo nella barra laterale "
            f"(i risultati mostrati sono ancora riferiti a **{applied_date_it}** "
            f"alle **{applied_params['time_str']}**)."
        )
    elif current_params != applied_params:
        st.info(
            f"🔄 **Parametri modificati in attesa di ricalcolo:** i risultati mostrati sono riferiti a "
            f"**{applied_date_it}** alle **{applied_params['time_str']}** "
            f"(passo **{applied_params['avg_speed_kmh']:.0f} km/h**). "
            "Premi **🚀 Analizza Percorso** nella barra laterale per aggiornare la previsione "
            "*(temperatura di gonfiaggio, soglia vento e modalità mobile si aggiornano invece in tempo reale)*."
        )
    
    # Aggiorna la temperatura di gonfiaggio in tempo reale senza rifare chiamate API
    plugin.pump_temp_c = float(temp_casa)
    phys = plugin.calculate_physics()
    briefing = plugin.build_rider_briefing(phys)
    stats = plugin.parent.terrain_summary

    # 1. BANNER PRINCIPALE DI SICUREZZA
    render_worst_scenario_box(briefing)
    st.caption(
    "ℹ️ Stima basata su modelli meteo: non sostituisce l'osservazione diretta "
    "di asfalto, ponti, tratti in ombra e pozzanghere."
    )

    # 2. SCHEDE SINTETICHE PER CHI PEDALA (zero freccette ↑)
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        with st.container(border=True):
            has_ele = getattr(plugin.parent, "has_elevation", True)
            ele_source = getattr(plugin.parent, "elevation_source", "gpx")
            elev_lbl = f"{stats['elev_gain_m']} m+" if has_ele else "D+ N/D"
            st.metric(
                "Percorso & Dislivello",
                f"{stats['total_km']:.1f} km · {elev_lbl}",
            )
            partial_suffix = " (parziale)" if osm_partial else ""
            if not osm_ok:
                st.caption("Fondo: N/D (OSM offline)")
            elif stats["pct_gravel"] > 0:
                st.caption(f"Fondo: {stats['pct_gravel']:.0f}% sterrato{partial_suffix}")
            else:
                st.caption(f"Fondo: 100% asfalto{partial_suffix}")
            if ele_source == "dem":
                st.caption("Quota stimata da modello terreno")
            elif not has_ele:
                st.caption("GPX senza quote (recupero DEM non riuscito)")

    with m2:
        with st.container(border=True):
            st.metric(
                "Aria Media in Uscita",
                f"{phys['ride_temp']:.1f}°C",
            )
            st.caption(f"Percepita min: {phys['min_apparent']:.1f}°C")

    with m3:
        with st.container(border=True):
            st.metric(
                "Correzione Pressione",
                f"{phys['delta_meteo_bar']:+.2f} bar",
            )
            if not osm_ok:
                st.caption("Solo meteo (fondo N/D)")
            elif osm_partial:
                st.caption(f"Con fondo: {phys['delta_total_bar']:+.2f} bar (parziale)")
            else:
                st.caption(f"Con fondo: {phys['delta_total_bar']:+.2f} bar ({phys['delta_total_pct']:+.0f}%)")

    lens_parts = briefing["main_lens"].split(" (", 1)
    lens_title = lens_parts[0]
    lens_sub = lens_parts[1].rstrip(")") if len(lens_parts) > 1 else "Standard"
    with m4:
        with st.container(border=True):
            st.metric(
                "Lenti Consigliate",
                lens_title,
            )
            st.caption(f"Tinta: {lens_sub}")

    # 3. BRIEFING PRATICO (ABBIGLIAMENTO, FONDO, VENTO)
    b1, b2, b3 = st.columns(3)
    with b1:
        with st.container(border=True):
            st.markdown("**🧥 Come vestirsi**")
            st.write(briefing["clothing"])
    with b2:
        with st.container(border=True):
            st.markdown("**🛞 Aderenza & Pressioni**")
            st.write(briefing["grip_summary"])
            for n in phys["notes"]:
                st.caption(n)
            st.caption(
                "ℹ️ *Beta: i Δ bar sono riferiti a un assetto standard (~70 kg, 44 mm tubeless, rif. asfalto 2.30 bar). "
                "Sommali o sottraili alla tua pressione abituale.*"
            )
    with b3:
        with st.container(border=True):
            st.markdown("**💨 Vento & Raffiche**")
            st.write(briefing["wind_summary"])

    # 4. MAPPA INTERATTIVA FOLIUM
    st.subheader("🗺️ Mappa Interattiva Fondo & Vento")
    st.caption(
        "Clicca su un tratto del percorso per leggere temperatura del suolo, punto di brina/rugiada e bagnato stradale. "
        "Fai zoom per esplodere i vettori vento. In alto a destra puoi cambiare tipo di mappa"
    )
    mappa = plugin.generate_combined_map(
        exposure_level=soglia_vento,
        decimate_step_m=18.0 if modalita_mobile else 0.0,
        wind_step_km=0.55 if modalita_mobile else 0.25,
        compact_legend=modalita_mobile,
    )
    components.html(
        mappa.get_root().render(),
        height=440 if modalita_mobile else 540,
        scrolling=False,
    )

    # 5. SEZIONE AVANZATA NASCOSTA PER I PIÙ ESPERTI
    with st.expander("🔬 Telemetria Fisica Completa (Checkpoint ICON-2I, Punto di Brina/Rugiada, Nubi L/M/H, Pressioni Gravel)"):
        st.markdown(
            f"**Pressioni assolute alla pompa ({temp_casa}°C) — assetto rif. 44 mm / ~70 kg:** "
            f"`ANT {phys['pump_ant']} bar` | `POST {phys['pump_post']} bar` "
            f"*(Target esercizio: `{phys['target_ant']} / {phys['target_post']} bar`)*"
        )
        st.caption(
            "Assetto di riferimento: gravel tubeless 44 mm, ~70 kg, base asfalto 2.30 bar. "
            "Se usi copertoni, pesi o pressioni diverse (es. bici da corsa 28 mm a 5.5 bar), "
            "non prendere i bar assoluti come target diretto."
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
                "Rugiada / Brina (°C)": w["frost_point"],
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
        
    # 6. DIAGNOSTICA TECNICA OVERPASS (sempre fuori dall'expander sopra)
    _render_overpass_diagnostics(analyzer)
