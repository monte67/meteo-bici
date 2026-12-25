from datetime import datetime, timedelta
import math
import re
import html
import os
import time
import gzip
import zlib
import hashlib
import json
import tempfile
from pathlib import Path
import gpxpy
import pandas as pd
import numpy as np
import folium
from folium import plugins
import requests
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString
from shapely.strtree import STRtree

from physics_engine import (
    WinterPhysicsEngine,
    prepare_icon2i_dataframe,
    map_winter_to_core_alarm,
    VALID_ALERT_CODES,
)

class EmptyWeatherResultError(ValueError):
    """Sollevata quando Open-Meteo risponde senza temperature utilizzabili."""

    def __init__(self, missing_kms=None, message=""):
        super().__init__(
            message
            or "Dati di temperatura non disponibili per il percorso e la data selezionati "
               "(possibile copertura assente o coordinate fuori griglia)."
        )
        self.missing_kms = list(missing_kms or [])

# --- COSTANTI DI DOMINIO ---
ZONE_PRESSURES = {
    "A": 2.30,
    "B": 2.10,
    "C": 1.85,
    "D": 1.75,
}
REF_ROAD_PRESSURE_BAR = ZONE_PRESSURES["A"]

PAVED_SURFACES = [
    "asphalt", "paved", "concrete", "concrete:lanes", "concrete:plates",
    "chipseal", "paving_stones", "sett", "metal", "wood", "cobblestone"
]

WATER_SEARCH_INTERVAL_KM = 20.0
WATER_SEARCH_RADIUS_M = 500.0

OVERPASS_ROAD_SIMPLIFY_TOL_M = 25.0
OVERPASS_ROAD_AROUND_M = 65          # 25m tol + 30m matcher + ~0.7m rounding + ~9.3m margine
OVERPASS_ROAD_CLAUSE_MAX_KM = 3.0    # clausole corte = prefiltro bbox interno piccolo
OVERPASS_ROAD_CLAUSE_MAX_VERTS = 35
OVERPASS_ROAD_BATCH_KM = 13.0        # ~4 clausole da 3 km (+1 km di margine su searchsorted)
OVERPASS_ROAD_MAX_BATCH_CLAUSES = 4
OVERPASS_ROAD_MAX_BATCH_VERTS = 140
OVERPASS_ROAD_MAX_BISECT_DEPTH = 2   # 4 -> 2+2 -> 1+1 se serve scendere a 3 km

OVERPASS_WATER_SIMPLIFY_TOL_M = 40.0
OVERPASS_WATER_AROUND_M = 550        # 40m tol + 500m raggio + 10m margine
OVERPASS_WATER_CLAUSE_MAX_KM = 8.0
OVERPASS_WATER_CLAUSE_MAX_VERTS = 35
OVERPASS_WATER_BATCH_KM = 20.0
OVERPASS_WATER_MAX_BATCH_CLAUSES = 3
OVERPASS_WATER_MAX_BATCH_VERTS = 80

OVERPASS_SERVER_TIMEOUT_S = 18
OVERPASS_CONNECT_TIMEOUT_S = 6.0
OVERPASS_READ_TIMEOUT_S = 25.0       # +7s sopra server_t per coda/transfer
OVERPASS_TOTAL_BUDGET_S = 120.0
OVERPASS_MIN_REMAINING_S = 8.0
OVERPASS_INTER_BATCH_SLEEP_S = 1.2
OVERPASS_MAX_COOLDOWN_WAIT_S = 22.0
OVERPASS_COOLDOWN_BASE_S = 20.0
OVERPASS_COOLDOWN_CAP_S = 90.0
OVERPASS_UNPROVEN_WAIT_CAP_S = 2.0
OVERPASS_504_FAST_S = 5.0
OVERPASS_504_TIMEOUT_S = 12.0

OVERPASS_CACHE_VERSION = "v3_around_chunked"
OVERPASS_CACHE_TTL_DAYS = 30
OVERPASS_CACHE_DIR = Path(tempfile.gettempdir()) / "weather_core_overpass_cache"

OVERPASS_CH_URL = "https://api.overpass.ch/v1/interpreter"
OVERPASS_CH_MIN_INTERVAL_S = 2.1   # 60 / 2.1 ≈ 28.57 req/min (< limite 30/min)
OVERPASS_USER_AGENT = "MeteoProTourAnalyzer/1.0"


def _get_overpass_ch_api_key():
    key = (os.environ.get("OVERPASS_CH_API_KEY") or "").strip()
    if key:
        return key
    try:
        import streamlit as st
        val = st.secrets.get("OVERPASS_CH_API_KEY", "")
        if val:
            return str(val).strip()
    except Exception:
        pass
    try:
        from google.colab import userdata
        val = userdata.get("OVERPASS_CH_API_KEY")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return ""


def _build_overpass_pools(ch_key=""):
    pools = [
        ("main_de", [
            "https://overpass-api.de/api/interpreter",
            "https://lz4.overpass-api.de/api/interpreter",
        ]),
    ]
    if ch_key:
        pools.append(("overpass_ch", [OVERPASS_CH_URL]))
    pools.extend([
        ("private_coffee", ["https://overpass.private.coffee/api/interpreter"]),
        ("kumi", ["https://overpass.kumi.systems/api/interpreter"]),
    ])
    return pools


def _build_overpass_headers(url, ch_key=""):
    headers = {"User-Agent": OVERPASS_USER_AGENT}
    if ch_key and url == OVERPASS_CH_URL:
        headers["X-API-Key"] = ch_key
    return headers


def _pace_overpass_ch(url, last_host_call_ts, deadline, min_rem_s):
    if url != OVERPASS_CH_URL:
        return True
    prev_ts = last_host_call_ts.get(OVERPASS_CH_URL)
    if prev_ts is not None:
        pad_s = OVERPASS_CH_MIN_INTERVAL_S - (time.monotonic() - prev_ts)
        if pad_s > 0:
            if (deadline - time.monotonic() - pad_s) < min_rem_s:
                return False
            time.sleep(pad_s)
    last_host_call_ts[OVERPASS_CH_URL] = time.monotonic()
    return True


OVERPASS_POOLS = _build_overpass_pools()

CURRENT_MODEL = "ICON-2I Primary (2.2km) + Fallback D2/Globale"
MIN_ABSOLUTE_PRESSURE_BAR = 1.80
REAR_PRESSURE_OFFSET_BAR = 0.12
WINTER_REGIME_THRESHOLD_C = 14.0

FREEZING_PRECIP_CODES = {56, 57, 66, 67}
SNOW_MODERATE_CODES = {73, 75, 86}
SNOW_LIGHT_CODES = {71, 77, 85}
SLEET_CODES = {68, 69, 83, 84}
RAIN_MODERATE_CODES = {63, 65, 81, 82}
RAIN_LIGHT_CODES = {51, 53, 55, 61, 80}

ALL_SNOW_CODES = SNOW_MODERATE_CODES | SNOW_LIGHT_CODES | SLEET_CODES
ALL_RAIN_CODES = RAIN_MODERATE_CODES | RAIN_LIGHT_CODES

ICE_HAZARD_CODES = {"FREEZING_RAIN", "BLACK_ICE", "FREEZING_FOG", "EVAP_FREEZE"}
SNOW_OVERRIDE_BASE = {"SAFE", "COLD_DAMP", "THAW_MUD", "DENSE_FOG", "SEVERE_WINDCHILL"}
LIGHT_RAIN_MM_H = 0.2
PRECIP_RAIN_FALLBACK_CODES = ALL_RAIN_CODES | FREEZING_PRECIP_CODES | SLEET_CODES
RAIN_PROMOTE_BASE = {"DENSE_FOG", "SEVERE_WINDCHILL"}
CO_CONDITION_LABELS = {
    "EXTREME_COLD": "freddo estremo",
    "SEVERE_WINDCHILL": "freddo intenso",
    "DENSE_FOG": "nebbia fitta",
    "FROST": "brina",
    "AIR_FREEZE_RISK": "rischio ghiaccio aria",
    "THAW_MUD": "disgelo su sterrato",
}

WINTER_MAP_STYLES = {
    "FREEZING_RAIN": ("#e74c3c", "🔴 GELICIDIO (Ghiaccio Vitreo)"),
    "BLACK_ICE": ("#e67e22", "🟠 GHIACCIO NERO"),
    "FREEZING_FOG": ("#e67e22", "🟠 GALAVERNA (Nebbia Gelata)"),
    "EVAP_FREEZE": ("#e67e22", "🟠 RIGELO EVAPORATIVO"),
    "FROST": ("#e67e22", "🟠 BRINA DA IRRAGGIAMENTO"),
    "AIR_FREEZE_RISK": ("#e67e22", "🟠 RISCHIO GHIACCIO"),
    "DENSE_FOG": ("#7f8c8d", "🟡 NEBBIA FITTA (< 800m)"),
    "THAW_MUD": ("#f1c40f", "🟡 DISGELO GRAVEL (Fango)"),
    "EXTREME_COLD": ("#1f618d", "🔵 FREDDO ESTREMO (<= -10°C)"),
    "SEVERE_WINDCHILL": ("#2980b9", "🔵 FREDDO INTENSO (<= -5°C)"),
    "SNOW_MODERATE": ("#4834d4", "❄️ NEVE MODERATA/FORTE"),
    "SLEET": ("#0097a7", "🌨️ PIOGGIA MISTA A NEVE"),
    "SNOW_LIGHT": ("#686de0", "🌨️ NEVE DEBOLE"),
    "SNOW_GROUND": ("#5c6bc0", "🧊 NEVE AL SUOLO"),
    "RAIN_MODERATE": ("#2980b9", "🌧️ PIOGGIA MODERATA/FORTE"),
    "RAIN_LIGHT": ("#3498db", "💧 PIOGGIA DEBOLE"),
    "GRAVEL_MUD": ("#8e44ad", "💩 FANGO GRAVEL"),
    "WET_ROAD": ("#5bc0de", "💧 FONDO BAGNATO"),
    "COLD_DAMP": ("#5bc0de", "💧 FREDDO / UMIDO"),
    "SAFE": ("#2ecc71", "🟢 FONDO REGOLARE"),
}

MAP_LEGEND_LABELS = {
    "FREEZING_RAIN": "Gelicidio (ghiaccio vitreo)",
    "BLACK_ICE": "Ghiaccio nero",
    "FREEZING_FOG": "Galaverna (nebbia gelata)",
    "EVAP_FREEZE": "Rigelo evaporativo",
    "FROST": "Brina da irraggiamento",
    "AIR_FREEZE_RISK": "Rischio aria ghiacciata",
    "DENSE_FOG": "Nebbia fitta (< 800m)",
    "THAW_MUD": "Disgelo gravel (fango)",
    "EXTREME_COLD": "Freddo estremo (≤ -10°C)",
    "SEVERE_WINDCHILL": "Freddo intenso (≤ -5°C)",
    "SNOW_MODERATE": "Neve moderata/forte",
    "SLEET": "Pioggia mista a neve",
    "SNOW_LIGHT": "Neve debole",
    "SNOW_GROUND": "Neve al suolo",
    "RAIN_MODERATE": "Pioggia moderata/forte",
    "RAIN_LIGHT": "Pioggia debole",
    "GRAVEL_MUD": "Fango gravel",
    "WET_ROAD": "Fondo bagnato",
    "COLD_DAMP": "Freddo / umido",
    "SAFE": "Fondo regolare",
}
_missing_styles = VALID_ALERT_CODES - WINTER_MAP_STYLES.keys()
_missing_legend = VALID_ALERT_CODES - MAP_LEGEND_LABELS.keys()
assert not _missing_styles and not _missing_legend, (
    f"Codici non mappati: styles={_missing_styles}, legend={_missing_legend}"
)

GRAVEL_CAT_STYLES = {
    -1: ("#607d8b", "Asfalto / strada", "A", "Fondo pavimentato / stradale."),
    0: ("#0284c7", "Cat 0 · Fondo compatto", "B", "tracktype=grade1, fondo duro/lastricato."),
    1: ("#0d9488", "Cat 1 · Sterrato compatto", "B", "tracktype=grade2 o compacted, scorrevole."),
    2: ("#d97706", "Cat 2 · Gravel classico", "C", "tracktype=grade3, ghiaia/sterrato standard."),
    3: ("#dc2626", "Cat 3 · Sconnesso / pendente", "C", "tracktype=grade4, sentiero o sterrato ≥ 8%."),
    4: ("#9333ea", "Cat 4 · Tecnico / MTB", "D", "tracktype=grade5, rocce/fango/scala MTB ≥ 1."),
}

def _safe_float(val, default=0.0):
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _safe_int(val, default=0):
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return int(out) if math.isfinite(out) else default


def apply_wet_weather_override(
    winter_code,
    therm_level,
    therm_severity,
    therm_desc,
    map_color,
    map_condition,
    *,
    rain,
    wcode_val,
    w_road_val,
    soil,
    surface_pt,
    snowfall_cm=0.0,
    snow_depth_m=0.0,
    gravel_only_ice=False,
):
    rain_f = _safe_float(rain, 0.0)
    snow_cm = _safe_float(snowfall_cm, 0.0)
    snow_d_m = _safe_float(snow_depth_m, 0.0)
    wcode_i = _safe_int(wcode_val, 0)
    w_road_f = _safe_float(w_road_val, 0.0)
    soil_f = _safe_float(soil, 0.0)
    is_gravel = str(surface_pt).lower() in {"gravel", "unpaved", "dirt", "track"}

    depth_note = f" Neve al suolo (~{snow_d_m * 100:.0f} cm)." if snow_d_m >= 0.02 else ""
    co_label = CO_CONDITION_LABELS.get(winter_code)
    co_note = f" Presente anche {co_label}." if co_label else ""
    mud_note = (
        f" Terreno saturo su sterrato (Soil={soil_f:.3f})."
        if is_gravel and soil_f > 0.45
        else ""
    )

    # 1. Precipitazione congelante: promuove sempre a FREEZING_RAIN
    if wcode_i in FREEZING_PRECIP_CODES and winter_code != "FREEZING_RAIN":
        code = "FREEZING_RAIN"
        color, cond = WINTER_MAP_STYLES[code]
        return (
            code,
            "🔴 Gelicidio",
            5,
            f"Precipitazione congelante (WMO {wcode_i}, {rain_f:.1f} mm/h): rischio ghiaccio vitreo.{depth_note}",
            color,
            cond,
            False,
        )

    # 2. Neve attiva e pioggia mista a neve
    is_snow_mod = wcode_i in SNOW_MODERATE_CODES or snow_cm >= 0.5
    is_sleet = wcode_i in SLEET_CODES
    is_snow_light = (wcode_i in SNOW_LIGHT_CODES or snow_cm >= 0.1) and not is_snow_mod and not is_sleet

    if is_snow_mod or is_sleet or is_snow_light:
        snow_parts = [f"WMO {wcode_i}"] + ([f"{snow_cm:.1f} cm/h"] if snow_cm > 0 else [])
        snow_tag = ", ".join(snow_parts)

        if is_snow_mod:
            code, label, sev = "SNOW_MODERATE", "❄️ Neve", 4
            detail = f"Nevicata moderata/forte ({snow_tag})."
        elif is_sleet:
            sleet_parts = (
                [f"WMO {wcode_i}"]
                + ([f"{rain_f:.1f} mm/h"] if rain_f > 0 else [])
                + ([f"{snow_cm:.1f} cm/h"] if snow_cm > 0 else [])
            )
            code, label, sev = "SLEET", "🌨️ Pioggia e neve", 4
            detail = f"Precipitazione mista ({', '.join(sleet_parts)})."
        else:
            code, label, sev = "SNOW_LIGHT", "🌨️ Neve debole", 3
            detail = f"Nevischio o fiocchi sparsi ({snow_tag})."

        if winter_code in ICE_HAZARD_CODES:
            return (
                winter_code,
                therm_level,
                therm_severity,
                f"{therm_desc} {detail}{depth_note}",
                map_color,
                map_condition,
                gravel_only_ice,
            )

        if is_snow_mod or is_sleet or winter_code in SNOW_OVERRIDE_BASE:
            color, cond = WINTER_MAP_STYLES[code]
            return (
                code,
                label,
                sev,
                f"{detail} Aderenza compromessa e rischio ghiaccio sotto la neve.{depth_note}{co_note}",
                color,
                cond,
                False,
            )

        return (
            winter_code,
            therm_level,
            therm_severity,
            f"{therm_desc} {detail}{depth_note}",
            map_color,
            map_condition,
            gravel_only_ice,
        )

    # 3. Pioggia liquida, neve residua al suolo, fango gravel, fondo bagnato
    is_rain_mod = rain_f > 1.0 or wcode_i in RAIN_MODERATE_CODES
    has_active_rain = rain_f >= LIGHT_RAIN_MM_H or wcode_i in ALL_RAIN_CODES

    if is_rain_mod and winter_code in ({"SAFE", "COLD_DAMP"} | RAIN_PROMOTE_BASE):
        code = "RAIN_MODERATE"
        color, cond = WINTER_MAP_STYLES[code]
        return (
            code,
            "🔵 Pioggia",
            3,
            f"WMO {wcode_i}, {rain_f:.1f} mm/h, W_road={w_road_f:.2f}: fondo bagnato e scivoloso.{mud_note}{depth_note}{co_note}",
            color,
            cond,
            False,
        )

    if winter_code not in {"SAFE", "COLD_DAMP"}:
        extra_notes = ""
        if has_active_rain and winter_code != "FREEZING_RAIN":
            extra_notes += (
                f" Pioggia attiva (WMO {wcode_i}, {rain_f:.1f} mm/h)."
                if rain_f > 0
                else f" Pioggia attiva (WMO {wcode_i})."
            )
        if depth_note and winter_code != "THAW_MUD":
            extra_notes += depth_note

        if extra_notes:
            return (
                winter_code,
                therm_level,
                therm_severity,
                f"{therm_desc}{extra_notes}",
                map_color,
                map_condition,
                gravel_only_ice,
            )
        return (
            winter_code,
            therm_level,
            therm_severity,
            therm_desc,
            map_color,
            map_condition,
            gravel_only_ice,
        )

    if has_active_rain:
        code = "RAIN_LIGHT"
        color, cond = WINTER_MAP_STYLES[code]
        rain_sev = 3 if snow_d_m >= 0.02 else 2
        return (
            code,
            "🔵 Pioggia debole",
            rain_sev,
            f"WMO {wcode_i}, {rain_f:.1f} mm/h, W_road={w_road_f:.2f}: aderenza ridotta.{mud_note}{depth_note}",
            color,
            cond,
            False,
        )

    # 4. Neve residua al suolo (>= 2 cm) senza precipitazioni attive
    if snow_d_m >= 0.02:
        code = "SNOW_GROUND"
        color, cond = WINTER_MAP_STYLES[code]
        return (
            code,
            "🧊 Neve al suolo",
            3,
            f"Accumulo residuo (~{snow_d_m * 100:.0f} cm): tratti scivolosi o ghiacciati.",
            color,
            cond,
            False,
        )

    if is_gravel and soil_f > 0.45:
        code = "GRAVEL_MUD"
        color, cond = WINTER_MAP_STYLES[code]
        return (
            code,
            "🟡 Fango gravel",
            3,
            f"Terreno saturo su sterrato (Soil={soil_f:.3f}): rischio fango.",
            color,
            cond,
            False,
        )

    if w_road_f >= 0.30:
        code = "WET_ROAD"
        color, cond = WINTER_MAP_STYLES[code]
        return (
            code,
            "💧 Fondo bagnato",
            2,
            f"Bagnato residuo (W_road={w_road_f:.2f}): aderenza ridotta.",
            color,
            cond,
            False,
        )

    return (
        winter_code,
        therm_level,
        therm_severity,
        therm_desc,
        map_color,
        map_condition,
        gravel_only_ice,
    )

class RaceEngineerAnalyzer:
    def __init__(self, gpx_source):
        try:
            if isinstance(gpx_source, bytes):
                self.gpx = gpxpy.parse(gpx_source.decode("utf-8", errors="replace"))
            elif hasattr(gpx_source, "getvalue"):
                self.gpx = gpxpy.parse(gpx_source.getvalue().decode("utf-8", errors="replace"))
            elif isinstance(gpx_source, str) and ("<gpx" in gpx_source or "<?xml" in gpx_source):
                self.gpx = gpxpy.parse(gpx_source)
            else:
                with open(gpx_source, "r", encoding="utf-8", errors="replace") as f:
                    self.gpx = gpxpy.parse(f)
        except Exception as exc:
            raise ValueError("Il file caricato non è un GPX valido o risulta danneggiato.") from exc
        self.has_elevation = False
        self.elevation_source = "none"

        
        self.df = self._parse_gpx()
        self.gpx = None
        total_dist = self.df["dist_m"].sum() / 1000 if "dist_m" in self.df.columns else 0.0

        self.terrain_summary = {
            "total_km": total_dist,
            "gravel_km": 0.0,
            "pct_gravel": 0.0,
            "elev_gain_m": self._compute_elev_gain(),
            "zones": {"A": total_dist, "B": 0.0, "C": 0.0, "D": 0.0},
            "cat_km": {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
        }

        self.smart_water_stops = []
        self.other_pois = []
        self.all_water_nodes = []
        self.overpass_ok = False
        self.overpass_error = None
        self.overpass_partial = False
        self.overpass_from_cache = False
        self.water_error = None
        self.overpass_diagnostics = []

    @staticmethod
    def _smooth_ele_by_distance(ele_vals, cum_dist_m, half_window_m=50.0, passes=2):
        arr = np.asarray(ele_vals, dtype=float)
        d = np.asarray(cum_dist_m, dtype=float)
        if len(arr) < 2:
            return arr.copy()
        for _ in range(passes):
            prefix = np.concatenate([[0.0], np.cumsum(arr)])
            left = np.searchsorted(d, d - half_window_m, side="left")
            right = np.searchsorted(d, d + half_window_m, side="right")
            counts = np.maximum(right - left, 1)
            arr = (prefix[right] - prefix[left]) / counts
        return arr

    @staticmethod
    def _compute_slope_by_distance(ele_smooth, cum_dist_m, half_span_m=25.0):
        arr = np.asarray(ele_smooth, dtype=float)
        d = np.asarray(cum_dist_m, dtype=float)
        n = len(arr)
        if n < 2:
            return np.zeros(n, dtype=float)
        left = np.clip(np.searchsorted(d, d - half_span_m, side="right") - 1, 0, n - 1)
        right = np.clip(np.searchsorted(d, d + half_span_m, side="left"), 0, n - 1)
        dd = d[right] - d[left]
        de = arr[right] - arr[left]
        return np.divide(de, dd, out=np.zeros(n, dtype=float), where=dd > 0.0)

    def _compute_elev_gain(self, deadband_m=2.0):
        if "ele_smooth" not in self.df.columns or len(self.df) < 2:
            return 0
        vals = self.df["ele_smooth"].to_numpy(dtype=float)
        finite_vals = vals[np.isfinite(vals)]
        if len(finite_vals) < 2:
            return 0
        gain = 0.0
        anchor = float(finite_vals[0])
        for ef in finite_vals[1:]:
            if ef >= anchor + deadband_m:
                gain += ef - anchor
                anchor = float(ef)
            elif ef <= anchor - deadband_m:
                anchor = float(ef)
        return int(round(gain))

    def _parse_gpx(self):
        points = []
        for track in self.gpx.tracks:
            for segment in track.segments:
                for point in segment.points:
                    if point.latitude is None or point.longitude is None:
                        continue
                    points.append({
                        "lat": point.latitude,
                        "lon": point.longitude,
                        "ele": point.elevation if point.elevation is not None else np.nan,
                    })

        if not points:
            for route in self.gpx.routes:
                for point in route.points:
                    if point.latitude is None or point.longitude is None:
                        continue
                    points.append({
                        "lat": point.latitude,
                        "lon": point.longitude,
                        "ele": point.elevation if point.elevation is not None else np.nan,
                    })

        if len(points) < 2:
            raise ValueError("Il file GPX non contiene una traccia o rotta valida (servono almeno 2 punti).")

        df = pd.DataFrame(points)

        def haversine_vectorized(lat1, lon1, lat2, lon2):
            r = 6371000.0
            phi1, phi2 = np.radians(lat1), np.radians(lat2)
            dphi = np.radians(lat2 - lat1)
            dlambda = np.radians(lon2 - lon1)
            a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
            return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        dists = haversine_vectorized(
            df["lat"].values[:-1], df["lon"].values[:-1],
            df["lat"].values[1:], df["lon"].values[1:]
        )
        df["dist_m"] = np.concatenate([[0.0], dists])
        if float(df["dist_m"].sum()) <= 0.0:
            raise ValueError("Il file GPX ha lunghezza nulla (tutti i punti coincidono).")

        df["cum_dist_km"] = df["dist_m"].cumsum() / 1000.0

        cum_dist_m = df["cum_dist_km"].to_numpy(dtype=float) * 1000.0
        ele_raw = pd.to_numeric(df["ele"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(ele_raw)
        if valid.any():
            self.has_elevation = True
            self.elevation_source = "gpx"
            missing = ~valid
            if missing.any():
                ele_raw[missing] = np.interp(cum_dist_m[missing], cum_dist_m[valid], ele_raw[valid])
        else:
            self.has_elevation = False
            self.elevation_source = "none"
            ele_raw = np.zeros(len(ele_raw), dtype=float)
        df["ele"] = ele_raw
        df["ele_smooth"] = self._smooth_ele_by_distance(ele_raw, cum_dist_m, half_window_m=50.0, passes=2)
        df["gradient"] = self._compute_slope_by_distance(df["ele_smooth"].to_numpy(dtype=float), cum_dist_m, half_span_m=25.0) * 100.0

        df["is_gravel"] = False
        df["gravel_grade"] = -1
        return df

    def _determine_grade(self, tags):
        surface = tags.get("surface", "")
        tracktype = tags.get("tracktype", "")
        smoothness = tags.get("smoothness", "")
        highway = tags.get("highway", "")
        mtb_scale = tags.get("mtb:scale", "")

        if mtb_scale in ["1", "2", "3", "4", "5", "6"]:
            return 4
        if smoothness in ["horrible", "very_horrible", "impassable"]:
            return 4
        if smoothness in ["bad", "very_bad"]:
            return 3

        if tracktype == "grade1":
            return 0
        if tracktype == "grade2":
            return 1
        if tracktype == "grade3":
            return 2
        if tracktype == "grade4":
            return 3
        if tracktype == "grade5":
            return 4

        if highway == "path" and surface in ["earth", "dirt", "ground", "unpaved", ""]:
            return 3

        if surface in ["rock", "stones", "sand", "mud"]:
            return 4
        if surface == "cobblestone":
            return 3
        if surface in ["gravel", "pebblestone", "dirt", "earth", "ground", "unpaved", "fine_gravel"]:
            return 2
        if surface in ["compacted"]:
            return 1

        if highway == "path":
            return 3
        if highway in ["track", "bridleway"]:
            return 2
        return 2

    def _backfill_elevation_from_dem(self, max_samples=250, min_step_m=100.0, chunk_size=50):
        """Ricostruisce ele/ele_smooth/gradient tramite Open-Meteo /v1/elevation se mancano tag <ele>."""
        if self.has_elevation or self.df.empty:
            return False

        cum_m = self.df["cum_dist_km"].to_numpy(dtype=float) * 1000.0
        total_m = float(cum_m[-1])
        if total_m <= 0.0:
            return False

        step_m = max(min_step_m, total_m / max_samples)
        sample_dists = np.arange(0.0, total_m, step_m)
        if len(sample_dists) == 0 or (total_m - sample_dists[-1]) > 1.0:
            sample_dists = np.append(sample_dists, total_m)

        lats_s = np.interp(sample_dists, cum_m, self.df["lat"].to_numpy(dtype=float))
        lons_s = np.interp(sample_dists, cum_m, self.df["lon"].to_numpy(dtype=float))

        elevs_s = []
        url = "https://api.open-meteo.com/v1/elevation"
        for start in range(0, len(sample_dists), chunk_size):
            end = min(start + chunk_size, len(sample_dists))
            params = {
                "latitude": ",".join(f"{x:.5f}" for x in lats_s[start:end]),
                "longitude": ",".join(f"{x:.5f}" for x in lons_s[start:end]),
            }
            try:
                resp = requests.get(url, params=params, timeout=8)
                if resp.status_code != 200:
                    return False
                payload = resp.json()
                chunk_ele = payload.get("elevation") if isinstance(payload, dict) else None
                if not isinstance(chunk_ele, list) or len(chunk_ele) != (end - start):
                    return False
                elevs_s.extend(float(v) if v is not None else np.nan for v in chunk_ele)
            except (requests.RequestException, ValueError, TypeError):
                return False

        elevs_arr = np.asarray(elevs_s, dtype=float)
        valid = np.isfinite(elevs_arr)
        if not valid.any():
            return False
        if not valid.all():
            elevs_arr[~valid] = np.interp(sample_dists[~valid], sample_dists[valid], elevs_arr[valid])

        ele_full = np.interp(cum_m, sample_dists, elevs_arr)
        self.df["ele"] = ele_full
        self.df["ele_smooth"] = self._smooth_ele_by_distance(ele_full, cum_m, half_window_m=50.0, passes=2)
        self.df["gradient"] = (
            self._compute_slope_by_distance(self.df["ele_smooth"].to_numpy(dtype=float), cum_m, half_span_m=25.0)
            * 100.0
        )
        self.terrain_summary["elev_gain_m"] = self._compute_elev_gain()
        self.has_elevation = True
        self.elevation_source = "dem"
        return True
    @staticmethod
    def _build_around_clauses(
        lats,
        lons,
        cum_km,
        lat0_deg,
        lon0_deg,
        *,
        start_km=0.0,
        tol_m=15.0,
        max_clause_km=3.0,
        max_verts=35,
        radius_m=65,
    ):
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        cum_km = np.asarray(cum_km, dtype=float)
        if len(lats) == 0 or float(cum_km[-1]) < float(start_km):
            return []

        if start_km > 0.0:
            start_idx = max(0, int(np.searchsorted(cum_km, start_km, side="left")) - 1)
            lats = lats[start_idx:]
            lons = lons[start_idx:]
            cum_km = cum_km[start_idx:]
            if len(lats) == 0:
                return []

        m_per_lat = 111320.0
        m_per_lon = 111320.0 * math.cos(math.radians(lat0_deg))
        xs = (lons - lon0_deg) * m_per_lon
        ys = (lats - lat0_deg) * m_per_lat

        if len(lats) == 1:
         return [{
             "km_start": float(cum_km[0]),
             "km_end": float(cum_km[0]),
             "n_verts": 1,
             "around": f"(around:{int(radius_m)},{lats[0]:.5f},{lons[0]:.5f})",
         }]

        clauses = []
        start = 0
        n = len(lats)
        while start < n - 1:
            target_km = cum_km[start] + max_clause_km
            end = int(np.searchsorted(cum_km, target_km, side="right"))
            end = max(start + 1, min(end, n - 1))

            seg_xy = list(zip(xs[start : end + 1], ys[start : end + 1]))
            try:
                simp = LineString(seg_xy).simplify(tol_m, preserve_topology=False)
                coords = list(simp.coords) if hasattr(simp, "coords") else seg_xy
            except Exception:
                coords = seg_xy

            if len(coords) < 2:
                coords = [seg_xy[0], seg_xy[-1]]

            if len(coords) <= max_verts:
                slices = [coords]
            else:
                step = max(2, max_verts - 1)
                slices = [coords[k : k + max_verts] for k in range(0, len(coords) - 1, step)]
                if len(slices[-1]) < 2:
                    slices[-1] = coords[-2:]

            for ch in slices:
                ll_str = ",".join(
                    f"{lat0_deg + y / m_per_lat:.5f},{lon0_deg + x / m_per_lon:.5f}"
                    for x, y in ch
                )
                clauses.append({
                    "km_start": float(cum_km[start]),
                    "km_end": float(cum_km[end]),
                    "n_verts": len(ch),
                    "around": f"(around:{int(radius_m)},{ll_str})",
                })
            start = end

        return clauses

    @staticmethod
    def _group_clauses_by_km(clauses, target_batch_km, *, max_clauses=None, max_verts=None):
        if not clauses:
            return []
        batches = []
        cur = [clauses[0]]
        batch_start = clauses[0]["km_start"]
        cur_verts = int(clauses[0].get("n_verts", 0))
        for c in clauses[1:]:
            c_verts = int(c.get("n_verts", 0))
            over_km = (c["km_end"] - batch_start) > target_batch_km
            over_clauses = (max_clauses is not None) and (len(cur) >= max_clauses)
            over_verts = (max_verts is not None) and (cur_verts + c_verts > max_verts)
            if cur and (over_km or over_clauses or over_verts):
                batches.append(cur)
                cur = [c]
                batch_start = c["km_start"]
                cur_verts = c_verts
            else:
                cur.append(c)
                cur_verts += c_verts
        if cur:
            batches.append(cur)
        return batches

    @staticmethod
    def _build_road_query(batch_clauses, server_t):
        excl = (
            "^(motorway|motorway_link|trunk|trunk_link|steps|proposed|construction|"
            "abandoned|razed|disused|corridor|elevator|platform|bus_guideway|raceway|escape|virtual)$"
        )
        lines = [
            f'way["highway"]["highway"!~"{excl}"]{c["around"]};'
            for c in batch_clauses
        ]
        return (
            f"[out:json][timeout:{int(server_t)}];\n"
            "(\n  " + "\n  ".join(lines) + "\n)->.w;\n"
            "(\n"
            '  way.w["highway"~"^(primary|secondary|tertiary|residential|service|track|path|bridleway)$"];\n'
            '  way.w["surface"];\n'
            ");\n"
            "out tags geom qt;"
        )

    def _overpass_cache_key(self):
        n = len(self.df)
        sample_idx = np.linspace(0, n - 1, min(n, 250), dtype=int) if n > 0 else np.array([], dtype=int)
        lats = self.df["lat"].to_numpy(dtype=float)
        lons = self.df["lon"].to_numpy(dtype=float)
        pts = [
            [round(float(lats[i]), 4), round(float(lons[i]), 4)]
            for i in sample_idx
        ]
        total_km = round(float(self.df["cum_dist_km"].iloc[-1]), 1) if n > 0 else 0.0
        payload = [
            OVERPASS_CACHE_VERSION,
            int(OVERPASS_ROAD_AROUND_M),
            int(OVERPASS_WATER_AROUND_M),
            round(float(OVERPASS_ROAD_SIMPLIFY_TOL_M), 1),
            round(float(OVERPASS_WATER_SIMPLIFY_TOL_M), 1),
            float(WATER_SEARCH_INTERVAL_KM),
            total_km,
            pts,
        ]
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    @staticmethod
    def _prune_overpass_cache():
        if not OVERPASS_CACHE_DIR.exists():
            return 0
        now_s = time.time()
        ttl_s = OVERPASS_CACHE_TTL_DAYS * 86400
        removed = 0
        for p in OVERPASS_CACHE_DIR.iterdir():
            if not p.is_file():
                continue
            try:
                age_s = now_s - p.stat().st_mtime
                if (p.suffix == ".gz" and age_s > ttl_s) or (p.suffix == ".tmp" and age_s > 3600):
                    p.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                pass
        return removed

    @staticmethod
    def clear_overpass_cache():
        if not OVERPASS_CACHE_DIR.exists():
            return 0
        removed = 0
        for p in OVERPASS_CACHE_DIR.iterdir():
            if p.is_file() and p.suffix in (".gz", ".tmp"):
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed

    @staticmethod
    def _load_overpass_cache(cache_key):
        path = OVERPASS_CACHE_DIR / f"{cache_key}.json.gz"
        try:
            if not path.exists():
                return None
            if (time.time() - path.stat().st_mtime) > OVERPASS_CACHE_TTL_DAYS * 86400:
                path.unlink(missing_ok=True)
                return None
            with gzip.open(path, "rb") as f:
                data = json.loads(f.read())
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, EOFError, zlib.error):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    @classmethod
    def _save_overpass_cache(cls, cache_key, road_elements, water_elements, water_ok):
        tmp_path = None
        try:
            OVERPASS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path = OVERPASS_CACHE_DIR / f"{cache_key}.json.gz"
            payload = {
                "roads": road_elements,
                "water": water_elements,
                "water_ok": bool(water_ok),
            }
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            with tempfile.NamedTemporaryFile(dir=OVERPASS_CACHE_DIR, suffix=".tmp", delete=False) as tf:
                tmp_path = Path(tf.name)
                with gzip.GzipFile(fileobj=tf, mode="wb", compresslevel=5) as gz:
                    gz.write(raw)
            tmp_path.replace(path)
            tmp_path = None
            cls._prune_overpass_cache()
        except (OSError, TypeError, ValueError):
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def _short_host(url):
        return url.split("//", 1)[-1].split("/", 1)[0]

    @staticmethod
    def _chunk_cache_key(kind, batch_clauses):
        # Esclude [timeout:...] così server_t dinamico non cambia l'hash
        payload = [
            OVERPASS_CACHE_VERSION,
            kind,
            [c["around"] for c in batch_clauses],
        ]
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return f"chunk_{kind}_{hashlib.sha256(raw).hexdigest()[:24]}"

    @staticmethod
    def _chunk_cache_fresh(cache_key):
        path = OVERPASS_CACHE_DIR / f"{cache_key}.json.gz"
        try:
            return path.exists() and (time.time() - path.stat().st_mtime) <= OVERPASS_CACHE_TTL_DAYS * 86400
        except OSError:
            return False

    @staticmethod
    def _load_chunk_cache(cache_key):
        path = OVERPASS_CACHE_DIR / f"{cache_key}.json.gz"
        try:
            if not path.exists():
                return None
            if (time.time() - path.stat().st_mtime) > OVERPASS_CACHE_TTL_DAYS * 86400:
                path.unlink(missing_ok=True)
                return None
            with gzip.open(path, "rb") as f:
                data = json.loads(f.read())
            return data if isinstance(data, list) else None
        except (OSError, ValueError, EOFError, zlib.error):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    @staticmethod
    def _save_chunk_cache(cache_key, elements):
        tmp_path = None
        try:
            OVERPASS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path = OVERPASS_CACHE_DIR / f"{cache_key}.json.gz"
            raw = json.dumps(elements, separators=(",", ":")).encode("utf-8")
            with tempfile.NamedTemporaryFile(dir=OVERPASS_CACHE_DIR, suffix=".tmp", delete=False) as tf:
                tmp_path = Path(tf.name)
                with gzip.GzipFile(fileobj=tf, mode="wb", compresslevel=5) as gz:
                    gz.write(raw)
            tmp_path.replace(path)
            tmp_path = None
        except (OSError, TypeError, ValueError):
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def _summarize_overpass_errors(diagnostics, fallback_msg=None, *, prefix=None):
        rows = list(diagnostics or [])
        if prefix:
            rows = [d for d in rows if str(d.get("batch", "")).startswith(prefix)]
        failed = [d for d in rows if d.get("esito") not in ("ok", "cache_hit", "wait")]
        if not failed:
            return fallback_msg
        counts = {}
        for d in failed:
            tag = d.get("stato", "errore")
            counts[tag] = counts.get(tag, 0) + 1
        parts = [f"{k} (x{v})" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
        hints = []
        if any("429" in k for k in counts):
            hints.append("rate-limit server (attendi 1–2 min e riprova; i chunk riusciti restano in cache)")
        if any(k in ("HTTP 504", "HTTP 504_timeout", "ReadTimeout", "timeout_remark") for k in counts):
            hints.append("mirror lenti/appesi o query pesante (controlla nel CSV se un altro mirror risponde rapido prima di valutare bbox)")
        if any(k in ("HTTP 504_fast", "HTTP 502", "HTTP 503") for k in counts):
            hints.append("mirror saturi o temporaneamente non disponibili")
        if "HTTP 504_intermedio" in counts:
            hints.append("timeout gateway intermedio (nessuna bisection)")
        if any("out_of_memory" in k for k in counts):
            hints.append("memoria Overpass superata sul tratto")
        if any(k in ("HTTP 401", "HTTP 403", "HTTP 400") for k in counts):
            hints.append("richiesta rifiutata (controlla chiave API, User-Agent, IP condiviso o sintassi query)")
        if any(x in k for k in counts for x in ("Connect", "SSL", "ConnectionError")):
            hints.append("problemi di rete/connessione verso il server")
        if "budget_esaurito" in counts:
            hints.append("budget temporale esaurito")
        if "cooldown_skip_globale" in counts:
            hints.append("batch saltati per blocco globale cooldown")
        if "cooldown_attivo" in counts:
            hints.append("tutti i pool temporaneamente bloccati")
        if "tutti_mirror_falliti" in counts:
            hints.append("tutti i mirror tentati per il batch hanno fallito")
        if "saltato_strade_fallite" in counts:
            hints.append("fontanelle non interrogate (strade fallite 0/N)")
        hint_str = f" — probabile causa: {'; '.join(hints)}." if hints else "."
        return f"Errori rilevati: {', '.join(parts)}{hint_str}"

    @staticmethod
    def _build_water_query(batch_clauses, server_t):
        lines = [f'node["amenity"="drinking_water"]{c["around"]};' for c in batch_clauses]
        return (
            f"[out:json][timeout:{int(server_t)}];\n"
            "(\n  " + "\n  ".join(lines) + "\n);\n"
            "out body qt;"
        )
    
    def _fetch_overpass_elements(self, lat0_deg, lon0_deg, *, need_roads=True, need_water=True, use_cache=True):
        lats = self.df["lat"].to_numpy(dtype=float)
        lons = self.df["lon"].to_numpy(dtype=float)
        cum_km = self.df["cum_dist_km"].to_numpy(dtype=float)

        road_batches = (
            self._group_clauses_by_km(
                self._build_around_clauses(
                    lats, lons, cum_km, lat0_deg, lon0_deg,
                    start_km=0.0,
                    tol_m=OVERPASS_ROAD_SIMPLIFY_TOL_M,
                    max_clause_km=OVERPASS_ROAD_CLAUSE_MAX_KM,
                    max_verts=OVERPASS_ROAD_CLAUSE_MAX_VERTS,
                    radius_m=OVERPASS_ROAD_AROUND_M,
                ),
                OVERPASS_ROAD_BATCH_KM,
                max_clauses=OVERPASS_ROAD_MAX_BATCH_CLAUSES,
                max_verts=OVERPASS_ROAD_MAX_BATCH_VERTS,
            )
            if need_roads
            else []
        )

        water_start_km = max(0.0, WATER_SEARCH_INTERVAL_KM - 0.5)
        water_batches = (
            self._group_clauses_by_km(
                self._build_around_clauses(
                    lats, lons, cum_km, lat0_deg, lon0_deg,
                    start_km=water_start_km,
                    tol_m=OVERPASS_WATER_SIMPLIFY_TOL_M,
                    max_clause_km=OVERPASS_WATER_CLAUSE_MAX_KM,
                    max_verts=OVERPASS_WATER_CLAUSE_MAX_VERTS,
                    radius_m=OVERPASS_WATER_AROUND_M,
                ),
                OVERPASS_WATER_BATCH_KM,
                max_clauses=OVERPASS_WATER_MAX_BATCH_CLAUSES,
                max_verts=OVERPASS_WATER_MAX_BATCH_VERTS,
            )
            if need_water
            else []
        )

        headers = {
            "User-Agent": "WeatherCoreBikeApp/2.0 (personal-route-analyzer)",
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "Content-Type": "application/x-www-form-urlencoded",
        }

        ch_key = _get_overpass_ch_api_key()
        active_pools = _build_overpass_pools(ch_key)
        last_host_call_ts = getattr(self, "_overpass_host_ts", None)
        if last_host_call_ts is None:
            last_host_call_ts = {}
            self._overpass_host_ts = last_host_call_ts

        deadline = time.monotonic() + OVERPASS_TOTAL_BUDGET_S
        all_urls = [(p, u, urls) for p, urls in active_pools for u in urls]
        hard_cooldowns = {}      # per URL (intero pool solo su 429): 429, 502, 503, 504 (<12s), 4xx, rete
        timeout_cooldowns = {}   # per URL: 504 lungo (>=12s), ReadTimeout, timeout_remark (bypassabili su bisection)
        fail_streak = {}         # per URL: errori consecutivi (escluso 429) per backoff 20s -> 40s -> 80s -> 90s
        ok_count = {}            # per URL: HTTP 200 riusciti nella sessione
        last_ok_url = {}         # per pool: ultimo URL riuscito (sticky intra-pool)
        last_pool_idx = {"i": 0}
        pool_toggles = {}        # rotazione interna di fallback (usata finché non c'è un URL riuscito)
        cooldown_wait_rem = {"v": OVERPASS_MAX_COOLDOWN_WAIT_S}
        errors = []
        water_errors = []
        diagnostics = []
        stop_all_hard_cooldown = {"v": False}

        session = requests.Session()
        try:
            def _record_diag(label, url, stato, esito, elapsed_s=0.0, n_clauses=0, n_verts=0, q_bytes=0, detail=""):
                diagnostics.append({
                    "batch": label,
                    "mirror": self._short_host(url) if url else "-",
                    "stato": stato,
                    "esito": esito,
                    "durata_s": round(elapsed_s, 2),
                    "clausole": n_clauses,
                    "vertici": n_verts,
                    "bytes": q_bytes,
                    "dettaglio": detail[:180],
                })

            def _url_ready_at(url, ignore_timeout_cd):
                t_h = hard_cooldowns.get(url, 0.0)
                if ignore_timeout_cd:
                    return t_h
                return max(t_h, timeout_cooldowns.get(url, 0.0))

            def _bump_cooldown(url, base_s=OVERPASS_COOLDOWN_BASE_S):
                n = fail_streak.get(url, 0) + 1
                fail_streak[url] = n
                return min(OVERPASS_COOLDOWN_CAP_S, base_s * (2 ** min(n - 1, 3)))

            def _should_wait_for(url, wait_s):
                if (
                    ok_count.get(url, 0) == 0
                    and fail_streak.get(url, 0) >= 1
                    and wait_s > OVERPASS_UNPROVEN_WAIT_CAP_S
                ):
                    return False
                return True

            def _is_effectively_blocked(url, now, eff_cap):
                h_rem = hard_cooldowns.get(url, 0.0) - now
                if h_rem > eff_cap:
                    return True
                if (
                    ok_count.get(url, 0) == 0
                    and fail_streak.get(url, 0) >= 1
                    and h_rem > OVERPASS_UNPROVEN_WAIT_CAP_S
                ):
                    return True
                return False

            def _pick_url_for_pool(pool, urls, tried_urls, now, ignore_timeout_cd):
                pref = last_ok_url.get(pool)
                if (
                    pref in urls
                    and pref not in tried_urls
                    and _url_ready_at(pref, ignore_timeout_cd) <= now
                ):
                    return pref
                n_u = len(urls)
                start = pool_toggles.get(pool, 0) % n_u
                for offset in range(n_u):
                    idx = (start + offset) % n_u
                    u = urls[idx]
                    if u not in tried_urls and _url_ready_at(u, ignore_timeout_cd) <= now:
                        pool_toggles[pool] = (idx + 1) % n_u
                        return u
                return None

            def _query_once(query_builder, *, allow_empty, can_bisect, label, clauses, is_bisected=False):
                tried_urls = set()
                tried_pools = set()
                local_errs = []
                saw_size_or_timeout = False
                n_clauses = len(clauses)
                n_verts = sum(int(c.get("n_verts", 0)) for c in clauses)

                while len(tried_urls) < len(all_urls):
                    rem = deadline - time.monotonic()
                    if rem < OVERPASS_MIN_REMAINING_S:
                        msg = f"{label}: budget esaurito ({OVERPASS_TOTAL_BUDGET_S:.0f}s)"
                        local_errs.append(msg)
                        _record_diag(label, "", "budget_esaurito", "failed", 0.0, n_clauses, n_verts, 0, msg)
                        return None, "budget", local_errs

                    now = time.monotonic()
                    ordered = active_pools[last_pool_idx["i"]:] + active_pools[:last_pool_idx["i"]]

                    chosen = None
                    # 1) Pool non ancora provati, con almeno un mirror pronto
                    for p, urls in ordered:
                        if p in tried_pools:
                            continue
                        u = _pick_url_for_pool(p, urls, tried_urls, now, is_bisected)
                        if u is not None:
                            chosen = (p, u, urls)
                            break

                    # 2) Mirror fratelli pronti in pool già provati (es. overpass-api.de dopo 502 su lz4)
                    if chosen is None:
                        for p, urls in ordered:
                            u = _pick_url_for_pool(p, urls, tried_urls, now, is_bisected)
                            if u is not None:
                                chosen = (p, u, urls)
                                break

                    # 3) Nessun mirror pronto: attesa <= eff_cap, no attese lunghe su mirror mai riusciti
                    if chosen is None:
                        remaining = [
                            (p, u, urls, _url_ready_at(u, is_bisected))
                            for p, urls in ordered
                            for u in urls
                            if u not in tried_urls
                        ]
                        if not remaining:
                            break
                        eff_cap = min(OVERPASS_MAX_COOLDOWN_WAIT_S, cooldown_wait_rem["v"])
                        waitable = [
                            item for item in remaining
                            if max(0.0, item[3] - now) <= eff_cap
                            and _should_wait_for(item[1], max(0.0, item[3] - now))
                        ]
                        if not waitable:
                            all_blocked = all(_is_effectively_blocked(u2, now, eff_cap) for _, u2, _ in all_urls)
                            if not all_blocked and saw_size_or_timeout and can_bisect:
                                return None, "size_timeout", local_errs
                            min_wait = min(max(0.0, x[3] - now) for x in remaining)
                            msg = (
                                f"{label}: nessun mirror disponibile entro il limite "
                                f"(min {min_wait:.1f}s, attesa residua {eff_cap:.1f}s)"
                            )
                            local_errs.append(msg)
                            _record_diag(label, "", "cooldown_attivo", "failed", 0.0, n_clauses, n_verts, 0, msg)
                            if all_blocked:
                                stop_all_hard_cooldown["v"] = True
                            return None, "failed", local_errs
                        waitable.sort(key=lambda x: (
                            0 if ok_count.get(x[1], 0) > 0 else 1,
                            x[3],
                            1 if x[0] in tried_pools else 0,
                        ))
                        p, u, urls, ready_at = waitable[0]
                        wait_s = max(0.0, ready_at - now)
                        if wait_s > 0:
                            if (deadline - time.monotonic() - wait_s) < OVERPASS_MIN_REMAINING_S:
                                msg = f"{label}: budget esaurito durante attesa cooldown ({wait_s:.1f}s)"
                                local_errs.append(msg)
                                _record_diag(label, "", "budget_esaurito", "failed", 0.0, n_clauses, n_verts, 0, msg)
                                return None, "budget", local_errs
                            time.sleep(wait_s)
                            cooldown_wait_rem["v"] = max(0.0, cooldown_wait_rem["v"] - wait_s)
                            _record_diag(
                                label, u, "cooldown_wait", "wait", wait_s, n_clauses, n_verts, 0,
                                f"attesa cooldown; residuo={cooldown_wait_rem['v']:.1f}s"
                            )
                        pool_toggles[p] = (urls.index(u) + 1) % len(urls)
                        chosen = (p, u, urls)

                    pool, url, pool_urls = chosen
                    tried_urls.add(url)
                    tried_pools.add(pool)

                    if not _pace_overpass_ch(url, last_host_call_ts, deadline, OVERPASS_MIN_REMAINING_S):
                        msg = f"{label}: budget esaurito durante pacing overpass.ch"
                        local_errs.append(msg)
                        _record_diag(label, url, "budget_esaurito", "failed", 0.0, n_clauses, n_verts, 0, msg)
                        return None, "budget", local_errs

                    rem = deadline - time.monotonic()
                    attempt_cap = min(OVERPASS_CONNECT_TIMEOUT_S + OVERPASS_READ_TIMEOUT_S, rem)
                    connect_t = min(OVERPASS_CONNECT_TIMEOUT_S, max(2.0, attempt_cap * 0.20))
                    read_t = min(OVERPASS_READ_TIMEOUT_S, max(8.0, attempt_cap - connect_t))
                    server_t = max(5, min(OVERPASS_SERVER_TIMEOUT_S, int(read_t) - 7))
                    query = query_builder(server_t)
                    q_bytes = len(query.encode("utf-8"))
                    req_headers = {**headers, **_build_overpass_headers(url, ch_key)}
                    t0 = time.monotonic()

                    try:
                        resp = session.post(
                            url,
                            data={"data": query},
                            headers=req_headers,
                            timeout=(connect_t, read_t),
                        )
                        elapsed = time.monotonic() - t0
                    except requests.exceptions.ReadTimeout:
                        elapsed = time.monotonic() - t0
                        timeout_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                        saw_size_or_timeout = True
                        local_errs.append(f"{self._short_host(url)} ({label}, read={read_t:.0f}s): ReadTimeout")
                        _record_diag(label, url, "ReadTimeout", "retry", elapsed, n_clauses, n_verts, q_bytes, f"read_t={read_t:.0f}s")
                        continue
                    except requests.RequestException as exc:
                        elapsed = time.monotonic() - t0
                        hard_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                        ename = type(exc).__name__
                        local_errs.append(f"{self._short_host(url)} ({label}): {ename}: {exc}")
                        _record_diag(label, url, ename, "retry", elapsed, n_clauses, n_verts, q_bytes, str(exc))
                        continue

                    if resp.status_code == 429:
                        ra_raw = resp.headers.get("Retry-After", "")
                        try:
                            ra_s = max(15.0, min(120.0, float(ra_raw)))
                        except (TypeError, ValueError):
                            ra_s = 45.0
                        cd_until = time.monotonic() + ra_s
                        for u_pool in pool_urls:
                            hard_cooldowns[u_pool] = cd_until
                        tried_urls.update(pool_urls)
                        local_errs.append(f"{self._short_host(url)} ({label}): HTTP 429 (cooldown pool {ra_s:.0f}s)")
                        _record_diag(label, url, "HTTP 429", "retry", elapsed, n_clauses, n_verts, q_bytes, f"Retry-After={ra_s:.0f}s")
                        continue

                    if resp.status_code == 504:
                        if elapsed >= OVERPASS_504_TIMEOUT_S:
                            timeout_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                            saw_size_or_timeout = True
                            local_errs.append(
                                f"{self._short_host(url)} ({label}, {elapsed:.1f}s): HTTP 504 (timeout query)"
                            )
                            _record_diag(
                                label, url, "HTTP 504_timeout", "retry", elapsed, n_clauses, n_verts, q_bytes,
                                f"gateway timeout lungo (>={OVERPASS_504_TIMEOUT_S:.0f}s): candidato bisection"
                            )
                        elif elapsed < OVERPASS_504_FAST_S:
                            hard_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                            local_errs.append(
                                f"{self._short_host(url)} ({label}, {elapsed:.2f}s): HTTP 504 rapido (mirror saturo)"
                            )
                            _record_diag(
                                label, url, "HTTP 504_fast", "retry", elapsed, n_clauses, n_verts, q_bytes,
                                f"rifiuto gateway/saturo (<{OVERPASS_504_FAST_S:.0f}s): no bisection"
                            )
                        else:
                            hard_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                            local_errs.append(
                                f"{self._short_host(url)} ({label}, {elapsed:.1f}s): HTTP 504 intermedio (no bisection)"
                            )
                            _record_diag(
                                label, url, "HTTP 504_intermedio", "retry", elapsed, n_clauses, n_verts, q_bytes,
                                f"fascia intermedia ({OVERPASS_504_FAST_S:.0f}-{OVERPASS_504_TIMEOUT_S:.0f}s): no bisection"
                            )
                        continue

                    if resp.status_code in (502, 503):
                        hard_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                        local_errs.append(f"{self._short_host(url)} ({label}): HTTP {resp.status_code}")
                        _record_diag(label, url, f"HTTP {resp.status_code}", "retry", elapsed, n_clauses, n_verts, q_bytes, "")
                        continue

                    if url == OVERPASS_CH_URL and resp.status_code in (401, 403):
                        hard_cooldowns[url] = time.monotonic() + 3600.0
                        local_errs.append(
                            f"{self._short_host(url)} ({label}): HTTP {resp.status_code} (chiave API rifiutata, cooldown 1h)"
                        )
                        _record_diag(
                            label, url, f"HTTP {resp.status_code}", "retry",
                            elapsed, n_clauses, n_verts, q_bytes, "chiave API rifiutata"
                        )
                        continue

                    if resp.status_code != 200:
                        hard_cooldowns[url] = time.monotonic() + _bump_cooldown(url, base_s=15.0)
                        snippet = (resp.text or "")[:120].replace("\n", " ")
                        local_errs.append(f"{self._short_host(url)} ({label}): HTTP {resp.status_code} ({snippet})")
                        _record_diag(label, url, f"HTTP {resp.status_code}", "retry", elapsed, n_clauses, n_verts, q_bytes, snippet)
                        continue

                    try:
                        candidate = resp.json()
                    except ValueError:
                        snippet = (resp.text or "")[:120].replace("\n", " ")
                        local_errs.append(f"{self._short_host(url)} ({label}): JSON non valido ({snippet})")
                        _record_diag(label, url, "JSON_invalido", "retry", elapsed, n_clauses, n_verts, q_bytes, snippet)
                        continue

                    if not isinstance(candidate, dict):
                        local_errs.append(f"{self._short_host(url)} ({label}): JSON radice non dict")
                        _record_diag(label, url, "JSON_invalido", "retry", elapsed, n_clauses, n_verts, q_bytes, "radice non dict")
                        continue

                    remark = str(candidate.get("remark") or "").strip()
                    remark_l = remark.lower()
                    if "out of memory" in remark_l:
                        local_errs.append(f"{self._short_host(url)} ({label}): {remark}")
                        _record_diag(label, url, "out_of_memory", "bisect" if can_bisect else "retry", elapsed, n_clauses, n_verts, q_bytes, remark)
                        if can_bisect:
                            return None, "size_timeout", local_errs
                        continue
                    if "timed out" in remark_l or "timeout" in remark_l:
                        timeout_cooldowns[url] = time.monotonic() + _bump_cooldown(url)
                        saw_size_or_timeout = True
                        local_errs.append(f"{self._short_host(url)} ({label}): {remark}")
                        _record_diag(label, url, "timeout_remark", "retry", elapsed, n_clauses, n_verts, q_bytes, remark)
                        continue
                    if "error" in remark_l or "too busy" in remark_l:
                        hard_cooldowns[url] = time.monotonic() + _bump_cooldown(url, base_s=15.0)
                        local_errs.append(f"{self._short_host(url)} ({label}): {remark}")
                        _record_diag(label, url, "overpass_error", "retry", elapsed, n_clauses, n_verts, q_bytes, remark)
                        continue

                    elements = candidate.get("elements")
                    if not isinstance(elements, list):
                        local_errs.append(f"{self._short_host(url)} ({label}): campo elements assente")
                        _record_diag(label, url, "elements_assente", "retry", elapsed, n_clauses, n_verts, q_bytes, "")
                        continue
                    if not elements and not allow_empty:
                        local_errs.append(f"{self._short_host(url)} ({label}): nessun elemento restituito")
                        _record_diag(label, url, "vuoto", "retry", elapsed, n_clauses, n_verts, q_bytes, "0 elementi")
                        continue

                    fail_streak.pop(url, None)
                    ok_count[url] = ok_count.get(url, 0) + 1
                    hard_cooldowns.pop(url, None)
                    timeout_cooldowns.pop(url, None)
                    last_ok_url[pool] = url
                    for idx, (p_name, _) in enumerate(active_pools):
                        if p_name == pool:
                            last_pool_idx["i"] = idx
                            break

                    _record_diag(label, url, "HTTP 200", "ok", elapsed, n_clauses, n_verts, q_bytes, f"{len(elements)} elem")
                    if url != OVERPASS_CH_URL and OVERPASS_INTER_BATCH_SLEEP_S > 0:
                        time.sleep(OVERPASS_INTER_BATCH_SLEEP_S)
                    return elements, "ok", []

                now_end = time.monotonic()
                eff_cap_end = min(OVERPASS_MAX_COOLDOWN_WAIT_S, cooldown_wait_rem["v"])
                all_blocked = all(
                    _is_effectively_blocked(u2, now_end, eff_cap_end)
                    for _, u2, _ in all_urls
                )
                if not all_blocked and saw_size_or_timeout and can_bisect:
                    return None, "size_timeout", local_errs
                msg_fail = f"{label}: tutti i mirror tentati hanno fallito"
                if all_blocked:
                    msg_fail += " (stop globale attivato)"
                    stop_all_hard_cooldown["v"] = True
                local_errs.append(msg_fail)
                _record_diag(label, "", "tutti_mirror_falliti", "failed", 0.0, n_clauses, n_verts, 0, msg_fail)
                return None, "failed", local_errs

            def _fetch_batch_recursive(clauses, query_fn, *, kind, allow_empty, label, depth, max_depth, out_list, err_list):
                eff_allow_empty = allow_empty or (kind == "road" and depth > 0)
                c_key = self._chunk_cache_key(kind, clauses) if use_cache else None
                if c_key:
                    cached_chunk = self._load_chunk_cache(c_key)
                    if isinstance(cached_chunk, list) and (cached_chunk or eff_allow_empty):
                        out_list.extend(cached_chunk)
                        _record_diag(
                            label, "cache", "CACHE", "cache_hit", 0.0,
                            len(clauses), sum(int(c.get("n_verts", 0)) for c in clauses), 0,
                            f"{len(cached_chunk)} elem",
                        )
                        return True

                can_bisect = (len(clauses) >= 2) and (depth < max_depth)

                # Se almeno un sotto-batch figlio è già in cache, evita di riprovare il padre intero
                if use_cache and can_bisect:
                    mid = len(clauses) // 2
                    left_key = self._chunk_cache_key(kind, clauses[:mid])
                    right_key = self._chunk_cache_key(kind, clauses[mid:])
                    if self._chunk_cache_fresh(left_key) or self._chunk_cache_fresh(right_key):
                        ok_l = _fetch_batch_recursive(
                            clauses[:mid], query_fn, kind=kind, allow_empty=allow_empty,
                            label=f"{label}a", depth=depth + 1, max_depth=max_depth,
                            out_list=out_list, err_list=err_list,
                        )
                        ok_r = _fetch_batch_recursive(
                            clauses[mid:], query_fn, kind=kind, allow_empty=allow_empty,
                            label=f"{label}b", depth=depth + 1, max_depth=max_depth,
                            out_list=out_list, err_list=err_list,
                        )
                        return ok_l and ok_r

                elems, status, local_errs = _query_once(
                    lambda srv_t: query_fn(clauses, srv_t),
                    allow_empty=eff_allow_empty,
                    can_bisect=can_bisect,
                    label=label,
                    clauses=clauses,
                    is_bisected=(depth > 0),
                )
                if status == "ok":
                    if c_key:
                        self._save_chunk_cache(c_key, elems)
                    out_list.extend(elems)
                    return True
                if status == "size_timeout" and can_bisect and (deadline - time.monotonic()) >= OVERPASS_MIN_REMAINING_S:
                    mid = len(clauses) // 2
                    ok_l = _fetch_batch_recursive(
                        clauses[:mid], query_fn, kind=kind, allow_empty=allow_empty,
                        label=f"{label}a", depth=depth + 1, max_depth=max_depth,
                        out_list=out_list, err_list=err_list,
                    )
                    ok_r = _fetch_batch_recursive(
                        clauses[mid:], query_fn, kind=kind, allow_empty=allow_empty,
                        label=f"{label}b", depth=depth + 1, max_depth=max_depth,
                        out_list=out_list, err_list=err_list,
                    )
                    return ok_l and ok_r
                err_list.extend(local_errs)
                return False

            road_elements = []
            road_ok_batches = 0
            n_r = len(road_batches)
            for b_idx, batch in enumerate(road_batches, start=1):
                if stop_all_hard_cooldown["v"]:
                    rem_r = road_batches[b_idx - 1:]
                    span_r = f"road#{b_idx}" if len(rem_r) == 1 else f"road#{b_idx}-{n_r}"
                    r_msg = (
                        f"{span_r}: {len(rem_r)}/{n_r} batch stradali saltati "
                        f"(blocco globale cooldown attivo su tutti i mirror)"
                    )
                    errors.append(r_msg)
                    _record_diag(
                        span_r, "", "cooldown_skip_globale", "skipped", 0.0,
                        sum(len(b) for b in rem_r),
                        sum(int(c.get("n_verts", 0)) for b in rem_r for c in b),
                        0, r_msg,
                    )
                    break
                if _fetch_batch_recursive(
                    batch, self._build_road_query, kind="road", allow_empty=False,
                    label=f"road#{b_idx}", depth=0, max_depth=OVERPASS_ROAD_MAX_BISECT_DEPTH,
                    out_list=road_elements, err_list=errors,
                ):
                    road_ok_batches += 1

            # Se le strade sono fallite 0/N, non sprecare tempo/quota sulle fontane
            if road_batches and road_ok_batches == 0 and not road_elements:
                if water_batches:
                    n_w = len(water_batches)
                    span_w = "water#1" if n_w == 1 else f"water#1-{n_w}"
                    if stop_all_hard_cooldown["v"]:
                        w_state = "cooldown_skip_globale"
                        w_msg = (
                            f"{span_w}: ricerca fontanelle saltata "
                            f"(blocco globale cooldown attivo su tutti i mirror)"
                        )
                    else:
                        w_state = "saltato_strade_fallite"
                        w_msg = (
                            f"{span_w}: ricerca fontanelle saltata "
                            f"(batch stradali falliti 0/{len(road_batches)})"
                        )
                    water_errors.append(w_msg)
                    _record_diag(
                        span_w, "", w_state, "skipped", 0.0,
                        sum(len(b) for b in water_batches),
                        sum(int(c.get("n_verts", 0)) for b in water_batches for c in b),
                        0, w_msg,
                    )
                return {
                    "road_elements": [],
                    "water_elements": [],
                    "road_ok_batches": 0,
                    "road_total_batches": len(road_batches),
                    "water_ok": False,
                    "road_errors": errors,
                    "water_errors": water_errors,
                    "diagnostics": diagnostics,
                }

            water_elements = []
            water_ok = True
            if water_batches:
                water_ok_batches = 0
                n_w = len(water_batches)
                for b_idx, batch in enumerate(water_batches, start=1):
                    if stop_all_hard_cooldown["v"]:
                        rem_w = water_batches[b_idx - 1:]
                        span_w = f"water#{b_idx}" if len(rem_w) == 1 else f"water#{b_idx}-{n_w}"
                        w_msg = (
                            f"{span_w}: {len(rem_w)}/{n_w} batch fontanelle saltati "
                            f"(blocco globale cooldown attivo su tutti i mirror)"
                        )
                        water_errors.append(w_msg)
                        _record_diag(
                            span_w, "", "cooldown_skip_globale", "skipped", 0.0,
                            sum(len(b) for b in rem_w),
                            sum(int(c.get("n_verts", 0)) for b in rem_w for c in b),
                            0, w_msg,
                        )
                        break
                    if _fetch_batch_recursive(
                        batch, self._build_water_query, kind="water", allow_empty=True,
                        label=f"water#{b_idx}", depth=0, max_depth=1,
                        out_list=water_elements, err_list=water_errors,
                    ):
                        water_ok_batches += 1
                water_ok = (water_ok_batches == n_w)

            return {
                "road_elements": road_elements,
                "water_elements": water_elements,
                "road_ok_batches": road_ok_batches,
                "road_total_batches": len(road_batches),
                "water_ok": water_ok,
                "road_errors": errors,
                "water_errors": water_errors,
                "diagnostics": diagnostics,
            }
        finally:
            session.close()

    def analyze_data(self, use_cache=True):
        if self.df.empty:
            return

        # Se il GPX non ha tag <ele>, prova a ricostruire le quote dal DEM prima di analizzare il fondo
        if not self.has_elevation:
            self._backfill_elevation_from_dem()

        self.overpass_ok = False
        self.overpass_partial = False
        self.overpass_from_cache = False
        self.overpass_error = None
        self.water_error = None
        self.overpass_diagnostics = []
        self.all_water_nodes = []
        self.smart_water_stops = []

        lat0_deg = float(self.df["lat"].mean())
        lon0_deg = float(self.df["lon"].mean())
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0_deg))

        def to_xy_m(lat, lon):
            return ((lon - lon0_deg) * m_per_deg_lon, (lat - lat0_deg) * m_per_deg_lat)

        water_threshold_km = max(0.0, WATER_SEARCH_INTERVAL_KM - 0.5)
        total_km_track = float(self.df["cum_dist_km"].iloc[-1])
        cache_key = self._overpass_cache_key() if use_cache else None
        cached = self._load_overpass_cache(cache_key) if cache_key else None

        road_elements = []
        water_elements = []
        water_ok = False

        if cached and isinstance(cached.get("roads"), list) and cached["roads"]:
            road_elements = cached["roads"]
            water_elements = cached.get("water", []) if isinstance(cached.get("water"), list) else []
            water_ok = bool(cached.get("water_ok", False)) and isinstance(cached.get("water"), list)
            self.overpass_ok = True
            self.overpass_from_cache = True
            # Se in cache mancavano solo le fontanelle, ritenta solo quelle
            if not water_ok and total_km_track >= water_threshold_km:
                res_w = self._fetch_overpass_elements(lat0_deg, lon0_deg, need_roads=False, need_water=True, use_cache=use_cache)
                self.overpass_diagnostics = res_w.get("diagnostics", [])
                water_elements = res_w["water_elements"]
                water_ok = res_w["water_ok"]
                if res_w["water_errors"]:
                    tail_w = " | ".join(res_w["water_errors"][-3:])
                    summary_w = self._summarize_overpass_errors(self.overpass_diagnostics, prefix="water#")
                    self.water_error = f"{summary_w} | {tail_w}" if summary_w else tail_w
                if use_cache and water_ok:
                    self._save_overpass_cache(cache_key, road_elements, water_elements, True)
        else:
            res = self._fetch_overpass_elements(lat0_deg, lon0_deg, need_roads=True, need_water=True, use_cache=use_cache)
            self.overpass_diagnostics = res.get("diagnostics", [])
            road_elements = res["road_elements"]
            water_elements = res["water_elements"]
            water_ok = res["water_ok"]
            if res["water_errors"]:
                tail_w = " | ".join(res["water_errors"][-3:])
                summary_w = self._summarize_overpass_errors(self.overpass_diagnostics, prefix="water#")
                self.water_error = f"{summary_w} | {tail_w}" if summary_w else tail_w

            if (res["road_ok_batches"] == 0 and res["road_total_batches"] > 0 and not road_elements) or (
                res["road_total_batches"] > 0 and not road_elements
            ):
                base_msg = (
                    " | ".join(res["road_errors"][-6:])
                    if res["road_errors"]
                    else "Nessuna risposta valida da Overpass."
                )
                summary = self._summarize_overpass_errors(self.overpass_diagnostics, prefix="road#")
                self.overpass_error = f"{summary} | {base_msg}" if summary else base_msg
                return

            self.overpass_ok = True
            if res["road_ok_batches"] < res["road_total_batches"]:
                self.overpass_partial = True
                tail = " | ".join(res["road_errors"][-4:])
                summary = self._summarize_overpass_errors(self.overpass_diagnostics, prefix="road#")
                summary_part = f"{summary} | " if summary else ""
                self.overpass_error = (
                    f"Copertura parziale ({res['road_ok_batches']}/{res['road_total_batches']} batch): "
                    f"{summary_part}{tail}"
                )
            elif use_cache:
                dedup_roads = []
                cache_seen_w = set()
                for el in road_elements:
                    wid = el.get("id")
                    if wid is not None:
                        if wid in cache_seen_w:
                            continue
                        cache_seen_w.add(wid)
                    dedup_roads.append(el)
                dedup_water = []
                cache_seen_n = set()
                for el in water_elements:
                    nid = el.get("id")
                    if nid is not None:
                        if nid in cache_seen_n:
                            continue
                        cache_seen_n.add(nid)
                    dedup_water.append(el)
                self._save_overpass_cache(cache_key, dedup_roads, dedup_water, water_ok)

        paved_lines = []
        gravel_lines = []
        gravel_grades = []
        seen_way_ids = set()
        seen_water_ids = set()

        for el in road_elements:
            if el.get("type") != "way":
                continue
            wid = el.get("id")
            if wid is not None:
                if wid in seen_way_ids:
                    continue
                seen_way_ids.add(wid)

            tags = el.get("tags", {})
            geom = el.get("geometry")
            if not geom or len(geom) < 2:
                continue
            path_coords = [
                to_xy_m(pt["lat"], pt["lon"])
                for pt in geom
                if pt and pt.get("lat") is not None and pt.get("lon") is not None
            ]
            if len(path_coords) < 2:
                continue

            line_geom = LineString(path_coords)
            surface = tags.get("surface", "unknown")
            highway = tags.get("highway", "unknown")

            is_explicitly_paved = surface in PAVED_SURFACES
            is_major_road = highway in ["primary", "secondary", "tertiary", "residential", "service"]
            is_explicitly_gravel = surface in [
                "gravel", "fine_gravel", "dirt", "earth", "ground",
                "unpaved", "compacted", "sand", "rock", "stones", "mud"
            ]
            is_offroad_way = highway in ["track", "path", "bridleway"]

            if is_explicitly_paved:
                paved_lines.append(line_geom)
            elif is_explicitly_gravel or is_offroad_way:
                gravel_lines.append(line_geom)
                gravel_grades.append(self._determine_grade(tags))
            elif is_major_road:
                paved_lines.append(line_geom)

        for el in water_elements:
            if el.get("type") != "node":
                continue
            tags = el.get("tags", {})
            if tags.get("amenity") != "drinking_water":
                continue
            nid = el.get("id")
            if nid is not None and nid in seen_water_ids:
                continue
            lat, lon = el.get("lat"), el.get("lon")
            if lat is not None and lon is not None:
                self.all_water_nodes.append([lat, lon])
                if nid is not None:
                    seen_water_ids.add(nid)

        paved_tree = STRtree(paved_lines) if paved_lines else None
        gravel_tree = STRtree(gravel_lines) if gravel_lines else None

        results_is_gravel = []
        results_gravel_grade = []

        max_dist_gravel = 30.0
        max_dist_paved = 20.0
        road_bias = 0.8

        for _, row in self.df.iterrows():
            p = Point(to_xy_m(row["lat"], row["lon"]))

            d_paved = 9999.0
            if paved_tree:
                idx_p = paved_tree.nearest(p)
                d_paved = paved_lines[idx_p].distance(p)

            d_gravel = 9999.0
            grade_val = -1
            if gravel_tree:
                idx_g = gravel_tree.nearest(p)
                d_gravel = gravel_lines[idx_g].distance(p)
                grade_val = gravel_grades[idx_g]

            is_g = False
            if d_paved > max_dist_paved and d_gravel > max_dist_gravel:
                is_g = False
            elif d_paved < max_dist_paved:
                is_g = d_gravel < (d_paved * road_bias)
            elif d_gravel < max_dist_gravel:
                is_g = True

            results_is_gravel.append(is_g)
            results_gravel_grade.append(grade_val if is_g else -1)

        self.df["is_gravel"] = results_is_gravel
        self.df["gravel_grade"] = results_gravel_grade

        rolling_g = self.df["is_gravel"].astype(int).rolling(window=5, center=True, min_periods=1).mean()
        self.df["is_gravel"] = rolling_g > 0.5

        grade_series = self.df["gravel_grade"].astype(float).where(self.df["gravel_grade"] >= 0, np.nan)
        grade_series = grade_series.ffill().bfill().fillna(2.0)
        self.df["gravel_grade"] = np.where(self.df["is_gravel"], grade_series.astype(int), -1)

        erosione_mask = self.df["is_gravel"] & (self.df["gradient"].abs() >= 8.0)
        self.df.loc[erosione_mask, "gravel_grade"] = np.maximum(self.df.loc[erosione_mask, "gravel_grade"], 3)

        total_dist = self.df["dist_m"].sum() / 1000.0
        gravel_dist = self.df[self.df["is_gravel"]]["dist_m"].sum() / 1000.0
        road_dist = total_dist - gravel_dist

        cat_km = {}
        for g in range(5):
            cat_km[g] = self.df[(self.df["is_gravel"]) & (self.df["gravel_grade"] == g)]["dist_m"].sum() / 1000.0

        km_zones = {
            "A": road_dist,
            "B": cat_km[0] + cat_km[1],
            "C": cat_km[2] + cat_km[3],
            "D": cat_km[4],
        }

        self.terrain_summary = {
            "total_km": total_dist,
            "gravel_km": gravel_dist,
            "pct_gravel": (gravel_dist / total_dist) * 100.0 if total_dist > 0 else 0.0,
            "elev_gain_m": self._compute_elev_gain(),
            "zones": km_zones,
            "cat_km": cat_km,
        }

        if self.all_water_nodes:
            water_coords_m = np.array([to_xy_m(lat, lon) for lat, lon in self.all_water_nodes], dtype=np.float64)
            water_tree = cKDTree(water_coords_m)
            next_search_km = WATER_SEARCH_INTERVAL_KM
            for _, row in self.df.iterrows():
                current_km = row["cum_dist_km"]
                if current_km < next_search_km:
                    continue
                px, py = to_xy_m(row["lat"], row["lon"])
                dist, idx = water_tree.query([px, py], distance_upper_bound=WATER_SEARCH_RADIUS_M)
                if np.isfinite(dist) and dist <= WATER_SEARCH_RADIUS_M and idx < len(self.all_water_nodes):
                    found_water = self.all_water_nodes[int(idx)]
                    self.smart_water_stops.append({
                        "lat": found_water[0],
                        "lon": found_water[1],
                        "km_ref": round(current_km, 1),
                        "dist_m": int(round(float(dist))),
                    })
                    next_search_km = current_km + WATER_SEARCH_INTERVAL_KM


class RaceEngineerCalculator:
    def __init__(self, terrain_summary, l_min=1.0, delta_p_max=0.08, gamma=3.0):
        self.stats = terrain_summary
        self.l_min = l_min
        self.delta_p_max = delta_p_max
        self.gamma = gamma
        self.recommendation = {}

    def calculate(self):
        s = self.stats
        z = s["zones"]
        total_dist = s["total_km"]
        if total_dist == 0:
            return

        active_zones = [zone for zone in ["D", "C", "B", "A"] if z.get(zone, 0.0) > 0]

        if not active_zones:
            worst_zone = "A"
            km_worst = 0.0
            p_worst = ZONE_PRESSURES["A"]
            p_sup = ZONE_PRESSURES["A"]
        else:
            worst_zone = active_zones[0]
            km_worst = z.get(worst_zone, 0.0)
            p_worst = ZONE_PRESSURES[worst_zone]
            p_sup = ZONE_PRESSURES[active_zones[1]] if len(active_zones) > 1 else p_worst

        if km_worst >= self.l_min or worst_zone == "A":
            p_base = p_worst
        else:
            p_base = p_sup - (p_sup - p_worst) * (km_worst / self.l_min)

        km_smooth = z.get("A", 0.0) + z.get("B", 0.0)
        r_smooth = km_smooth / total_dist
        delta_p = self.delta_p_max * (r_smooth ** self.gamma)

        p_front_raw = p_base + delta_p
        p_front_final = min(REF_ROAD_PRESSURE_BAR, max(MIN_ABSOLUTE_PRESSURE_BAR, p_front_raw))
        p_front_out = round(p_front_final, 2)
        p_rear_out = round(p_front_out + REAR_PRESSURE_OFFSET_BAR, 2)

        delta_terrain_bar = round(p_front_out - REF_ROAD_PRESSURE_BAR, 2) + 0.0
        delta_terrain_pct = round((delta_terrain_bar / REF_ROAD_PRESSURE_BAR) * 100.0, 1) + 0.0

        self.recommendation = {
            "front": p_front_out,
            "rear": p_rear_out,
            "front_raw": round(p_front_raw, 3),  # facoltativo, utile per debug/log
            "delta_terrain_bar": delta_terrain_bar,
            "delta_terrain_pct": delta_terrain_pct,
            "r_smooth": round(r_smooth * 100, 1),
            "worst_zone": worst_zone,
            "zones": z,
        }


class WeatherCorePro:
    def __init__(self, parent_analyzer, pressure_data):
        self.parent = parent_analyzer
        self.df = parent_analyzer.df.copy()
        self.base_pressure = pressure_data
        self.weather_checkpoints = []
        self.missing_temp_checkpoints = []
        self.avg_ride_temp = 15.0
        self.ride_datetime = None
        self.pump_temp_c = 20.0
        self.avg_speed_kmh = 20.0
        self.winter_engine = WinterPhysicsEngine()
        self.current_step_km = 15.0
        ele_col = "ele_smooth" if "ele_smooth" in self.df.columns else "ele"
        self.pump_elevation_m = float(self.df.iloc[0][ele_col]) if (ele_col in self.df.columns and len(self.df) > 0) else 0.0

    def setup_parameters(self, date_str, time_str, pump_temp, avg_speed_kmh=20.0):
        datetime_str = f"{date_str} {time_str}"
        try:
            self.ride_datetime = datetime.strptime(datetime_str, "%Y-%m-%d %H:%M")
        except ValueError:
            self.ride_datetime = datetime.strptime(f"{date_str} 09:00", "%Y-%m-%d %H:%M")

        self.pump_temp_c = float(pump_temp)
        self.avg_speed_kmh = float(avg_speed_kmh)

    def _safe_get(self, val):
        if val is None:
            return 0.0
        try:
            if pd.isna(val):
                return 0.0
        except Exception:
            pass
        return float(val)

    def _fetch_var_base(self, row, base_var, used_models=None, default=0.0):
        priority_chain = [
            ("_italia_meteo_arpae_icon_2i", "ICON-2I"),
            ("_icon_d2", "ICON-D2"),
            ("_best_match", "BestMatch"),
            ("", "Base"),
        ]
        for suffix, label in priority_chain:
            val = row.get(f"{base_var}{suffix}")
            if val is None:
                continue
            try:
                if pd.isna(val):
                    continue
                fval = float(val)
                if not math.isfinite(fval):
                    continue
            except (TypeError, ValueError):
                continue
            if used_models is not None:
                used_models.add(label)
            return fval
        return default

    def _fetch_temp_c(self, row, used_models=None):
        """Recupera temperature_2m restituendo None se assente su tutti i modelli (evita falsi 0.0°C)."""
        return self._fetch_var_base(row, "temperature_2m", used_models, default=None)

    def _fetch_strict_conv(self, row, base_var):
        priority_chain = [
            ("_italia_meteo_arpae_icon_2i", "ICON-2I"),
            ("_icon_d2", "ICON-D2"),
            ("_meteoswiss_icon_ch1", "ICON-CH1"),
        ]
        for suffix, label in priority_chain:
            val = row.get(f"{base_var}{suffix}")
            if pd.notna(val) and val is not None:
                return float(val), label
        return 0.0, "Assente"

    def _get_atm_pressure_bar(self, altitude_m):
        return 1.01325 * (1.0 - 2.25577e-5 * altitude_m) ** 5.25588

    def _estimate_internal_tire_temp(self, temp_aria, solar_rad, soil_moisture):
        eff_soil = soil_moisture if soil_moisture > 0 else 0.15
        delta_hysteresis = 1.5 + (2.0 * eff_soil)
        delta_solar = (solar_rad / 1000.0) * 3.5
        return temp_aria + delta_hysteresis + delta_solar

    def _get_lens_recommendation(self, is_day, uv, clouds):
        if is_day == 0:
            return "Cat 0 (Trasparente)", "🌙 NOTTE: Protezione fisica."
        if uv >= 5:
            return "Cat 3 (Scura)", "☀️ UV ALTO: Protezione forte."
        if clouds > 80:
            return "Cat 1 (Arancio/Gialla)", "☁️ FLAT LIGHT: Contrasto necessario."
        elif clouds < 30:
            if uv >= 2:
                return "Cat 3 (Scura)", "🕶️ RIVERBERO: Luce diretta fastidiosa."
            else:
                return "Cat 2 (Viola/Rame)", "🔆 SOLE INVERNALE: Luce bassa/tagliente."
        else:
            return "Cat 2 (Viola/Marrone)", "⛅ VARIABILE: Lente all-round."

    def _calculate_apparent_temp(self, temp, hum, wind_kmh, bike_speed_kmh):
        effective_wind_kmh = max(bike_speed_kmh, wind_kmh)
        ws_ms = effective_wind_kmh / 3.6
        e = (hum / 100.0) * 6.105 * math.exp((17.27 * temp) / (237.7 + temp))
        at = temp + 0.33 * e - 0.70 * ws_ms - 4.00
        if temp > 36.0:
            at = temp + 0.33 * e + (0.2 * ws_ms) - 4.00
        return round(at, 1)

    def _get_thermal_alarm(self, temp, apparent_temp, wind, solar_rad):
        effective_wind = max(wind, self.avg_speed_kmh)
        if apparent_temp > 40.0 or (temp >= 36.0 and effective_wind > 20.0):
            return "🔴 ROSSO (Estremo)", 5, f"Percepita: {apparent_temp}°C. Rischio alto di colpo di calore."
        elif apparent_temp > 34.0 or (solar_rad > 850 and temp > 30.0):
            return "🟠 ARANCIONE (Pericolo)", 4, f"Percepita: {apparent_temp}°C. Sudorazione profusa > assorbimento gastrico."
        elif 28.0 <= apparent_temp <= 34.0:
            return "🟡 GIALLO (Attenzione)", 3, f"Percepita: {apparent_temp}°C. Incremento FC. Bere almeno 600-800 ml/h."
        elif apparent_temp < 8.0 and effective_wind > 25.0:
            return "🔵 BLU (Freddo)", 2, f"Percepita: {apparent_temp}°C. Dispersione termica elevata."
        else:
            return "🟢 VERDE (Standard)", 1, f"Percepita: {apparent_temp}°C. Finestra omeostatica ottimale."

    def _get_convective_risk(self, cape, cin, temp):
        if cape >= 1500:
            if cin >= 200:
                if temp >= 28.5:
                    return "🔴 PERICOLO ESTREMO (INNESCO)", 5, f"MLCAPE: {cape} J/kg | CIN: {cin} J/kg. Accensione supercelle."
                else:
                    return "🟡 BOMBA A OROLOGERIA (INIBITA)", 3, f"MLCAPE: {cape} J/kg | CIN: {cin} J/kg. Convezione bloccata."
            else:
                return "🟠 ALLERTA TEMPORALI SEVERI", 4, f"MLCAPE: {cape} J/kg | CIN: {cin} J/kg. Rischio grandine e downburst."
        elif 400 <= cape < 1500:
            if cin >= 100:
                return "🟢 STABILE (INIBITO)", 1, f"MLCAPE: {cape} J/kg | CIN: {cin} J/kg. Instabilità moderata inibita."
            else:
                return "🟡 RISCHIO ISOLATO", 3, f"MLCAPE: {cape} J/kg | CIN: {cin} J/kg. Possibili cumuli diurni."
        else:
            return "🟢 STABILE / SICURO", 1, f"MLCAPE: {cape} J/kg | CIN: {cin} J/kg. Assenza di energia convettiva severa."

    @staticmethod
    def _calculate_bearing(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1
        x = math.sin(dlon) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - (math.sin(lat1) * math.cos(lat2) * math.cos(dlon))
        return (math.degrees(math.atan2(x, y)) + 360) % 360

    def _get_smart_checkpoints(self):
        idxs = {0, len(self.df) - 1}
        ele_col = "ele_smooth" if "ele_smooth" in self.df.columns else "ele"
        if ele_col in self.df.columns:
            idxs.add(self.df[ele_col].idxmin())
            idxs.add(self.df[ele_col].idxmax())

        total_dist_km = self.df["cum_dist_km"].iloc[-1] if len(self.df) > 0 else 0
        step_reale = max(2.5, min(total_dist_km / 10.0, 15.0))
        self.current_step_km = step_reale

        delta_dist_km = self.df["delta_dist_km"] if "delta_dist_km" in self.df.columns else self.df["cum_dist_km"].diff().fillna(0)
        delta_ele_m = self.df["delta_ele_m"] if "delta_ele_m" in self.df.columns else pd.Series(0, index=self.df.index)

        peso_orografico_km = (np.abs(delta_ele_m) * 10.0) / 1000.0
        self.df["cum_dist_eq_km"] = (delta_dist_km + peso_orografico_km).cumsum()

        last_eq_km = self.df.iloc[0]["cum_dist_eq_km"]
        last_time = self.df.iloc[0]["estimated_time"]

        for i in range(1, len(self.df)):
            curr_row = self.df.iloc[i]
            if (curr_row["cum_dist_eq_km"] - last_eq_km) >= step_reale or (curr_row["estimated_time"] - last_time).total_seconds() >= 3600:
                idxs.add(i)
                last_eq_km = curr_row["cum_dist_eq_km"]
                last_time = curr_row["estimated_time"]

        raw_kms = sorted([self.df.iloc[i]["cum_dist_km"] for i in idxs])
        final_kms = []
        if raw_kms:
            final_kms.append(raw_kms[0])
            for k in raw_kms[1:]:
                if (k - final_kms[-1]) >= 1.0:
                    final_kms.append(k)
            if raw_kms[-1] not in final_kms:
                if (raw_kms[-1] - final_kms[-1]) < 1.0:
                    final_kms[-1] = raw_kms[-1]
                else:
                    final_kms.append(raw_kms[-1])
        return final_kms

    def analyze_4d_weather(self):
        ele_col = "ele_smooth" if "ele_smooth" in self.df.columns else "ele"
        self.df["delta_dist_km"] = self.df["cum_dist_km"].diff().fillna(0)
        self.df["delta_ele_m"] = self.df[ele_col].diff().fillna(0) if ele_col in self.df.columns else 0.0
        if "gradient" in self.df.columns:
            self.df["slope"] = pd.to_numeric(self.df["gradient"], errors="coerce").fillna(0.0) / 100.0
        else:
            delta_dist_m = self.df["delta_dist_km"] * 1000.0
            self.df["slope"] = np.where(delta_dist_m > 0, self.df["delta_ele_m"] / delta_dist_m, 0.0)

        v_flat = self.avg_speed_kmh
        v_min = 5.0
        v_max = max(35.0, v_flat * 1.65)
        pause_factor = 1.15
        slope_vals = self.df["slope"].values
        self.df["instant_speed_kmh"] = np.where(
            slope_vals >= 0,
            np.maximum(v_min, v_flat / (1.0 + 18.0 * slope_vals + 50.0 * (slope_vals ** 2))),
            np.minimum(v_max, v_flat + 180.0 * np.abs(slope_vals)),
        )

        self.df["delta_time_hours"] = np.where(
            self.df["instant_speed_kmh"] > 0,
            (self.df["delta_dist_km"] / self.df["instant_speed_kmh"]) * pause_factor,
            0.0,
        )
        self.df["cum_time_hours"] = self.df["delta_time_hours"].cumsum()
        self.df["estimated_time"] = self.df["cum_time_hours"].apply(lambda x: self.ride_datetime + timedelta(hours=x))

        checkpoints_raw = self._get_smart_checkpoints()
        checkpoints = []
        seen_cells = {}
        step_griglia = 0.02

        for km in checkpoints_raw:
            idx = (self.df["cum_dist_km"] - km).abs().argsort()[:1].values[0]
            row = self.df.iloc[idx]
            cell_id = f"{np.round(row['lat'] / step_griglia) * step_griglia:.2f}_{np.round(row['lon'] / step_griglia) * step_griglia:.2f}"
            current_time = row["estimated_time"]
            if cell_id not in seen_cells or (current_time - seen_cells[cell_id]).total_seconds() >= 3600:
                seen_cells[cell_id] = current_time
                checkpoints.append(km)

        if checkpoints_raw and checkpoints[-1] != checkpoints_raw[-1]:
            checkpoints.append(checkpoints_raw[-1])

        self.weather_checkpoints = []
        self.missing_temp_checkpoints = []
        temps = []
        lats, lons, target_datetimes, elevations_gpx, checkpoint_kms, checkpoint_indices = [], [], [], [], [], []
        checkpoint_surfaces, checkpoint_bearings, checkpoint_has_gravel = [], [], []

        for c_i, km in enumerate(checkpoints):
            idx = (self.df["cum_dist_km"] - km).abs().argsort()[:1].values[0]
            row = self.df.iloc[idx]
            lats.append(round(row["lat"], 4))
            lons.append(round(row["lon"], 4))
            target_datetimes.append(row["estimated_time"])
            elevations_gpx.append(row[ele_col] if ele_col in self.df.columns else 0.0)
            checkpoint_kms.append(km)
            checkpoint_indices.append(int(idx))

            is_gravel_pt = bool(row["is_gravel"]) if "is_gravel" in self.df.columns else False
            checkpoint_surfaces.append("gravel" if is_gravel_pt else "asphalt")

            km_next = checkpoints[c_i + 1] if c_i + 1 < len(checkpoints) else self.df["cum_dist_km"].iloc[-1]
            sector_df = self.df[(self.df["cum_dist_km"] >= km) & (self.df["cum_dist_km"] <= km_next)]
            sector_has_gravel = bool(sector_df["is_gravel"].any()) if "is_gravel" in sector_df.columns else False
            checkpoint_has_gravel.append(sector_has_gravel)

            if idx < len(self.df) - 1:
                idx_next = min(idx + 3, len(self.df) - 1)
                b_deg = self._calculate_bearing(row["lat"], row["lon"], self.df.iloc[idx_next]["lat"], self.df.iloc[idx_next]["lon"])
            elif idx > 0:
                b_deg = self._calculate_bearing(self.df.iloc[idx - 1]["lat"], self.df.iloc[idx - 1]["lon"], row["lat"], row["lon"])
            else:
                b_deg = np.nan
            checkpoint_bearings.append(b_deg)

        min_date = (min(target_datetimes) - timedelta(days=1)).strftime("%Y-%m-%d")
        max_target_rounded = (pd.Timestamp(max(target_datetimes)) + pd.Timedelta(minutes=30)).floor("h")
        max_date = max_target_rounded.strftime("%Y-%m-%d")
        lats_str, lons_str = ",".join(map(str, lats)), ",".join(map(str, lons))
        url = "https://api.open-meteo.com/v1/forecast"

        params_base = {
            "latitude": lats_str,
            "longitude": lons_str,
            "hourly": [
                "temperature_2m", "apparent_temperature", "precipitation", "rain",
                "snowfall", "snow_depth", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
                "soil_temperature_0cm", "soil_temperature_6cm",
                "soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm",
                "dew_point_2m", "wet_bulb_temperature_2m", "relative_humidity_2m",
                "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
                "uv_index", "is_day", "shortwave_radiation", "direct_radiation", "diffuse_radiation",
                "visibility", "weather_code", "evapotranspiration", "vapour_pressure_deficit"
            ],
            "models": "italia_meteo_arpae_icon_2i,icon_d2,best_match",
            "cell_selection": "land",
            "start_date": min_date,
            "end_date": max_date,
            "timezone": "Europe/Rome",
        }

        r_base = requests.get(url, params=params_base, timeout=25)
        r_base.raise_for_status()
        data_list_base = r_base.json() if isinstance(r_base.json(), list) else [r_base.json()]

        max_forecast_temp = -99.0
        for item in data_list_base:
            for k, vals in item.get("hourly", {}).items():
                if k.startswith("temperature_2m") and vals:
                    valid_v = [v for v in vals if v is not None]
                    if valid_v:
                        max_forecast_temp = max(max_forecast_temp, max(valid_v))

        data_list_conv = []
        if max_forecast_temp >= 16.0:
            params_conv = {
                "latitude": lats_str,
                "longitude": lons_str,
                "hourly": ["cape", "convective_inhibition", "lifted_index"],
                "models": "italia_meteo_arpae_icon_2i,icon_d2,meteoswiss_icon_ch1",
                "start_date": min_date,
                "end_date": max_date,
                "timezone": "Europe/Rome",
            }
            r_conv = requests.get(url, params=params_conv, timeout=25)
            if r_conv.status_code == 200:
                data_list_conv = r_conv.json() if isinstance(r_conv.json(), list) else [r_conv.json()]

        pump_ele_updated = False
        
        for i in range(len(data_list_base)):
            km = checkpoint_kms[i]
            target = target_datetimes[i]
            elevation_gpx = elevations_gpx[i]
            point_idx = checkpoint_indices[i]
            lat, lon = lats[i], lons[i]
            surface_pt = checkpoint_surfaces[i]
            sector_has_gravel = checkpoint_has_gravel[i]
            bearing_deg = checkpoint_bearings[i]

            hourly_base = pd.DataFrame(data_list_base[i]["hourly"])
            hourly_base["time"] = pd.to_datetime(hourly_base["time"])

            target_nearest = (pd.Timestamp(target) + pd.Timedelta(minutes=30)).floor("h")
            nearest_pos = int((hourly_base["time"] - target_nearest).abs().argmin())
            w_row_base = hourly_base.iloc[nearest_pos]

            used_models = set()
            temp_api = self._fetch_temp_c(w_row_base, used_models)
            if temp_api is None:
                self.missing_temp_checkpoints.append(round(float(km), 1))
                continue

            apparent_temp_api = self._fetch_var_base(
                w_row_base, "apparent_temperature", used_models, default=temp_api
            )
            precip_total = self._fetch_var_base(w_row_base, "precipitation", used_models)
            rain_liquid = self._fetch_var_base(w_row_base, "rain", None, default=None)
            snowfall_cm = round(_safe_float(self._fetch_var_base(w_row_base, "snowfall", None, default=0.0)), 1)
            snow_depth_m = round(_safe_float(self._fetch_var_base(w_row_base, "snow_depth", None, default=0.0)), 2)
            wind = self._fetch_var_base(w_row_base, "wind_speed_10m", used_models)
            wind_gusts = self._fetch_var_base(w_row_base, "wind_gusts_10m", used_models)
            wind_dir = self._fetch_var_base(w_row_base, "wind_direction_10m", used_models)
            soil = self._fetch_var_base(w_row_base, "soil_moisture_0_to_1cm", used_models)
            dew = self._fetch_var_base(w_row_base, "dew_point_2m", used_models)
            hum = self._fetch_var_base(w_row_base, "relative_humidity_2m", used_models)
            solar_rad = self._fetch_var_base(w_row_base, "shortwave_radiation", used_models)
            is_day = self._fetch_var_base(w_row_base, "is_day", used_models)

            clouds_tot = self._fetch_var_base(w_row_base, "cloud_cover", used_models)
            clouds_low = self._fetch_var_base(w_row_base, "cloud_cover_low", used_models)
            clouds_mid = self._fetch_var_base(w_row_base, "cloud_cover_mid", used_models)
            clouds_high = self._fetch_var_base(w_row_base, "cloud_cover_high", used_models)
            uv = self._safe_get(w_row_base.get("uv_index_best_match", w_row_base.get("uv_index", 0)))

            if used_models == {"ICON-2I"}:
                used_model_name = "ICON-2I (2.2km) [100% Nativo]"
            elif "ICON-2I" in used_models:
                altri = "+".join(sorted(m for m in used_models if m != "ICON-2I"))
                used_model_name = f"ICON-2I (2.2km) + Fallback {altri}"
            elif "ICON-D2" in used_models:
                used_model_name = "ICON-D2 (2.2km)"
            elif used_models:
                used_model_name = f"Globale ({'+'.join(sorted(used_models))})"
            else:
                used_model_name = "N/D"

            if i < len(data_list_conv):
                hourly_conv = pd.DataFrame(data_list_conv[i]["hourly"])
                hourly_conv["time"] = pd.to_datetime(hourly_conv["time"])
                conv_pos = int((hourly_conv["time"] - target_nearest).abs().argmin())
                w_row_conv = hourly_conv.iloc[conv_pos]

                cape, m_cape = self._fetch_strict_conv(w_row_conv, "cape")
                cin_raw, m_cin = self._fetch_strict_conv(w_row_conv, "convective_inhibition")
                cin = abs(cin_raw)
                lifted_index, _ = self._fetch_strict_conv(w_row_conv, "lifted_index")
                conv_models = {m for m in (m_cape, m_cin) if m != "Assente"}
                cape_origin = f"Nativo {'+'.join(sorted(conv_models))}" if conv_models else "Zero/Assente"
            else:
                cape, cin, lifted_index, cape_origin = 0.0, 0.0, 0.0, "Inibito (Inverno)"

            elevation_api = self._safe_get(data_list_base[i].get("elevation", 0))
            has_ele = getattr(self.parent, "has_elevation", True)
            if has_ele:
                delta_h = elevation_gpx - elevation_api
            else:
                elevation_gpx = elevation_api
                delta_h = 0.0
                if not pump_ele_updated:
                    self.pump_elevation_m = elevation_api
                    pump_ele_updated = True
            is_inversion = (
                (delta_h < 0)
                and (solar_rad < 50.0)
                and (wind < 15.0)
                and (precip_total < 0.5)
            )
            t_lapse = 0.0 if is_inversion else 6.5
            td_lapse = 0.0 if is_inversion else 2.0

            temp_reale_aria = temp_api - (delta_h / 1000.0) * t_lapse
            dew_reale = min(dew - (delta_h / 1000.0) * td_lapse, temp_reale_aria)
            es_t = float(np.exp((17.27 * temp_reale_aria) / (temp_reale_aria + 237.3)))
            es_td = float(np.exp((17.27 * dew_reale) / (dew_reale + 237.3)))
            hum = round(float(np.clip(100.0 * es_td / max(es_t, 1e-6), 0.0, 100.0)), 1)

            idx_speed = (self.df["cum_dist_km"] - km).abs().argsort()[:1].values[0]
            current_speed = float(self.df.iloc[idx_speed]["instant_speed_kmh"])

            lens_cat, lens_desc = self._get_lens_recommendation(is_day, uv, clouds_tot)
            conv_level, conv_severity, conv_desc = self._get_convective_risk(cape, cin, temp_reale_aria)

            is_winter_regime = temp_reale_aria <= WINTER_REGIME_THRESHOLD_C

            if is_winter_regime:
                df_norm = prepare_icon2i_dataframe(
                    hourly_base,
                    elevation_delta_m=delta_h,
                    track_bearing_deg=bearing_deg,
                    instant_speed_kmh=current_speed,
                    surface_type=surface_pt,
                    is_gravel=sector_has_gravel,
                )
                winter_eval = self.winter_engine.evaluate(df_norm, bike_speed_kmh=current_speed)
                w_winter = winter_eval.iloc[nearest_pos]

                therm_level, therm_severity, therm_desc = map_winter_to_core_alarm(w_winter)
                temp_reale_aria = float(w_winter["temp_2m_c"])
                dew_reale = min(dew_reale, temp_reale_aria)
                es_t_w = float(np.exp((17.27 * temp_reale_aria) / (temp_reale_aria + 237.3)))
                es_td_w = float(np.exp((17.27 * dew_reale) / (dew_reale + 237.3)))
                hum = round(float(np.clip(100.0 * es_td_w / max(es_t_w, 1e-6), 0.0, 100.0)), 1)
                apparent_ciclista = round(float(w_winter["wind_chill_bike_c"]), 1)
                t_surf_local = round(float(w_winter["t_surf_local_c"]), 1)
                frost_pt = round(float(w_winter["frost_point_c"]), 1)
                w_road_val = round(float(w_winter["w_road_idx"]), 2)
                vis_val = int(w_winter["visibility_m"])
                wcode_val = int(w_winter["weather_code"])
                gravel_only_val = bool(w_winter["gravel_only_ice"]) if "gravel_only_ice" in w_winter else False
                winter_code = str(w_winter["alert_code"]).strip().upper()
                if winter_code in WINTER_MAP_STYLES:
                    map_color, map_condition = WINTER_MAP_STYLES[winter_code]
                else:
                    sev_fallback = {
                        5: ("#e74c3c", f"🔴 ALLERTA ({winter_code})"),
                        4: ("#e67e22", f"🟠 PERICOLO FONDO ({winter_code})"),
                        3: ("#f1c40f", f"🟡 ATTENZIONE ({winter_code})"),
                        2: ("#5bc0de", f"💧 FREDDO / UMIDO ({winter_code})"),
                    }
                    map_color, map_condition = sev_fallback.get(
                        int(therm_severity), ("#ff00ff", f"⚠️ CODICE NON MAPPATO ({winter_code})")
                    )

            else:
                apparent_ciclista = self._calculate_apparent_temp(temp_reale_aria, hum, wind, current_speed)
                therm_level, therm_severity, therm_desc = self._get_thermal_alarm(temp_reale_aria, apparent_ciclista, wind, solar_rad)
                t_surf_local = round(temp_reale_aria, 1)
                frost_pt = round(dew_reale, 1)
                w_road_val = 0.0
                vis_val = int(self._fetch_var_base(w_row_base, "visibility", used_models, default=10000.0))
                wcode_val = int(self._fetch_var_base(w_row_base, "weather_code", used_models))
                gravel_only_val = False
                winter_code = "SUMMER_MODE"
                map_color, map_condition = None, None
            if (
                rain_liquid is None
                and not (snowfall_cm > 0.0 and wcode_val in (SNOW_MODERATE_CODES | SNOW_LIGHT_CODES))
            ) or (
                rain_liquid == 0.0
                and snowfall_cm <= 0.0
                and wcode_val in PRECIP_RAIN_FALLBACK_CODES
                and precip_total > 0.0
            ):
                rain = precip_total
            else:
                rain = rain_liquid
            rain = round(_safe_float(rain), 1)

            if is_winter_regime:
                (
                    winter_code,
                    therm_level,
                    therm_severity,
                    therm_desc,
                    map_color,
                    map_condition,
                    gravel_only_val,
                ) = apply_wet_weather_override(
                    winter_code,
                    therm_level,
                    therm_severity,
                    therm_desc,
                    map_color,
                    map_condition,
                    rain=rain,
                    wcode_val=wcode_val,
                    w_road_val=w_road_val,
                    soil=soil,
                    surface_pt=surface_pt,
                    snowfall_cm=snowfall_cm,
                    snow_depth_m=snow_depth_m,
                    gravel_only_ice=gravel_only_val,
                )

            w_data = {
                "km": round(float(km), 2),
                "point_idx": point_idx,
                "time": target.strftime("%H:%M"),
                "model": used_model_name,
                "cape_origin": cape_origin,
                "lat": lat,
                "lon": lon,
                "temp": round(temp_reale_aria, 1),
                "apparent_temp_api": round(apparent_temp_api, 1),
                "apparent_temp": apparent_ciclista,
                "rain": rain,
                "precip_total": round(_safe_float(precip_total), 1),
                "snowfall": snowfall_cm,
                "snow_depth": snow_depth_m,
                "wind": wind,
                "wind_gusts": max(wind, wind_gusts),
                "wind_dir": wind_dir,
                "soil": soil,
                "dew": round(dew_reale, 1),
                "hum": hum,
                "uv": uv,
                "solar_rad": solar_rad,
                "cape": cape,
                "cin": cin,
                "lifted_index": lifted_index,
                "clouds": clouds_tot,
                "c_low": clouds_low,
                "c_mid": clouds_mid,
                "c_high": clouds_high,
                "elevation_gpx": elevation_gpx,
                "lens_cat": lens_cat,
                "lens_desc": lens_desc,
                "alarm_level": therm_level,
                "alarm_severity": therm_severity,
                "alarm_desc": therm_desc,
                "conv_level": conv_level,
                "conv_severity": conv_severity,
                "conv_desc": conv_desc,
                "is_winter": is_winter_regime,
                "surface_type": surface_pt,
                "t_surf": t_surf_local,
                "frost_point": frost_pt,
                "w_road_idx": w_road_val,
                "visibility": vis_val,
                "weather_code": wcode_val,
                "gravel_only_ice": gravel_only_val,
                "winter_code": winter_code,
                "map_color": map_color,
                "map_condition": map_condition,
            }
            self.weather_checkpoints.append(w_data)
            temps.append(w_data["temp"])
            
        if not self.weather_checkpoints:
            raise EmptyWeatherResultError(self.missing_temp_checkpoints)

        if temps:
            self.avg_ride_temp = sum(temps) / len(temps)

    def calculate_physics(self):
        target_ant_base = max(MIN_ABSOLUTE_PRESSURE_BAR, float(self.base_pressure["front"]))
        target_post_base = round(target_ant_base + REAR_PRESSURE_OFFSET_BAR, 2)
        delta_terrain_bar = self.base_pressure.get("delta_terrain_bar", 0.0)
        delta_terrain_pct = self.base_pressure.get("delta_terrain_pct", 0.0)
        notes = []

        if not self.weather_checkpoints:
            return {
                "ride_temp": 15.0,
                "min_apparent": 15.0,
                "max_temp": 15.0,
                "target_ant": target_ant_base,
                "target_post": target_post_base,
                "pump_ant": target_ant_base,
                "pump_post": target_post_base,
                "delta_total_bar": delta_terrain_bar,
                "delta_total_pct": delta_terrain_pct,
                "delta_terrain_bar": delta_terrain_bar,
                "delta_grip_bar": 0.0,
                "delta_thermal_bar": 0.0,
                "delta_meteo_bar": 0.0,
                "notes": ["⚠️ Meteo non disponibile"],
                "min_spread": 10.0,
                "has_ice_or_frost": False,
                "has_freezing": False,
                "has_snow": False,
                "has_snow_ground": False,
                "has_rain": False,
                "max_rain": 0.0,
                "max_snowfall_cm": 0.0,
                "max_snow_depth_m": 0.0,
                "max_w_road": 0.0,
            }

        max_rain = max((_safe_float(w.get("rain")) for w in self.weather_checkpoints), default=0.0)
        max_snowfall_cm = max((_safe_float(w.get("snowfall")) for w in self.weather_checkpoints), default=0.0)
        max_snow_depth_m = max((_safe_float(w.get("snow_depth")) for w in self.weather_checkpoints), default=0.0)
        avg_soil = float(np.mean([_safe_float(w.get("soil")) for w in self.weather_checkpoints]))
        max_hum = max((_safe_float(w.get("hum")) for w in self.weather_checkpoints), default=0.0)
        max_w_road = max((_safe_float(w.get("w_road_idx")) for w in self.weather_checkpoints), default=0.0)
        min_apparent = min(w["apparent_temp"] for w in self.weather_checkpoints)
        max_temp = max(w["temp"] for w in self.weather_checkpoints)

        wcodes = {_safe_int(w.get("weather_code")) for w in self.weather_checkpoints}
        winter_codes = {str(w.get("winter_code", "")) for w in self.weather_checkpoints}

        has_freezing = bool(wcodes & FREEZING_PRECIP_CODES) or ("FREEZING_RAIN" in winter_codes)
        has_snow = (
            max_snowfall_cm >= 0.1
            or bool(wcodes & ALL_SNOW_CODES)
            or bool(winter_codes & {"SNOW_MODERATE", "SNOW_LIGHT", "SLEET"})
        )
        has_snow_ground = max_snow_depth_m >= 0.02 or ("SNOW_GROUND" in winter_codes)
        has_rain = max_rain >= LIGHT_RAIN_MM_H or bool(wcodes & ALL_RAIN_CODES)
        has_ice_or_frost = bool(
            winter_codes & {"BLACK_ICE", "FREEZING_RAIN", "FREEZING_FOG", "EVAP_FREEZE", "FROST"}
        )

        min_dew_spread = min(w["temp"] - w["dew"] for w in self.weather_checkpoints)

        freezing_corr = 0.25 if has_freezing else 0.0
        snow_corr = 0.25 if has_snow else 0.0
        slush_corr = 0.25 if (has_snow_ground and has_rain) else 0.0
        snow_ground_corr = 0.20 if has_snow_ground else 0.0
        ice_corr = 0.15 if has_ice_or_frost else 0.0
        rain_corr = 0.15 if has_rain else 0.0
        soil_corr = 0.10 if avg_soil > 0.40 else 0.0
        wet_mem_corr = 0.10 if (max_w_road >= 0.30 and rain_corr == 0.0 and snow_corr == 0.0) else 0.0
        slick_corr = 0.10 if (min_dew_spread < 2.5 or max_hum > 92) else 0.0
        grip_correction = max(
            freezing_corr,
            snow_corr,
            slush_corr,
            snow_ground_corr,
            ice_corr,
            rain_corr,
            soil_corr,
            wet_mem_corr,
            slick_corr,
        )

        target_ant_ride = max(MIN_ABSOLUTE_PRESSURE_BAR, target_ant_base - grip_correction)
        target_post_ride = round(target_ant_ride + REAR_PRESSURE_OFFSET_BAR, 2)

        # Riferimento normalizzato su strada per calcolare il delta termico puro
        target_ref_ride = max(MIN_ABSOLUTE_PRESSURE_BAR, REF_ROAD_PRESSURE_BAR - grip_correction)

        p_atm_pump = self._get_atm_pressure_bar(self.pump_elevation_m)
        t_pump_k = self.pump_temp_c + 273.15

        required_pump_fronts, required_pump_rears, required_pump_refs = [], [], []

        for w in self.weather_checkpoints:
            p_atm_cp = self._get_atm_pressure_bar(w["elevation_gpx"])
            t_int_tire = self._estimate_internal_tire_temp(w["temp"], w["solar_rad"], w["soil"])
            t_int_k = t_int_tire + 273.15

            required_pump_fronts.append((target_ant_ride + p_atm_cp) * (t_pump_k / t_int_k) - p_atm_pump)
            required_pump_rears.append((target_post_ride + p_atm_cp) * (t_pump_k / t_int_k) - p_atm_pump)
            required_pump_refs.append((target_ref_ride + p_atm_cp) * (t_pump_k / t_int_k) - p_atm_pump)

        pump_ant = round(float(np.mean(required_pump_fronts)), 2)
        pump_post = round(float(np.mean(required_pump_rears)), 2)
        pump_ref = round(float(np.mean(required_pump_refs)), 2)

        delta_grip_bar = round(target_ant_ride - target_ant_base, 2) + 0.0
        grip_was_clamped = (target_ant_base - grip_correction) < (MIN_ABSOLUTE_PRESSURE_BAR - 1e-9)
        delta_thermal_bar = round(pump_ref - target_ref_ride, 2) + 0.0
        delta_meteo_bar = round(delta_grip_bar + delta_thermal_bar, 2) + 0.0
        delta_total_bar = round(delta_terrain_bar + delta_meteo_bar, 2) + 0.0
        delta_total_pct = round((delta_total_bar / REF_ROAD_PRESSURE_BAR) * 100.0, 1) + 0.0

        if abs(delta_thermal_bar) >= 0.02:
            notes.append(
                f"🌡️ Compensazione termica ({self.pump_temp_c:.0f}°C → {self.avg_ride_temp:.1f}°C): "
                f"{delta_thermal_bar:+.2f} bar"
            )

        grip_reason = None
        if freezing_corr > 0:
            grip_reason = "🔴 Correzione aderenza (gelicidio previsto)"
        elif snow_corr > 0:
            snow_lbl = f"neve/mista, {max_snowfall_cm:.1f} cm/h" if max_snowfall_cm > 0 else "neve/mista da codice WMO"
            grip_reason = f"❄️ Correzione aderenza ({snow_lbl})"
        elif slush_corr > 0:
            grip_reason = f"🌨️ Correzione aderenza (pioggia su neve ~{max_snow_depth_m * 100:.0f} cm)"
        elif snow_ground_corr > 0:
            grip_reason = f"🧊 Correzione aderenza (neve al suolo ~{max_snow_depth_m * 100:.0f} cm)"
        elif ice_corr > 0:
            grip_reason = "❄️ Correzione aderenza (ghiaccio o brina previsti)"
        elif rain_corr > 0:
            rain_lbl = f"pioggia prevista, {max_rain:.1f} mm" if max_rain > 0 else "pioggia prevista da codice WMO"
            grip_reason = f"🌧️ Correzione aderenza ({rain_lbl})"
        elif wet_mem_corr > 0:
            grip_reason = f"💧 Correzione aderenza (fondo umido recente, W_road={max_w_road:.2f})"
        elif soil_corr > 0:
            grip_reason = "💩 Correzione aderenza (terreno saturo)"
        elif slick_corr > 0:
            grip_reason = "💧 Correzione aderenza (umidità/rugiada elevata)"

        if grip_reason:
            clamp_suffix = (
                f" (limitata al minimo {MIN_ABSOLUTE_PRESSURE_BAR:.2f} bar; teorica {-grip_correction:+.2f} bar)"
                if grip_was_clamped
                else ""
            )
            notes.append(f"{grip_reason}: {delta_grip_bar:+.2f} bar{clamp_suffix}")

        return {
            "ride_temp": round(self.avg_ride_temp, 1),
            "min_apparent": round(min_apparent, 1),
            "max_temp": round(max_temp, 1),
            "target_ant": round(target_ant_ride, 2),
            "target_post": round(target_post_ride, 2),
            "pump_ant": pump_ant,
            "pump_post": pump_post,
            "delta_total_bar": delta_total_bar,
            "delta_total_pct": delta_total_pct,
            "delta_terrain_bar": delta_terrain_bar,
            "delta_grip_bar": delta_grip_bar,
            "delta_thermal_bar": delta_thermal_bar,
            "delta_meteo_bar": delta_meteo_bar,
            "notes": notes,
            "min_spread": round(min_dew_spread, 1),
            "has_ice_or_frost": has_ice_or_frost,
            "has_freezing": has_freezing,
            "has_snow": has_snow,
            "has_snow_ground": has_snow_ground,
            "has_rain": has_rain,
            "max_rain": round(max_rain, 1),
            "max_snowfall_cm": round(max_snowfall_cm, 1),
            "max_snow_depth_m": round(max_snow_depth_m, 2),
            "max_w_road": round(max_w_road, 2),
        }

    def _generate_hybrid_wind_field(self, step_bici_km=0.25, step_griglia_meteo=0.02, min_wind_speed=5.0):
        if not self.weather_checkpoints:
            return []

        df_wind = self.df.copy()
        calcola_bearing_vec = np.vectorize(self._calculate_bearing)
        df_wind["bearing"] = calcola_bearing_vec(
            df_wind["lat"],
            df_wind["lon"],
            df_wind["lat"].shift(-1).fillna(df_wind["lat"]),
            df_wind["lon"].shift(-1).fillna(df_wind["lon"]),
        )
        df_wind["b_sin"] = np.sin(np.radians(df_wind["bearing"]))
        df_wind["b_cos"] = np.cos(np.radians(df_wind["bearing"]))
        df_wind["segment_id"] = (df_wind["cum_dist_km"] // step_bici_km).astype(int)

        track_smoothed = df_wind.groupby("segment_id").agg({
            "lat": "mean",
            "lon": "mean",
            "cum_dist_km": "mean",
            "b_sin": "mean",
            "b_cos": "mean",
        }).reset_index()

        track_smoothed["bike_bearing"] = (np.degrees(np.arctan2(track_smoothed["b_sin"], track_smoothed["b_cos"])) + 360) % 360
        track_smoothed["grid_lat"] = (track_smoothed["lat"] / step_griglia_meteo).round() * step_griglia_meteo
        track_smoothed["grid_lon"] = (track_smoothed["lon"] / step_griglia_meteo).round() * step_griglia_meteo

        df_weather = pd.DataFrame(self.weather_checkpoints)
        df_weather["km"] = df_weather["km"].astype(float)
        df_weather = df_weather.sort_values("km")
        track_smoothed = track_smoothed.sort_values("cum_dist_km")

        track_smoothed["bike_lat"] = track_smoothed["lat"]
        track_smoothed["bike_lon"] = track_smoothed["lon"]

        merged = pd.merge_asof(
            track_smoothed,
            df_weather,
            left_on="cum_dist_km",
            right_on="km",
            direction="nearest",
        )

        merged = merged[(merged["wind"] > min_wind_speed) | (merged["wind_gusts"] >= 28.0)].copy()
        if merged.empty:
            return []

        theta_rad = np.radians(merged["wind_dir"] - merged["bike_bearing"])
        merged["v_frontale"] = merged["wind"] * np.cos(theta_rad)
        merged["v_laterale"] = merged["wind"] * np.sin(theta_rad)

        result_df = pd.DataFrame({
            "cum_dist_km": merged["cum_dist_km"],
            "lat": merged["bike_lat"],
            "lon": merged["bike_lon"],
            "grid_lat": merged["grid_lat"],
            "grid_lon": merged["grid_lon"],
            "v_frontale": merged["v_frontale"],
            "v_laterale": merged["v_laterale"],
            "wind_speed": merged["wind"],
            "wind_gusts": merged["wind_gusts"],
            "wind_dir": merged["wind_dir"],
            "bike_bearing": merged["bike_bearing"],
        })
        return result_df.to_dict(orient="records")


class WeatherVisualizerPro(WeatherCorePro):
    @staticmethod
    def _format_clean_headline(level_str: str, desc_str: str) -> str:
        """Pulisce prefissi colore ridondanti e sigle tecniche per il banner principale."""
        m = re.match(
            r"^([^\w\s]+\s*)?(?:ROSSO|ARANCIONE|GIALLO|BLU|CIANO|VERDE)\s*\(([^)]+)\)$",
            level_str.strip(),
            flags=re.IGNORECASE,
        )
        if m:
            emoji = (m.group(1) or "").strip()
            inner = m.group(2).strip()
            clean_level = f"{emoji} {inner}".strip()
            plain_title = inner.lower()
        else:
            clean_level = level_str.strip()
            plain_title = re.sub(r"^[^\w\s]+\s*", "", clean_level).strip().lower()

        clean_desc = re.sub(r"\bTf\s*=\s*", "punto di brina ", desc_str.strip())
        clean_desc = re.sub(r"\bTd\s*=\s*", "punto di rugiada ", clean_desc)

        if ":" in clean_desc:
            head, rest = clean_desc.split(":", 1)
            head_clean = head.strip()
            if head_clean.lower() == plain_title:
                return f"{clean_level} — {rest.strip()}"
            if head_clean.isupper() and len(head_clean) > 3:
                head_clean = head_clean.capitalize()
            clean_desc = f"{head_clean}:{rest}"

        return f"{clean_level} — {clean_desc}"

    def build_rider_briefing(self, phys):
        """Genera un briefing pratico in linguaggio chiaro per chi pedala."""
        if not self.weather_checkpoints:
            return {
                "banner_type": "info",
                "banner_color": "#607d8b",
                "headline": "Dati meteo non disponibili per il percorso.",
                "clothing": "Abbigliamento standard.",
                "grip_summary": "Nessun dato fondo.",
                "wind_summary": "Nessun dato vento.",
                "main_lens": "Cat 2 (Viola/Marrone)",
            }

        worst_therm = max(self.weather_checkpoints, key=lambda x: (x["alarm_severity"], -x["apparent_temp"]))
        worst_conv = max(self.weather_checkpoints, key=lambda x: x["conv_severity"])
        any_winter = any(w.get("is_winter", False) for w in self.weather_checkpoints)

        def _summer_color(c_sev, t_sev):
            if c_sev >= 5:
                return "#800080"  # supercella / estremo (uguale alla mappa)
            if c_sev == 4:
                return "#c0392b"  # temporale severo
            if t_sev >= 5:
                return "#e74c3c"  # rischio colpo di calore
            if t_sev == 4:
                return "#e67e22"  # pericolo caldo
            if c_sev == 3 or t_sev == 3:
                return "#f39c12"  # attenzione / stress termico
            if t_sev == 2:
                return "#3498db"  # freddo estivo (BLU)
            return "#2ecc71"      # ottimale

        # Banner principale
        if any_winter:
            sev = worst_therm["alarm_severity"]
            w_code = worst_therm.get("winter_code", "")

            if worst_therm.get("is_winter"):
                banner_color = worst_therm.get("map_color") or WINTER_MAP_STYLES.get(w_code, ("#2ecc71", ""))[0]
                if sev >= 5:
                    banner_type = "error"
                elif sev >= 4 or w_code in {"BLACK_ICE", "FREEZING_FOG", "EVAP_FREEZE", "FROST", "THAW_MUD"}:
                    banner_type = "warning"
                elif w_code == "SAFE":
                    banner_type = "success"
                else:
                    banner_type = "info"
            else:
                # Giro misto in cui il picco peggiore è estivo:
                # passiamo c_sev=0 così il colore resta coerente col testo di headline (solo worst_therm)
                banner_color = _summer_color(0, sev)
                if sev >= 4:
                    banner_type = "error"
                elif sev == 3:
                    banner_type = "warning"
                elif sev == 2:
                    banner_type = "info"
                else:
                    banner_type = "success"

            headline = self._format_clean_headline(worst_therm["alarm_level"], worst_therm["alarm_desc"])
        else:
            c_sev = worst_conv["conv_severity"]
            t_sev = worst_therm["alarm_severity"]
            banner_color = _summer_color(c_sev, t_sev)
            if c_sev >= 4 or t_sev >= 4:
                banner_type = "error"
            elif c_sev == 3 or t_sev == 3:
                banner_type = "warning"
            elif t_sev == 2:
                banner_type = "info"
            else:
                banner_type = "success"

            therm_clean = self._format_clean_headline(worst_therm["alarm_level"], worst_therm["alarm_desc"])
            headline = f"{worst_conv['conv_level']} | {therm_clean}"
        min_app = phys["min_apparent"]
        max_t = phys["max_temp"]
        if min_app <= -2.0:
            clothing = (
                f"Inverno pieno (percepita fino a {min_app:.1f}°C): giacca invernale antivento, "
                "intimo termico pesante, guanti invernali, copriscarpe e scaldacollo/sottocasco."
            )
        elif min_app <= 5.0:
            clothing = (
                f"Freddo in sella (percepita fino a {min_app:.1f}°C, max {max_t:.1f}°C): "
                "intimo termico + maglia manica lunga con gilet o giacca antivento leggera, guanti lunghi."
            )
        elif min_app <= 12.0:
            clothing = (
                f"Fresco (percepita {min_app:.1f}°C → {max_t:.1f}°C): "
                "kit autunnale a strati (manicotti + gilet antivento ripiegabile per le discese)."
            )
        elif max_t >= 28.0:
            clothing = (
                f"Caldo ({max_t:.1f}°C): maglia estiva traspirante aperta, crema solare e "
                "almeno 700–800 ml/h di idratazione con sali."
            )
        else:
            clothing = f"Temperatura ideale ({min_app:.1f}°C → {max_t:.1f}°C): completino estivo con mantellina leggera."

        # Sintesi fondo
        if phys.get("has_freezing"):
            grip_summary = "Gelicidio previsto: rischio ghiaccio vitreo, uscita fortemente sconsigliata."
        elif phys.get("has_snow"):
            snow_cm = phys.get("max_snowfall_cm", 0.0)
            snow_tag = f"fino a {snow_cm:.1f} cm/h" if snow_cm > 0 else "da codice WMO"
            grip_summary = f"Neve o pioggia mista prevista ({snow_tag}): aderenza compromessa e possibili lastroni nascosti."
        elif phys.get("has_snow_ground") and phys.get("has_rain"):
            depth_cm = phys.get("max_snow_depth_m", 0.0) * 100
            grip_summary = f"Pioggia su neve residua (~{depth_cm:.0f} cm): poltiglia molto scivolosa e spazi di frenata lunghi."
        elif phys.get("has_snow_ground"):
            depth_cm = phys.get("max_snow_depth_m", 0.0) * 100
            grip_summary = f"Neve residua al suolo (~{depth_cm:.0f} cm): possibili tratti ghiacciati o scivolosi."
        elif phys.get("has_ice_or_frost"):
            grip_summary = "Attenzione a brina o ghiaccio su strisce bianche, ponti e tratti in ombra: guida fluida senza pieghe brusche."
        elif phys.get("has_rain"):
            max_rain = phys.get("max_rain", 0.0)
            rain_tag = f"fino a {max_rain:.1f} mm" if max_rain > 0 else "da codice WMO"
            grip_summary = f"Pioggia prevista ({rain_tag}): asfalto scivoloso e spazi di frenata allungati."
        elif phys.get("max_w_road", 0.0) >= 0.30:
            grip_summary = "Fondo ancora umido/bagnato da piogge recenti anche senza precipitazioni in atto."
        else:
            grip_summary = "Fondo prevalentemente asciutto con aderenza regolare."

        # Sintesi vento
        max_wind = max(w["wind"] for w in self.weather_checkpoints)
        max_gust = max(w.get("wind_gusts", w["wind"]) for w in self.weather_checkpoints)
        grid = self._generate_hybrid_wind_field(step_bici_km=0.5, min_wind_speed=8.0)
        if grid:
            head_pct = int(round(100 * sum(1 for c in grid if c["v_frontale"] > 9.0) / len(grid)))
            tail_pct = int(round(100 * sum(1 for c in grid if c["v_frontale"] < -9.0) / len(grid)))
            wind_summary = (
                f"Vento fino a {max_wind:.0f} km/h (raffiche {max_gust:.0f} km/h). "
                f"Circa {head_pct}% dei tratti esposti controvento e {tail_pct}% a favore."
            )
        else:
            wind_summary = f"Vento debole lungo il tracciato (max {max_wind:.0f} km/h, raffiche {max_gust:.0f} km/h)."

        lens_counts = {}
        for w in self.weather_checkpoints:
            lens_counts[w["lens_cat"]] = lens_counts.get(w["lens_cat"], 0) + 1
        main_lens = max(lens_counts, key=lens_counts.get)

        return {
            "banner_type": banner_type,
            "banner_color": banner_color,
            "headline": headline,
            "clothing": clothing,
            "grip_summary": grip_summary,
            "wind_summary": wind_summary,
            "main_lens": main_lens,
        }
        
    @staticmethod
    def _apply_right_hand_traffic_offset(df, offset_meters=8.0):
        """Sposta leggermente la traccia sulla corsia di destra per distinguere andata e ritorno."""
        if df.empty or len(df) < 2 or offset_meters == 0:
            return df.copy()

        out = df.copy()
        lat_rad = np.radians(out["lat"].values)
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * np.cos(lat_rad)

        dlat = out["lat"].shift(-1) - out["lat"].shift(1)
        dlon = out["lon"].shift(-1) - out["lon"].shift(1)
        dlat.iloc[0] = out["lat"].iloc[1] - out["lat"].iloc[0]
        dlon.iloc[0] = out["lon"].iloc[1] - out["lon"].iloc[0]
        dlat.iloc[-1] = out["lat"].iloc[-1] - out["lat"].iloc[-2]
        dlon.iloc[-1] = out["lon"].iloc[-1] - out["lon"].iloc[-2]

        dx = dlon.values * m_per_deg_lon
        dy = dlat.values * m_per_deg_lat
        norm = np.hypot(dx, dy)
        safe_norm = np.where(norm > 1e-6, norm, 1.0)

        right_east_m = np.where(norm > 1e-6, (dy / safe_norm) * offset_meters, 0.0)
        right_north_m = np.where(norm > 1e-6, (-dx / safe_norm) * offset_meters, 0.0)

        out["lat"] = out["lat"].values + (right_north_m / m_per_deg_lat)
        out["lon"] = out["lon"].values + (right_east_m / np.maximum(m_per_deg_lon, 1e-6))
        return out

    @staticmethod
    def _decimate_coords(coords, min_step_m=18.0, decimals=5):
        """Riduce la densità dei vertici delle PolyLine e arrotonda a ~1.1 m.

        Preserva sempre primo e ultimo punto con lo stesso arrotondamento,
        evitando qualsiasi gap tra tratti meteo consecutivi o sotto-tratti
        asfalto/sterrato in modalità gravel_only_ice.
        """
        if not coords:
            return []

        def _fmt(pt):
            lat, lon = float(pt[0]), float(pt[1])
            return (round(lat, decimals), round(lon, decimals)) if decimals is not None else (lat, lon)

        if min_step_m <= 0 or len(coords) <= 2:
            return [_fmt(pt) for pt in coords]

        cos_lat = math.cos(math.radians(float(coords[0][0])))
        first_lat, first_lon = float(coords[0][0]), float(coords[0][1])
        kept = [_fmt((first_lat, first_lon))]
        last_lat, last_lon = first_lat, first_lon
        step_sq = min_step_m * min_step_m

        for pt in coords[1:-1]:
            lat, lon = float(pt[0]), float(pt[1])
            dy = (lat - last_lat) * 111_320.0
            dx = (lon - last_lon) * 111_320.0 * cos_lat
            if dx * dx + dy * dy >= step_sq:
                kept.append(_fmt((lat, lon)))
                last_lat, last_lon = lat, lon

        kept.append(_fmt(coords[-1]))
        return kept

    @staticmethod
    def _build_gravel_legend_inner(terrain_summary, overpass_ok=True):
        """Contenuto HTML interno della legenda categorie fondo (Asfalto + Cat 0–4)."""
        def _row(color, label):
            return (
                f'<div style="display:flex;align-items:center;gap:7px;margin:2px 0;">'
                f'<span style="display:inline-block;width:14px;height:5px;border-radius:3px;'
                f'background:{html.escape(color)};border:1px solid rgba(0,0,0,0.12);flex-shrink:0;"></span>'
                f'<span>{html.escape(label)}</span></div>'
            )

        if not overpass_ok:
            return (
                '<div style="color:#92400e;background:#fef3c7;border:1px solid #f59e0b;'
                'border-radius:5px;padding:4px 6px;font-size:10.5px;">'
                'Dati sterrati non disponibili (Overpass offline): traccia mostrata come asfalto.'
                '</div>'
            )

        ts = terrain_summary or {}
        zones = ts.get("zones", {}) or {}
        cat_km = ts.get("cat_km", {}) or {}
        total_km = float(ts.get("total_km", 0.0) or 0.0)
        gravel_km = float(ts.get("gravel_km", 0.0) or 0.0)
        pct_gravel = float(ts.get("pct_gravel", 0.0) or 0.0)

        active_rows = []
        road_km = float(zones.get("A", 0.0) or 0.0)
        if road_km > 0.005:
            c, lbl, _, _ = GRAVEL_CAT_STYLES[-1]
            active_rows.append(_row(c, f"{lbl} ({road_km:.1f} km)"))

        for g in range(5):
            km_g = float(cat_km.get(g, 0.0) or 0.0)
            if km_g > 0.005:
                c, lbl, _, _ = GRAVEL_CAT_STYLES[g]
                active_rows.append(_row(c, f"{lbl} ({km_g:.1f} km)"))

        if not active_rows:
            active_rows.append('<div style="color:#666;">Nessun tratto classificato</div>')

        summary_line = (
            f'<div style="margin-top:5px;padding-top:4px;border-top:1px solid rgba(0,0,0,0.12);'
            f'font-size:10.5px;color:#374151;">'
            f'Sterrato: <strong>{gravel_km:.1f} / {total_km:.1f} km</strong> ({pct_gravel:.0f}%)'
            f'</div>'
        )

        all_cats_html = "".join(
            _row(
                GRAVEL_CAT_STYLES[g][0],
                f"{GRAVEL_CAT_STYLES[g][1]} (Zona {GRAVEL_CAT_STYLES[g][2]})",
            )
            for g in (-1, 0, 1, 2, 3, 4)
        )
        details_cats = (
            '<details style="margin-top:4px;font-size:10.5px;">'
            '<summary style="cursor:pointer;color:#4a5568;font-weight:600;">Tutte le categorie</summary>'
            f'<div style="margin-top:3px;">{all_cats_html}</div>'
            '</details>'
        )

        return "".join(active_rows) + summary_line + details_cats

    @staticmethod
    def _build_map_legend_html(
        legend_items,
        has_wind_arrows=False,
        has_winter=False,
        has_summer=False,
        compact=False,
        gravel_legend_inner=None,
        id_prefix=None,
    ):
        """Costruisce la legenda HTML fissa in basso a sinistra (meteo + switch sterrati)."""
        def _row(color, label):
            return (
                f'<div style="display:flex;align-items:center;gap:7px;margin:2px 0;">'
                f'<span style="display:inline-block;width:14px;height:5px;border-radius:3px;'
                f'background:{html.escape(color)};border:1px solid rgba(0,0,0,0.12);flex-shrink:0;"></span>'
                f'<span>{html.escape(label)}</span></div>'
            )

        rows_html = "".join(_row(c, lbl) for c, lbl in legend_items)
        if not rows_html:
            rows_html = '<div style="color:#666;">Nessun segmento meteo</div>'

        wind_html = ""
        if has_wind_arrows:
            wind_html = (
                '<div style="margin-top:6px;padding-top:5px;border-top:1px solid rgba(0,0,0,0.12);'
                'font-size:10.5px;line-height:1.4;">'
                '<strong>➤ Frecce vento (con zoom):</strong><br>'
                '<span style="color:#e74c3c;">●</span> Contro &nbsp;'
                '<span style="color:#2ecc71;">●</span> Favore &nbsp;'
                '<span style="color:#f39c12;">●</span> Lat. &nbsp;'
                '<span style="color:#9b59b6;">●</span> Raffiche'
                '</div>'
            )

        ref_groups = []
        if has_winter or not has_summer:
            winter_ref = [
                ("#e74c3c", "Gelicidio (ghiaccio vitreo)"),
                ("#e67e22", "Ghiaccio / brina / galaverna"),
                ("#4834d4", "Neve moderata/forte"),
                ("#686de0", "Neve debole"),
                ("#5c6bc0", "Neve al suolo"),
                ("#0097a7", "Pioggia mista a neve"),
                ("#f1c40f", "Disgelo gravel (fango)"),
                ("#8e44ad", "Fango gravel"),
                ("#1f618d", "Freddo estremo (≤ -10°C)"),
                ("#2980b9", "Pioggia mod. / freddo intenso"),
                ("#3498db", "Pioggia debole"),
                ("#7f8c8d", "Nebbia fitta (< 800m)"),
                ("#5bc0de", "Fondo bagnato / umido"),
                ("#2ecc71", "Fondo regolare"),
            ]
            ref_groups.append(
                '<div style="margin-top:5px;font-weight:600;color:#4a5568;">Inverno / freddo</div>'
                + "".join(_row(c, lbl) for c, lbl in winter_ref)
            )
        if has_summer or not has_winter:
            summer_ref = [
                ("#800080", "Supercella / estremo"),
                ("#c0392b", "Temporale severo"),
                ("#e74c3c", "Rischio colpo di calore"),
                ("#f39c12", "Stress termico"),
                ("#d35400", "Vento forte"),
                ("#8e44ad", "Fango profondo"),
                ("#2980b9", "Pioggia forte"),
                ("#3498db", "Pioggia leggera"),
                ("#2ecc71", "Condizioni ottimali"),
            ]
            ref_groups.append(
                '<div style="margin-top:6px;font-weight:600;color:#4a5568;">Caldo / estate</div>'
                + "".join(_row(c, lbl) for c, lbl in summer_ref)
            )

        details_all_colors = (
            '<details style="margin-top:5px;padding-top:4px;border-top:1px solid rgba(0,0,0,0.12);font-size:10.5px;">'
            '<summary style="cursor:pointer;color:#4a5568;font-weight:600;">Tutti i colori</summary>'
            f'{"".join(ref_groups)}'
            '</details>'
        )

        meteo_inner = f"{rows_html}{wind_html}{details_all_colors}"
        if id_prefix and gravel_legend_inner is not None:
            body_html = (
                f'<div id="{id_prefix}-legend-meteo">{meteo_inner}</div>'
                f'<div id="{id_prefix}-legend-gravel" style="display:none;">{gravel_legend_inner}</div>'
            )
            title_id_attr = f' id="{id_prefix}-legend-title"'
        else:
            body_html = meteo_inner
            title_id_attr = ""

        event_guards = (
            'onmousedown="event.stopPropagation();" ondblclick="event.stopPropagation();" '
            'onwheel="event.stopPropagation();" '
            'ontouchstart="event.stopPropagation();" ontouchmove="event.stopPropagation();"'
        )

        if compact:
            return (
                f'<div {event_guards} '
                'style="position:fixed;bottom:12px;left:8px;z-index:9999;'
                'background:rgba(255,255,255,0.93);backdrop-filter:blur(4px);'
                'color:#1f2933;border:1px solid rgba(0,0,0,0.18);border-radius:8px;'
                'box-shadow:0 2px 8px rgba(0,0,0,0.18);padding:6px 8px;'
                'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;'
                'font-size:10.5px;line-height:1.3;max-width:195px;max-height:155px;overflow-y:auto;">'
                '<details style="margin:0;">'
                '<summary style="cursor:pointer;font-weight:700;font-size:11px;list-style:none;">'
                '▾ Legenda</summary>'
                f'<div style="margin-top:4px;">{body_html}</div>'
                '</details></div>'
            )

        return (
            f'<div {event_guards} '
            'style="position:fixed;bottom:18px;left:10px;z-index:9999;'
            'background:rgba(255,255,255,0.93);backdrop-filter:blur(4px);'
            'color:#1f2933;border:1px solid rgba(0,0,0,0.18);border-radius:8px;'
            'box-shadow:0 2px 8px rgba(0,0,0,0.18);padding:8px 10px;'
            'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;'
            'font-size:11.5px;line-height:1.3;max-width:245px;max-height:255px;overflow-y:auto;">'
            f'<div{title_id_attr} style="font-weight:700;margin-bottom:4px;font-size:12px;">Legenda tracciato</div>'
            f'{body_html}</div>'
        )
        
    def generate_combined_map(
        self,
        exposure_level=3,
        decimate_step_m=0.0,
        wind_step_km=0.25,
        compact_legend=False,
    ):
        # 1 = Sensibile (soglia più bassa -> segnala anche venti moderati) | 5 = Solo vento forte (soglia più alta)
        scale_factor = 1.0 + (exposure_level - 3) * 0.15
        t_head = 11.0 * scale_factor
        t_tail = -10.0 * scale_factor
        t_cross = 14.0 * scale_factor

        start_lat = self.df.iloc[0]["lat"]
        start_lon = self.df.iloc[0]["lon"]

        m = folium.Map(
            location=[start_lat, start_lon],
            zoom_start=11,
            tiles=None,
            prefer_canvas=True,
        )

        # Prima le mappe spente (show=False), poi la predefinita (show=True)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri — Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
            name="🛰️ Satellite (Esri)",
            overlay=False,
            control=True,
            show=True,
            max_zoom=18,
        ).add_to(m)

        # Facoltativo: terzo sfondo di riserva in caso di rate limit di OpenTopoMap
        # folium.TileLayer(
        #     tiles="OpenStreetMap",
        #     name="🛣️ Strade (OpenStreetMap)",
        #     overlay=False,
        #     control=True,
        #     show=False,
        #     max_zoom=19,
        # ).add_to(m)

        folium.TileLayer(
            tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
            attr=(
                'Map data: © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, '
                '<a href="http://viewfinderpanoramas.org">SRTM</a> | '
                'Map style: © <a href="https://opentopomap.org">OpenTopoMap</a> '
                '(<a href="https://creativecommons.org/licenses/by-sa/3.0/">CC-BY-SA</a>)'
            ),
            name="🗺️ Topo (OpenTopoMap)",
            overlay=False,
            control=True,
            show=False,
            subdomains="abc",
            max_native_zoom=17,
            max_zoom=18,
        ).add_to(m)

        folium.Marker([start_lat, start_lon], tooltip="🟢 PARTENZA", icon=folium.Icon(color="green", icon="play", prefix="fa")).add_to(m)
        end_lat, end_lon = self.df.iloc[-1]["lat"], self.df.iloc[-1]["lon"]
        folium.Marker([end_lat, end_lon], tooltip="🏁 ARRIVO", icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)

        df_vis = self._apply_right_hand_traffic_offset(self.df, offset_meters=8.0)

        weather_layer = folium.FeatureGroup(
            name=f"🌦️ Traccia Meteo ({CURRENT_MODEL})",
            overlay=True,
            control=False,
            show=True,
        )
        
        used_legend = {}
        has_winter_seg = False
        has_summer_seg = False

        def _record_legend(color, label, priority):
            key = (color, label)
            if key not in used_legend or priority > used_legend[key]:
                used_legend[key] = priority

        cum_arr = df_vis["cum_dist_km"].to_numpy(dtype=float)
        n_pts = len(df_vis)

        def _resolve_cp_idx(w_item):
            raw_idx = w_item.get("point_idx")
            if raw_idx is not None:
                return max(0, min(int(raw_idx), n_pts - 1))
            return int(np.argmin(np.abs(cum_arr - float(w_item["km"]))))

        cp_indices = (
            [_resolve_cp_idx(w_item) for w_item in self.weather_checkpoints]
            if (n_pts >= 2 and self.weather_checkpoints)
            else []
        )

        for i, w in enumerate(self.weather_checkpoints if cp_indices else []):
            idx_start = cp_indices[i]
            idx_end = cp_indices[i + 1] if i + 1 < len(cp_indices) else (n_pts - 1)
            if idx_end <= idx_start:
                continue

            km_start = w["km"]
            km_end = (
                self.weather_checkpoints[i + 1]["km"]
                if i + 1 < len(self.weather_checkpoints)
                else float(cum_arr[-1])
            )

            segment_df = df_vis.iloc[idx_start : idx_end + 1]
            segment_coords = list(zip(segment_df["lat"], segment_df["lon"]))
            line_weight = 8

            if w.get("is_winter") and w.get("map_color"):
                line_color = w["map_color"]
                condition = w["map_condition"]
                if w["alarm_severity"] <= 1 and w["winter_code"] == "SAFE":
                    line_weight = 6
                precip_parts = []
                if w.get("rain", 0.0) > 0:
                    precip_parts.append(f"Pioggia: {w['rain']:.1f} mm/h")
                if w.get("snowfall", 0.0) > 0:
                    precip_parts.append(f"Neve: {w['snowfall']:.1f} cm/h")
                if w.get("snow_depth", 0.0) >= 0.02:
                    precip_parts.append(f"Suolo: ~{w['snow_depth'] * 100:.0f} cm neve")
                precip_line = f"{' | '.join(precip_parts)}<br>" if precip_parts else ""
                popup_html = (
                    f"<b>Tratto {km_start:.1f} - {km_end:.1f} km ({w['time']})</b><br>"
                    f"Modello: {w['model']} | Fondo: {w.get('surface_type', 'asphalt')}<br>"
                    f"<b>{condition}</b><br>"
                    f"Aria: {w['temp']}°C (Percepita: {w['apparent_temp']}°C)<br>"
                    f"Suolo: {w['t_surf']}°C | Punto Brina: {w['frost_point']}°C<br>"
                    f"{precip_line}"
                    f"Bagnato Stradale (W_road): {w['w_road_idx']:.2f} | Vento: {w['wind']} km/h<br>"
                    f"<small>{w['alarm_desc']}</small>"
                )
                has_winter_seg = True
                w_code = w.get("winter_code", "")
                leg_label = MAP_LEGEND_LABELS.get(w_code) or str(condition)
                leg_prio = max(int(w.get("alarm_severity", 1)), 1) * 10
                if w.get("gravel_only_ice", False) and "is_gravel" in segment_df.columns:
                    g_arr = segment_df["is_gravel"].fillna(False).to_numpy(dtype=bool)
                    edge_is_gravel = g_arr[:-1] | g_arr[1:]
                    run_start = 0
                    for j in range(1, len(edge_is_gravel) + 1):
                        if j == len(edge_is_gravel) or edge_is_gravel[j] != edge_is_gravel[run_start]:
                            sub_df = segment_df.iloc[run_start : j + 1]
                            is_unpaved = bool(edge_is_gravel[run_start])
                            sub_color = "#e67e22" if is_unpaved else "#5bc0de"
                            sub_cond = "🟠 GHIACCIO SU STERRATO" if is_unpaved else "💧 FREDDO / UMIDO (Asfalto regolare)"
                            sub_weight = 8 if is_unpaved else 6
                            sub_label = "Ghiaccio su sterrato" if is_unpaved else "Freddo / umido (asfalto)"
                            _record_legend(sub_color, sub_label, 40 if is_unpaved else 15)
                            sub_coords = self._decimate_coords(
                             list(zip(sub_df["lat"], sub_df["lon"])),
                             min_step_m=decimate_step_m,
                            )
                            folium.PolyLine(
                                locations=sub_coords,
                                color=sub_color,
                                weight=sub_weight,
                                opacity=0.9,
                                tooltip=f"Km {km_start:.1f}: {sub_cond} | Aria: {w['temp']}°C (Perc: {w['apparent_temp']}°C)",
                                popup=folium.Popup(popup_html, max_width=320),
                            ).add_to(weather_layer)
                            run_start = j
                    continue
            else:
                has_summer_seg = True
                if w["conv_severity"] >= 5:
                    line_color, condition = "#800080", "⚡ SUPERCELLA / ESTREMO"
                    leg_label, leg_prio = "Supercella / estremo", 60
                elif w["conv_severity"] == 4:
                    line_color, condition = "#c0392b", "⛈️ TEMPORALE SEVERO"
                    leg_label, leg_prio = "Temporale severo", 50
                elif w["alarm_severity"] >= 5:
                    line_color, condition = "#e74c3c", "🔥 RISCHIO COLPO DI CALORE"
                    leg_label, leg_prio = "Rischio colpo di calore", 50
                elif w["rain"] > 1.0:
                    line_color, condition = "#2980b9", f"🌧️ PIOGGIA FORTE ({w['rain']}mm)"
                    leg_label, leg_prio = "Pioggia forte", 40
                elif w["soil"] > 0.45:
                    line_color, condition = "#8e44ad", f"💩 FANGO PROFONDO (Sat: {w['soil']})"
                    leg_label, leg_prio = "Fango profondo", 35
                elif w["wind"] > 25:
                    line_color, condition = "#d35400", f"💨 VENTO FORTE ({w['wind']}km/h)"
                    leg_label, leg_prio = "Vento forte", 35
                elif w["alarm_severity"] >= 3:
                    line_color, condition = "#f39c12", "☀️ STRESS TERMICO"
                    leg_label, leg_prio = "Stress termico", 30
                elif w["rain"] >= LIGHT_RAIN_MM_H:
                    line_color, condition = "#3498db", f"💧 PIOGGIA LEGGERA ({w['rain']}mm)"
                    leg_label, leg_prio = "Pioggia leggera", 20
                else:
                    line_color, condition = "#2ecc71", "🟢 CONDIZIONI OTTIMALI"
                    leg_label, leg_prio = "Condizioni ottimali", 10
                    line_weight = 6

                popup_html = (
                    f"<b>Tratto {km_start:.1f} - {km_end:.1f} km ({w['time']})</b><br>"
                    f"Modello: {w['model']}<br>"
                    f"Aria: {w['temp']}°C (Perc: {w['apparent_temp']}°C)<br>"
                    f"Vento: {w['wind']} km/h"
                )
            _record_legend(line_color, leg_label, leg_prio)
            segment_coords = self._decimate_coords(segment_coords, min_step_m=decimate_step_m)
            folium.PolyLine(
                locations=segment_coords,
                color=line_color,
                weight=line_weight,
                opacity=0.9,
                tooltip=f"Km {km_start:.1f}: {condition} | Aria: {w['temp']}°C (Perc: {w['apparent_temp']}°C)",
                popup=folium.Popup(popup_html, max_width=320),
            ).add_to(weather_layer)

        weather_layer.add_to(m)

        # Layer Categorie Sterrato (spento di default, alternato al meteo via toggle)
        overpass_ok = bool(getattr(self.parent, "overpass_ok", True))
        gravel_layer = folium.FeatureGroup(
            name="🪨 Categorie Sterrato (Cat 0–4)",
            overlay=True,
            control=False,
            show=False,
        )
        if overpass_ok and n_pts >= 2:
            if "is_gravel" in df_vis.columns and "gravel_grade" in df_vis.columns:
                is_g_arr = df_vis["is_gravel"].fillna(False).to_numpy(dtype=bool)
                raw_grade_arr = (
                    pd.to_numeric(df_vis["gravel_grade"], errors="coerce")
                    .fillna(-1)
                    .to_numpy(dtype=int)
                )
                grade_arr = np.where(is_g_arr, np.clip(raw_grade_arr, 0, 4), -1)
            else:
                grade_arr = np.full(n_pts, -1, dtype=int)

            # Ogni edge (i-1 -> i) ha lunghezza dist_m[i]: assegnarlo a grade_arr[1:]
            # allinea esattamente la somma dei popup ai km per categoria mostrati in legenda.
            edge_grade = grade_arr[1:]
            ele_col_vis = "ele_smooth" if "ele_smooth" in df_vis.columns else "ele"
            ele_arr = (
                pd.to_numeric(df_vis[ele_col_vis], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if ele_col_vis in df_vis.columns
                else np.zeros(n_pts, dtype=float)
            )
            grad_arr = (
                pd.to_numeric(df_vis["gradient"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if "gradient" in df_vis.columns
                else np.zeros(n_pts, dtype=float)
            )
            has_ele = bool(getattr(self.parent, "has_elevation", False))

            run_start = 0
            for j in range(1, len(edge_grade) + 1):
                if j == len(edge_grade) or edge_grade[j] != edge_grade[run_start]:
                    g_val = int(edge_grade[run_start])
                    g_color, g_label, g_zone, g_desc = GRAVEL_CAT_STYLES.get(g_val, GRAVEL_CAT_STYLES[-1])
                    g_weight = 5 if g_val == -1 else (8 if g_val >= 3 else 7)
                    g_opacity = 0.80 if g_val == -1 else 0.92

                    sub_df = df_vis.iloc[run_start : j + 1]
                    km_s = float(sub_df["cum_dist_km"].iloc[0])
                    km_e = float(sub_df["cum_dist_km"].iloc[-1])
                    seg_km = max(0.0, km_e - km_s)
                    dist_txt = f"{seg_km * 1000:.0f} m" if seg_km < 1.0 else f"{seg_km:.2f} km"

                    if has_ele and seg_km > 0.005:
                        mean_grad = ((ele_arr[j] - ele_arr[run_start]) / (seg_km * 1000.0)) * 100.0
                        max_abs_grad = float(np.max(np.abs(grad_arr[run_start : j + 1])))
                        grad_line = f"Pendenza media: {mean_grad:+.1f}% (picco: {max_abs_grad:.1f}%)<br>"
                    else:
                        grad_line = "Pendenza: N/D<br>"

                    zone_p = ZONE_PRESSURES.get(g_zone, REF_ROAD_PRESSURE_BAR)
                    sub_coords = self._decimate_coords(
                        list(zip(sub_df["lat"], sub_df["lon"])),
                        min_step_m=decimate_step_m,
                    )
                    g_popup = (
                        f"<b>{html.escape(g_label)}</b><br>"
                        f"Zona {g_zone} (rif. {zone_p:.2f} bar)<br>"
                        f"Tratto {km_s:.2f} – {km_e:.2f} km ({dist_txt})<br>"
                        f"{grad_line}"
                        f"<small>{html.escape(g_desc)}</small>"
                    )
                    folium.PolyLine(
                        locations=sub_coords,
                        color=g_color,
                        weight=g_weight,
                        opacity=g_opacity,
                        tooltip=f"{g_label} · km {km_s:.1f}–{km_e:.1f} ({dist_txt})",
                        popup=folium.Popup(g_popup, max_width=290),
                    ).add_to(gravel_layer)

                    run_start = j

        gravel_layer.add_to(m)

        # Layer Vento (direzione dal vento medio, raffiche trattate come scalare di turbolenza)
        grid_cells = self._generate_hybrid_wind_field(step_bici_km=wind_step_km, step_griglia_meteo=0.02, min_wind_speed=5.0)
        wind_arrows_drawn = 0
        wind_arrow_cluster = None

        if grid_cells:
            wind_arrow_cluster = plugins.MarkerCluster(
                name="➤ Vettori Vento (Zoom per rivelare)",
                options={
                    "disableClusteringAtZoom": 13,
                    "spiderfyOnMaxZoom": False,
                    "maxClusterRadius": 200,
                    "showCoverageOnHover": False,
                },
            )

            for cell in grid_cells:
                wind_speed = cell["wind_speed"]
                wind_gusts = cell.get("wind_gusts", wind_speed)
                wind_dir = cell["wind_dir"]
                impatto_frontale = cell["v_frontale"]
                impatto_laterale = cell["v_laterale"]

                gust_factor = wind_gusts / max(wind_speed, 1.0)
                is_turbulent_gust = (wind_gusts >= 30.0) or (gust_factor >= 1.7 and wind_gusts >= 25.0)

                is_headwind = impatto_frontale > t_head
                is_tailwind = impatto_frontale < t_tail
                is_crosswind = abs(impatto_laterale) > t_cross

                if not (is_headwind or is_crosswind or is_tailwind or is_turbulent_gust):
                    continue

                wind_arrows_drawn += 1

                if is_headwind and is_crosswind:
                    alert_impatto, color = "🔴 Contro-Laterale", "rgba(211, 84, 0, 0.95)"
                elif is_tailwind and is_crosswind:
                    alert_impatto, color = "🟢 A Favore-Laterale", "rgba(39, 174, 96, 0.95)"
                elif is_headwind:
                    alert_impatto, color = "🔴 Controvento", "rgba(231, 76, 60, 0.95)"
                elif is_tailwind:
                    alert_impatto, color = "🟢 A Favore", "rgba(46, 204, 113, 0.95)"
                elif is_crosswind:
                    alert_impatto, color = "🟠 Laterale", "rgba(243, 156, 18, 0.95)"
                else:
                    alert_impatto, color = "⚠️ Turbolenza / Raffiche", "rgba(155, 89, 182, 0.95)"

                arrow_angle = (wind_dir + 90) % 360
                arrow_size = int(np.clip(18 + (wind_speed * 0.35), 20, 32))
                tipo_frontale = "Freno Aerodinamico" if impatto_frontale > 0 else "Spinta Aerodinamica"
                direzione_laterale = "da Destra" if impatto_laterale > 0 else "da Sinistra"

                gust_line = (
                    f"<b>⚠️ Raffiche (adirezionali): {wind_gusts:.1f} km/h (G={gust_factor:.1f}x)</b><br>"
                    if is_turbulent_gust
                    else f"Raffiche max: {wind_gusts:.1f} km/h<br>"
                )

                tooltip_html = (
                    f"<b>{alert_impatto}</b><br>"
                    f"Vento medio: {wind_speed:.1f} km/h<br>"
                    f"{gust_line}"
                    f"{tipo_frontale}: {abs(impatto_frontale):.1f} km/h<br>"
                    f"Forza Laterale ({direzione_laterale}): {abs(impatto_laterale):.1f} km/h<br>"
                    f"<small><i>Soglia vento: {exposure_level}/5</i></small>"
                )

                icon_html = f"""
                <div style="
                    width: 32px; height: 32px;
                    display: flex; align-items: center; justify-content: center;
                    transform: rotate({arrow_angle}deg);
                    font-size: {arrow_size}px;
                    color: {color};
                    text-shadow: 1px 1px 3px rgba(0,0,0,0.8);
                    ">
                    ➤
                </div>
                """

                folium.Marker(
                    location=[cell["lat"], cell["lon"]],
                    icon=folium.DivIcon(html=icon_html, icon_anchor=(16, 16)),
                    tooltip=tooltip_html,
                ).add_to(wind_arrow_cluster)

            if wind_arrows_drawn > 0:
                wind_arrow_cluster.add_to(m)

        # Fontanelle lungo il percorso
        for w_stop in self.parent.smart_water_stops:
            folium.Marker(
                [w_stop["lat"], w_stop["lon"]],
                tooltip=f"🚰 Fontana (km {w_stop['km_ref']})",
                icon=folium.Icon(color="blue", icon="tint", prefix="fa"),
            ).add_to(m)

        folium.LayerControl().add_to(m)
        valid_bounds = df_vis[["lat", "lon"]].replace([np.inf, -np.inf], np.nan).dropna()
        if not valid_bounds.empty:
            lat_min, lat_max = float(valid_bounds["lat"].min()), float(valid_bounds["lat"].max())
            lon_min, lon_max = float(valid_bounds["lon"].min()), float(valid_bounds["lon"].max())
            if lat_min == lat_max and lon_min == lon_max:
                m.location = [lat_min, lon_min]
                m.options["zoom"] = 14
            else:
                m.fit_bounds([[lat_min, lon_min], [lat_max, lon_max]], padding=(35, 35), max_zoom=15)

        legend_items = [
            key for key, _ in sorted(used_legend.items(), key=lambda kv: (-kv[1], kv[0][1]))
        ]
        map_var = m.get_name()
        weather_var = weather_layer.get_name()
        gravel_var = gravel_layer.get_name()
        wind_var = (
            wind_arrow_cluster.get_name()
            if (wind_arrow_cluster is not None and wind_arrows_drawn > 0)
            else None
        )
        wind_js_ref = wind_var if wind_var else "null"

        gravel_legend_inner = self._build_gravel_legend_inner(
            getattr(self.parent, "terrain_summary", {}),
            overpass_ok=overpass_ok,
        )
        legend_html = self._build_map_legend_html(
            legend_items,
            has_wind_arrows=(wind_arrows_drawn > 0),
            has_winter=has_winter_seg,
            has_summer=has_summer_seg,
            compact=compact_legend,
            gravel_legend_inner=gravel_legend_inner,
            id_prefix=map_var,
        )
        m.get_root().html.add_child(folium.Element(legend_html))

        btn_font = "11px" if compact_legend else "12px"
        btn_pad = "4px 9px" if compact_legend else "5px 12px"
        gravel_disabled_attr = (
            ' disabled title="Dati sterrati non disponibili (Overpass offline)"'
            if not overpass_ok
            else ""
        )
        gravel_btn_label = "🪨 Sterrati (N/D)" if not overpass_ok else "🪨 Sterrati"
        gravel_btn_color = "#9ca3af" if not overpass_ok else "#374151"
        gravel_btn_cursor = "not-allowed" if not overpass_ok else "pointer"

        toggle_html = (
            '<div onclick="event.stopPropagation();" onmousedown="event.stopPropagation();" '
            'ondblclick="event.stopPropagation();" onwheel="event.stopPropagation();" '
            'ontouchstart="event.stopPropagation();" ontouchmove="event.stopPropagation();" '
            'style="position:fixed;top:10px;left:50%;transform:translateX(-50%);z-index:9999;'
            'display:inline-flex;align-items:center;gap:2px;padding:3px;'
            'background:rgba(255,255,255,0.95);backdrop-filter:blur(4px);'
            'border:1px solid rgba(0,0,0,0.18);border-radius:999px;'
            'box-shadow:0 2px 8px rgba(0,0,0,0.18);white-space:nowrap;'
            'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">'
            f'<button id="{map_var}-btn-meteo" type="button" aria-pressed="true" '
            f'style="border:none;border-radius:999px;padding:{btn_pad};font-size:{btn_font};'
            'font-weight:700;background:#1f2937;color:#ffffff;cursor:pointer;">'
            '🌦️ Meteo</button>'
            f'<button id="{map_var}-btn-gravel" type="button" aria-pressed="false"{gravel_disabled_attr} '
            f'style="border:none;border-radius:999px;padding:{btn_pad};font-size:{btn_font};'
            f'font-weight:500;background:transparent;color:{gravel_btn_color};cursor:{gravel_btn_cursor};">'
            f'{gravel_btn_label}</button>'
            '</div>'
        )
        m.get_root().html.add_child(folium.Element(toggle_html))

        wind_ready_expr = (
            f" && typeof {wind_var} !== 'undefined' && {wind_var}"
            if wind_var
            else ""
        )

        # JS puro (senza tag <script>): Folium lo appende dentro il proprio blocco <script>.
        # Inizializzato su DOMContentLoaded + check per evitare che giri prima di `var map_...`.
        toggle_js = f"""
        (function() {{
            var attempts = 0;
            function initToggle() {{
                var m = (typeof {map_var} !== "undefined") ? {map_var} : null;
                var weatherLayer = (typeof {weather_var} !== "undefined") ? {weather_var} : null;
                var gravelLayer = (typeof {gravel_var} !== "undefined") ? {gravel_var} : null;
                var ready = Boolean(m && weatherLayer && gravelLayer{wind_ready_expr});
                if (!ready) {{
                    if (++attempts < 40) {{
                        setTimeout(initToggle, 50);
                    }}
                    return;
                }}

                var btnMeteo = document.getElementById("{map_var}-btn-meteo");
                var btnGravel = document.getElementById("{map_var}-btn-gravel");
                var legMeteo = document.getElementById("{map_var}-legend-meteo");
                var legGravel = document.getElementById("{map_var}-legend-gravel");
                var legTitle = document.getElementById("{map_var}-legend-title");
                if (!btnMeteo || !btnGravel) {{
                    if (++attempts < 40) {{
                        setTimeout(initToggle, 50);
                    }}
                    return;
                }}

                var windLayer = {wind_js_ref};
                var currentMode = "meteo";
                var windVisibleInMeteo = windLayer ? m.hasLayer(windLayer) : false;

                function setMode(mode) {{
                    var showGravel = (mode === "gravel");
                    var targetMode = showGravel ? "gravel" : "meteo";
                    if (targetMode === currentMode) {{
                        return;
                    }}

                    if (showGravel) {{
                        if (windLayer) {{
                            windVisibleInMeteo = m.hasLayer(windLayer);
                            if (windVisibleInMeteo) m.removeLayer(windLayer);
                        }}
                        if (m.hasLayer(weatherLayer)) m.removeLayer(weatherLayer);
                        if (!m.hasLayer(gravelLayer)) m.addLayer(gravelLayer);
                    }} else {{
                        if (m.hasLayer(gravelLayer)) m.removeLayer(gravelLayer);
                        if (!m.hasLayer(weatherLayer)) m.addLayer(weatherLayer);
                        if (windLayer && windVisibleInMeteo && !m.hasLayer(windLayer)) {{
                            m.addLayer(windLayer);
                        }}
                    }}
                    currentMode = targetMode;

                    btnMeteo.setAttribute("aria-pressed", showGravel ? "false" : "true");
                    btnGravel.setAttribute("aria-pressed", showGravel ? "true" : "false");
                    btnMeteo.style.background = showGravel ? "transparent" : "#1f2937";
                    btnMeteo.style.color = showGravel ? "#374151" : "#ffffff";
                    btnMeteo.style.fontWeight = showGravel ? "500" : "700";
                    if (!btnGravel.disabled) {{
                        btnGravel.style.background = showGravel ? "#1f2937" : "transparent";
                        btnGravel.style.color = showGravel ? "#ffffff" : "#374151";
                        btnGravel.style.fontWeight = showGravel ? "700" : "500";
                    }}

                    if (legMeteo) legMeteo.style.display = showGravel ? "none" : "block";
                    if (legGravel) legGravel.style.display = showGravel ? "block" : "none";
                    if (legTitle) legTitle.textContent = showGravel ? "Categorie fondo" : "Legenda tracciato";
                }}

                btnMeteo.addEventListener("click", function() {{ setMode("meteo"); }});
                if (!btnGravel.disabled) {{
                    btnGravel.addEventListener("click", function() {{ setMode("gravel"); }});
                }}
            }}

            if (document.readyState === "loading") {{
                document.addEventListener("DOMContentLoaded", initToggle);
            }} else {{
                initToggle();
            }}
        }})();
        """
        m.get_root().script.add_child(folium.Element(toggle_js))
        return m
