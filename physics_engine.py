from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class ModelConfig:
    """Soglie fisiche ed empiriche calibrate per Pianura Padana e Prealpi."""
    delta_t_rad_max_c: float = 1.8
    rad_attenuation_wm2: float = 50.0
    frost_margin_c: float = 0.3
    max_frost_wind_ms: float = 3.3

    rain_window_hours: int = 18
    rain_decay_tau_hours: float = 12.0
    snowmelt_window_hours: int = 12
    snowmelt_decay_tau_hours: float = 8.0
    w_road_crit_idx: float = 0.30
    soil_moisture_crit_0_1cm: float = 0.32
    soil_moisture_crit_1_3cm: float = 0.35
    soil_waterlogging_crit: float = 0.38

    fog_visibility_m: float = 800.0

    bridge_temp_penalty_c: float = 1.8
    shade_temp_penalty_max_c: float = 1.6

    default_bike_speed_kmh: float = 20.0
    wet_cold_rh_pct: float = 90.0
    wet_cold_temp_max_c: float = 5.0
    wet_cold_penalty_c: float = -1.5

VALID_ALERT_CODES = frozenset({
    "FREEZING_RAIN",
    "BLACK_ICE",
    "FREEZING_FOG",
    "EVAP_FREEZE",
    "FROST",
    "AIR_FREEZE_RISK",
    "DENSE_FOG",
    "THAW_MUD",
    "EXTREME_COLD",
    "SEVERE_WINDCHILL",
    "COLD_DAMP",
    "SAFE",
})

class WinterPhysicsEngine:
    """
    Motore vettorizzato per la stima di brina, ghiaccio nero, galaverna,
    gelicidio e wind chill ciclistico su serie orarie meteo.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.cfg = config if config is not None else ModelConfig()

    @staticmethod
    def _causal_exp_decay(series: pd.Series, tau_hours: float, window_hours: int) -> np.ndarray:
        vals = series.fillna(0.0).to_numpy(dtype=np.float64)
        lags = np.arange(window_hours + 1, dtype=np.float64)
        kernel = np.exp(-lags / max(tau_hours, 1e-6))
        return np.convolve(vals, kernel, mode="full")[: len(vals)]

    @staticmethod
    def _normalize_surface_series(df: pd.DataFrame) -> pd.Series:
        if "surface_type" not in df.columns:
            return pd.Series("asphalt", index=df.index, dtype="string")

        s = df["surface_type"].fillna("asphalt").astype(str).str.strip().str.lower()
        gravel_tokens = {
            "gravel", "dirt", "earth", "unpaved", "compacted", "fine_gravel",
            "path", "singletrack", "track", "grass", "mud", "sand", "b", "c", "sterrato"
        }
        return pd.Series(
            np.where(s.isin(gravel_tokens), "gravel", "asphalt"),
            index=df.index,
            dtype="string"
        )

    def compute_thermo_metrics(self, df: pd.DataFrame, bike_speed_kmh: Optional[float] = None) -> pd.DataFrame:
        out = df.copy()
        speed_kmh = bike_speed_kmh if bike_speed_kmh is not None else self.cfg.default_bike_speed_kmh

        t_air = out["temp_2m_c"].to_numpy(dtype=np.float64)
        t_dew = out["dew_point_2m_c"].to_numpy(dtype=np.float64)
        t_wb = out["wet_bulb_2m_c"].to_numpy(dtype=np.float64)
        rh = out["relative_humidity_pct"].to_numpy(dtype=np.float64)
        t_soil0 = out["soil_temp_0cm_c"].to_numpy(dtype=np.float64)
        sw_rad = out["shortwave_rad_wm2"].fillna(0.0).to_numpy(dtype=np.float64)
        clouds_low = out["cloud_cover_low_pct"].fillna(50.0).to_numpy(dtype=np.float64)
        wind_ms = out["wind_speed_10m_ms"].fillna(0.0).to_numpy(dtype=np.float64)
        wind_dir = out["wind_direction_10m_deg"].fillna(0.0).to_numpy(dtype=np.float64)
        is_day = out["is_day_flag"].fillna(False).to_numpy(dtype=bool)

        e_hpa = 6.1078 * np.exp((17.27 * t_dew) / (t_dew + 237.3))
        e_hpa = np.maximum(e_hpa, 1e-6)
        ln_ratio = np.log(e_hpa / 6.1078)
        frost_point = (265.5 * ln_ratio) / (21.8745584 - ln_ratio)
        frost_point = np.where(t_dew < 0.0, frost_point, t_dew)

        rad_factor = np.where(
            ~is_day,
            1.0,
            np.clip(1.0 - (sw_rad / self.cfg.rad_attenuation_wm2), 0.0, 1.0)
        )
        sky_clear_factor = np.clip(1.0 - (clouds_low / 100.0), 0.0, 1.0)
        calm_wind_factor = np.exp(-np.maximum(wind_ms, 0.0) / 2.5)

        delta_t_rad = self.cfg.delta_t_rad_max_c * rad_factor * sky_clear_factor * calm_wind_factor
        t_surf_eff = t_soil0 - delta_t_rad

        t_surf_series = pd.Series(t_surf_eff, index=out.index)
        t_surf_tendency = t_surf_series.diff().fillna(0.0).to_numpy(dtype=np.float64)

        evap_freeze_flag = (t_wb <= 0.0) & (t_air > 0.0)

        if "track_bearing_deg" in out.columns and out["track_bearing_deg"].notna().any():
            bearing = out["track_bearing_deg"].to_numpy(dtype=np.float64)
            theta_rad = np.radians(wind_dir - bearing)
            headwind_calc = wind_ms * np.cos(theta_rad)
            headwind_ms = np.where(np.isnan(bearing), 0.5 * wind_ms, headwind_calc)
        else:
            headwind_ms = 0.5 * wind_ms

        if "instant_speed_kmh" in out.columns and out["instant_speed_kmh"].notna().any():
            bike_v = out["instant_speed_kmh"].fillna(speed_kmh).to_numpy(dtype=np.float64)
        else:
            bike_v = np.full_like(t_air, speed_kmh, dtype=np.float64)

        v_eff_kmh = np.maximum(bike_v + (headwind_ms * 3.6), 4.8)
        v_pow = v_eff_kmh ** 0.16
        wet_penalty = np.where(
            (rh >= self.cfg.wet_cold_rh_pct) & (t_air <= self.cfg.wet_cold_temp_max_c),
            self.cfg.wet_cold_penalty_c,
            0.0
        )
        wind_chill = 13.12 + 0.6215 * t_air - 11.37 * v_pow + 0.3965 * t_air * v_pow + wet_penalty

        out["frost_point_c"] = frost_point
        out["delta_t_rad_c"] = delta_t_rad
        out["t_surf_eff_c"] = t_surf_eff
        out["t_surf_tendency_c_h"] = t_surf_tendency
        out["evap_freeze_risk_flag"] = evap_freeze_flag.astype(bool)
        out["headwind_ms"] = headwind_ms
        out["wind_chill_bike_c"] = wind_chill

        return out

    def compute_hydro_memory(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        rain = out["rain_mm"].fillna(0.0)
        snow_depth = out["snow_depth_m"].fillna(0.0)
        t_air = out["temp_2m_c"].fillna(0.0)
        sw_rad = out["shortwave_rad_wm2"].fillna(0.0)
        evap = out["evapotranspiration_mm"].fillna(0.0)
        vpd = out["vpd_kpa"].fillna(0.1).to_numpy(dtype=np.float64)
        sm_0_1 = out["soil_moisture_0_1cm_m3m3"].fillna(0.20).to_numpy(dtype=np.float64)
        sm_1_3 = out["soil_moisture_1_3cm_m3m3"].fillna(0.20).to_numpy(dtype=np.float64)

        rain_mem = self._causal_exp_decay(rain, self.cfg.rain_decay_tau_hours, self.cfg.rain_window_hours)

        has_snow = snow_depth.to_numpy(dtype=np.float64) > 0.002
        radiative_thermal_melt = np.where(
            has_snow,
            np.maximum(0.0, 0.25 * np.maximum(0.0, t_air.to_numpy()) + 0.003 * np.maximum(0.0, sw_rad.to_numpy() - 100.0)),
            0.0
        )
        snow_loss_mm = np.maximum(0.0, -snow_depth.diff().fillna(0.0).to_numpy(dtype=np.float64) * 100.0)
        hourly_melt_mm = np.maximum(radiative_thermal_melt, snow_loss_mm)
        snowmelt_proxy = self._causal_exp_decay(
            pd.Series(hourly_melt_mm, index=out.index),
            self.cfg.snowmelt_decay_tau_hours,
            self.cfg.snowmelt_window_hours
        )

        vpd_efficiency = np.clip(vpd / 0.25, 0.05, 1.5)
        effective_evap = pd.Series(evap.to_numpy(dtype=np.float64) * vpd_efficiency, index=out.index)
        evap_mem = self._causal_exp_decay(effective_evap, self.cfg.rain_decay_tau_hours, self.cfg.rain_window_hours)

        soil_saturated = (
            (sm_0_1 >= self.cfg.soil_moisture_crit_0_1cm) |
            (sm_1_3 >= self.cfg.soil_moisture_crit_1_3cm)
        )

        net_water_mm = np.maximum(0.0, rain_mem + snowmelt_proxy - (1.4 * evap_mem))
        w_road_idx = 1.0 - np.exp(-net_water_mm / 1.5)

        out["rain_mem_mm"] = rain_mem
        out["snowmelt_proxy_mm"] = snowmelt_proxy
        out["w_road_idx"] = np.clip(w_road_idx, 0.0, 1.0)
        out["soil_saturated_flag"] = soil_saturated.astype(bool)

        return out

    def apply_microclimate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        if "is_bridge_flag" not in out.columns:
            out["is_bridge_flag"] = False
        if "is_shaded_flag" not in out.columns:
            out["is_shaded_flag"] = False

        surface_norm = self._normalize_surface_series(out)
        out["surface_type"] = surface_norm

        is_bridge = out["is_bridge_flag"].fillna(False).to_numpy(dtype=bool)
        is_shaded = out["is_shaded_flag"].fillna(False).to_numpy(dtype=bool)
        is_day = out["is_day_flag"].fillna(False).to_numpy(dtype=bool)

        sw_rad = out["shortwave_rad_wm2"].fillna(0.0).to_numpy(dtype=np.float64)

        diff_raw = out["diffuse_rad_wm2"].to_numpy(dtype=np.float64)
        diff_rad = np.where(np.isnan(diff_raw), sw_rad * 0.4, diff_raw)

        dir_col = "direct_radiation" if "direct_radiation" in out.columns else "direct_rad_wm2"
        dir_raw = out[dir_col].to_numpy(dtype=np.float64)
        dir_rad = np.where(np.isnan(dir_raw), np.maximum(0.0, sw_rad - diff_rad), dir_raw)

        t_surf_eff = out["t_surf_eff_c"].to_numpy(dtype=np.float64)
        t_soil6_raw = out["soil_temp_6cm_c"].to_numpy(dtype=np.float64)
        t_soil6 = np.where(np.isnan(t_soil6_raw), t_surf_eff, t_soil6_raw)

        clouds_low = out["cloud_cover_low_pct"].fillna(50.0).to_numpy(dtype=np.float64)

        available_rad = np.where(is_shaded, diff_rad, sw_rad)

        rad_regime = 0.6 + 0.4 * np.clip(1.0 - (clouds_low / 100.0), 0.0, 1.0)
        bridge_cooling = np.where(is_bridge, self.cfg.bridge_temp_penalty_c * rad_regime, 0.0)

        shade_cooling = np.where(
            is_shaded & is_day,
            np.clip((dir_rad / 350.0) * self.cfg.shade_temp_penalty_max_c, 0.0, self.cfg.shade_temp_penalty_max_c),
            0.0
        )

        t_surf_local = t_surf_eff - bridge_cooling - shade_cooling

        w_road = out["w_road_idx"].to_numpy(dtype=np.float64)
        soil_sat = out["soil_saturated_flag"].to_numpy(dtype=bool)
        if "is_gravel_flag" in out.columns:
            is_gravel = out["is_gravel_flag"].fillna(False).to_numpy(dtype=bool) | (surface_norm == "gravel").to_numpy(dtype=bool)
        else:
            is_gravel = (surface_norm == "gravel").to_numpy(dtype=bool)

        thaw_mud_risk = (
            is_gravel &
            (t_surf_local > 0.5) &
            (t_soil6 <= 0.0) &
            (soil_sat | (w_road >= 0.30))
        )

        out["available_rad_wm2"] = available_rad
        out["t_surf_local_c"] = t_surf_local
        out["thaw_mud_risk_flag"] = thaw_mud_risk.astype(bool)

        return out

    def generate_alerts(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        t_air = out["temp_2m_c"].to_numpy(dtype=np.float64)
        t_surf = out["t_surf_local_c"].to_numpy(dtype=np.float64)
        t_frost = out["frost_point_c"].to_numpy(dtype=np.float64)
        t_wc = out["wind_chill_bike_c"].to_numpy(dtype=np.float64)
        wind_ms = out["wind_speed_10m_ms"].fillna(0.0).to_numpy(dtype=np.float64)
        rain_mm = out["rain_mm"].fillna(0.0).to_numpy(dtype=np.float64)
        vis_m = out["visibility_m"].fillna(10000.0).to_numpy(dtype=np.float64)
        wcode = out["weather_code"].fillna(0).to_numpy(dtype=np.int32)

        w_road = out["w_road_idx"].to_numpy(dtype=np.float64)
        soil_sat = out["soil_saturated_flag"].to_numpy(dtype=bool)
        evap_freeze = out["evap_freeze_risk_flag"].to_numpy(dtype=bool)
        thaw_mud = out["thaw_mud_risk_flag"].to_numpy(dtype=bool)
        is_bridge = out["is_bridge_flag"].to_numpy(dtype=bool)
        is_shaded = out["is_shaded_flag"].to_numpy(dtype=bool)
        surface_norm = self._normalize_surface_series(out)
        is_gravel_norm = (surface_norm == "gravel").to_numpy(dtype=bool)
        if "is_gravel_flag" in out.columns:
            is_gravel = out["is_gravel_flag"].fillna(False).to_numpy(dtype=bool) | is_gravel_norm
        else:
            is_gravel = is_gravel_norm

        cond_freezing_rain = np.isin(wcode, [56, 57, 66, 67]) | ((rain_mm > 0.1) & (t_air <= 0.5))

        t_dew = out["dew_point_2m_c"].to_numpy(dtype=np.float64)
        clouds_low = out["cloud_cover_low_pct"].fillna(50.0).to_numpy(dtype=np.float64)
        sw_rad = out["shortwave_rad_wm2"].fillna(0.0).to_numpy(dtype=np.float64)
        dew_spread = t_air - t_dew

        fog_raw = ((vis_m > 0.0) & (vis_m < self.cfg.fog_visibility_m)) | (
            np.isin(wcode, [45, 48]) & ((vis_m <= 0.0) | (vis_m < 2000.0))
        )
        fog_thermo_ok = (dew_spread <= 2.2) & ~((clouds_low < 15.0) & (sw_rad > 120.0))
        fog_signal = fog_raw & fog_thermo_ok
        cond_freezing_fog = fog_signal & (t_air <= 0.0)
        cond_dense_fog = fog_signal & (t_air > 0.0)

        sm_0_1 = out["soil_moisture_0_1cm_m3m3"].to_numpy(dtype=np.float64)
        sm_1_3 = out["soil_moisture_1_3cm_m3m3"].to_numpy(dtype=np.float64) if "soil_moisture_1_3cm_m3m3" in out.columns else sm_0_1
        soil_waterlogged = (sm_0_1 >= self.cfg.soil_waterlogging_crit) | (sm_1_3 >= (self.cfg.soil_waterlogging_crit + 0.02))

        cond_wet_black_ice = (w_road >= self.cfg.w_road_crit_idx) & (t_surf <= 0.0)
        cond_seepage_ice = soil_waterlogged & (t_surf <= 0.0)
        cond_gravel_ice = is_gravel & soil_sat & (t_surf <= 0.0)

        cond_black_ice = cond_wet_black_ice | cond_seepage_ice | cond_gravel_ice
        out["gravel_only_ice"] = cond_gravel_ice & ~(cond_wet_black_ice | cond_seepage_ice)
        cond_evap_freeze = evap_freeze & ((w_road >= self.cfg.w_road_crit_idx) | (rain_mm > 0.0))

        cond_frost = (t_surf <= 0.0) & (t_surf <= (t_frost + self.cfg.frost_margin_c)) & (wind_ms <= self.cfg.max_frost_wind_ms)
        cond_air_freeze = (
            (t_air <= 0.0)
            & (dew_spread <= 1.2)
            & (soil_sat | (w_road >= self.cfg.w_road_crit_idx) | is_gravel | np.isin(wcode, [45, 48]))
        )
        cond_extreme_cold = t_wc <= -10.0
        cond_severe_wc = t_wc <= -5.0

        cond_cold_damp = (
            (t_wc <= 0.0) |
            ((t_surf <= 1.5) & ((w_road >= 0.25) | is_bridge | is_shaded))
        )

        conditions = [
            cond_freezing_rain,   # 0 -> lv 4
            cond_black_ice,       # 1 -> lv 3
            cond_freezing_fog,    # 2 -> lv 3
            cond_evap_freeze,     # 3 -> lv 3
            cond_frost,           # 4 -> lv 3
            cond_air_freeze,      # 5 -> lv 3
            cond_dense_fog,       # 6 -> lv 2
            thaw_mud,             # 7 -> lv 2
            cond_extreme_cold,    # 8 -> lv 2
            cond_severe_wc,       # 9 -> lv 2
            cond_cold_damp,       # 10 -> lv 1
        ]
        levels = [4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1]
        codes = [
            "FREEZING_RAIN",      # 0
            "BLACK_ICE",          # 1
            "FREEZING_FOG",       # 2
            "EVAP_FREEZE",        # 3
            "FROST",              # 4
            "AIR_FREEZE_RISK",    # 5
            "DENSE_FOG",          # 6
            "THAW_MUD",           # 7
            "EXTREME_COLD",       # 8
            "SEVERE_WINDCHILL",   # 9
            "COLD_DAMP",          # 10
        ]

        assert len(conditions) == len(levels) == len(codes), "Disallineamento liste allarmi!"
        assert (set(codes) | {"SAFE"}) == VALID_ALERT_CODES, "Disallineamento con VALID_ALERT_CODES!"

        out["alert_level"] = np.select(conditions, levels, default=0).astype(np.int8)
        out["alert_code"] = pd.Series(np.select(conditions, codes, default="SAFE"), index=out.index, dtype="string")

        messages = np.full(len(out), "Fondo asciutto o temperatura sopra soglia critica.", dtype=object)

        for idx in range(len(out)):
            code = out["alert_code"].iloc[idx]
            ts = t_surf[idx]
            wc = t_wc[idx]
            wr = w_road[idx]

            if code == "FREEZING_RAIN":
                messages[idx] = f"GELICIDIO: Pioggia sopraffusa con aria a {t_air[idx]:.1f}°C. Formazione immediata di ghiaccio vitreo."
            elif code == "BLACK_ICE":
                if wr >= self.cfg.w_road_crit_idx:
                    messages[idx] = (
                        f"GHIACCIO NERO DIFFUSO: Asfalto bagnato con suolo a {ts:.1f}°C. "
                        "Rischio lastre invisibili su tutta la carreggiata: guida fluida senza pieghe o frenate brusche."
                    )
                elif bool(out["gravel_only_ice"].iloc[idx]):
                    messages[idx] = (
                        f"GHIACCIO NEI TRATTI STERRATI (Suolo a {ts:.1f}°C): "
                        "Possibili solchi gelati e pozzanghere ghiacciate nei segmenti non asfaltati del settore (asfalto regolare)."
                    )
                else:
                    messages[idx] = (
                        f"GHIACCIO A BORDI STRADA E IN OMBRA: Terreno saturo d'acqua con asfalto a {ts:.1f}°C. "
                        "Possibili rigagnoli gelati vicino a fossi, pareti rocciose e ponticelli."
                    )
            elif code == "FREEZING_FOG":
                messages[idx] = f"GALAVERNA: Nebbia sopraffusa (vis. {int(vis_m[idx])}m) con aria a {t_air[idx]:.1f}°C. Deposito ghiaccio su asfalto e occhiali."
            elif code == "EVAP_FREEZE":
                messages[idx] = f"RIGELO EVAPORATIVO: Aria a {t_air[idx]:.1f}°C ma bulbo umido <= 0°C su fondo bagnato. Congelamento attivo."
            elif code == "FROST":
                messages[idx] = f"BRINA DA IRRAGGIAMENTO: Suolo a {ts:.1f}°C (Tf={t_frost[idx]:.1f}°C). Scivolosità su strisce, ponti e ombra."
            elif code == "AIR_FREEZE_RISK":
                messages[idx] = (
                    f"RISCHIO GHIACCIO / GALAVERNA (Aria {t_air[idx]:.1f}°C, Suolo modello {ts:.1f}°C): "
                    "Aria sottozero quasi satura su fondo umido/esposto. Possibili pozzanghere gelate, brina su ponti e ombre."
                )
            elif code == "DENSE_FOG":
                messages[idx] = f"NEBBIA FITTA: Visibilità ridotta ({int(vis_m[idx])}m) con aria a {t_air[idx]:.1f}°C. Accendere luci e attenzione a fondo umido."
            elif code == "THAW_MUD":
                messages[idx] = f"DISGELO SUPERFICIALE GRAVEL: Strato superiore fangoso (suolo {ts:.1f}°C) su base ancora gelata."
            elif code == "EXTREME_COLD":
                messages[idx] = f"FREDDO ESTREMO IN SELLA: Wind chill a {wc:.1f}°C. Alto rischio perdita sensibilità dita."
            elif code == "SEVERE_WINDCHILL":
                messages[idx] = f"RAFFREDDAMENTO INTENSO: Wind chill in sella a {wc:.1f}°C. Proteggere estremità."
            elif code == "COLD_DAMP":
                if ts <= 1.5 and (wr >= 0.25 or is_bridge[idx] or is_shaded[idx]):
                    messages[idx] = f"FONDO VICINO A 0°C: Suolo a {ts:.1f}°C su tratto umido/esposto. Attenzione su ponti e ombra."
                else:
                    messages[idx] = f"ARIA FREDDA IN SELLA: Wind chill a {wc:.1f}°C (suolo {ts:.1f}°C). Proteggere estremità."

        out["alert_message"] = pd.Series(messages, index=out.index, dtype="string")
        return out

    def evaluate(self, df: pd.DataFrame, bike_speed_kmh: Optional[float] = None) -> pd.DataFrame:
        step2 = self.compute_thermo_metrics(df, bike_speed_kmh=bike_speed_kmh)
        step3 = self.compute_hydro_memory(step2)
        step4 = self.apply_microclimate(step3)
        step5 = self.generate_alerts(step4)
        return step5


def _pick_model_series(hourly_df: pd.DataFrame, var_name: str, default_val: float = np.nan) -> pd.Series:
    candidates = [
        f"{var_name}_italia_meteo_arpae_icon_2i",
        f"{var_name}_icon_d2",
        f"{var_name}_best_match",
        var_name,
    ]
    out = pd.Series(np.nan, index=hourly_df.index, dtype=np.float64)
    for col in candidates:
        if col in hourly_df.columns:
            s = pd.to_numeric(hourly_df[col], errors="coerce")
            out = out.fillna(s)
    if not np.isnan(default_val):
        out = out.fillna(default_val)
    return out


def prepare_icon2i_dataframe(
    hourly_df: pd.DataFrame,
    elevation_delta_m: float = 0.0,
    track_bearing_deg: float = np.nan,
    instant_speed_kmh: float = 20.0,
    surface_type: str = "asphalt",
    is_bridge: bool = False,
    is_shaded: bool = False,
    is_gravel: bool = False,
) -> pd.DataFrame:
    df_norm = pd.DataFrame(index=hourly_df.index)
    df_norm["timestamp"] = pd.to_datetime(hourly_df["time"], utc=True)

    if "temperature_2m_italia_meteo_arpae_icon_2i" in hourly_df.columns:
        has_2i = hourly_df["temperature_2m_italia_meteo_arpae_icon_2i"].notna()
        df_norm["model_source"] = pd.Series(np.where(has_2i, "icon_2i", "fallback"), index=hourly_df.index, dtype="string")
    else:
        df_norm["model_source"] = pd.Series("icon_2i_or_fallback", index=hourly_df.index, dtype="string")

    sw_rad = _pick_model_series(hourly_df, "shortwave_radiation", default_val=0.0)
    wind_kmh = _pick_model_series(hourly_df, "wind_speed_10m", default_val=0.0)
    precip_raw = _pick_model_series(hourly_df, "precipitation", default_val=0.0)

    is_inversion = (
        (elevation_delta_m < 0)
        & (sw_rad < 50.0)
        & (wind_kmh < 15.0)
        & (precip_raw < 0.5)
    )
    effective_lapse = np.where(is_inversion, 0.0, 6.5)
    dew_lapse = np.where(is_inversion, 0.0, 2.0)

    lapse_corr_c = (elevation_delta_m / 1000.0) * effective_lapse
    dew_lapse_corr_c = (elevation_delta_m / 1000.0) * dew_lapse

    t_air = _pick_model_series(hourly_df, "temperature_2m") - lapse_corr_c
    t_dew = pd.Series(
        np.minimum(_pick_model_series(hourly_df, "dew_point_2m") - dew_lapse_corr_c, t_air),
        index=hourly_df.index,
        dtype=np.float64,
    )

    rh_raw = _pick_model_series(hourly_df, "relative_humidity_2m", default_val=75.0)
    vpd_raw = _pick_model_series(hourly_df, "vapour_pressure_deficit", default_val=0.2)

    es_t = np.exp((17.27 * t_air) / (t_air + 237.3))
    es_td = np.exp((17.27 * t_dew) / (t_dew + 237.3))
    rh_adj = pd.Series(
        np.clip(100.0 * es_td / np.maximum(es_t, 1e-6), 0.0, 100.0),
        index=hourly_df.index,
        dtype=np.float64,
    ).fillna(rh_raw)
    vpd_adj = pd.Series(
        np.maximum(0.0, (6.1078 * (es_t - es_td)) / 10.0),
        index=hourly_df.index,
        dtype=np.float64,
    ).fillna(vpd_raw)

    # Bulbo umido (Stull 2011) coerente con T e RH corrette, vincolato a Td <= Twb <= T
    t_wb_stull = (
        t_air * np.arctan(0.151977 * np.sqrt(rh_adj + 8.313659))
        + np.arctan(t_air + rh_adj)
        - np.arctan(rh_adj - 1.676331)
        + 0.00391838 * (rh_adj ** 1.5) * np.arctan(0.023101 * rh_adj)
        - 4.686035
    )
    t_wb = pd.Series(
        np.where(t_dew.notna(), np.maximum(np.minimum(t_wb_stull, t_air), t_dew), np.minimum(t_wb_stull, t_air)),
        index=hourly_df.index,
        dtype=np.float64,
    ).fillna(t_air - (t_air - t_dew) / 3.0)

    t_soil0 = _pick_model_series(hourly_df, "soil_temperature_0cm")
    t_soil0 = t_soil0.fillna(_pick_model_series(hourly_df, "surface_temperature")) - lapse_corr_c

    t_soil6 = _pick_model_series(hourly_df, "soil_temperature_6cm")
    t_soil6 = t_soil6.fillna(_pick_model_series(hourly_df, "soil_temperature_0_to_7cm")) - lapse_corr_c

    sm_0_1 = _pick_model_series(hourly_df, "soil_moisture_0_to_1cm")
    sm_0_1 = sm_0_1.fillna(_pick_model_series(hourly_df, "soil_moisture_0_to_7cm", default_val=0.20))

    sm_1_3 = _pick_model_series(hourly_df, "soil_moisture_1_to_3cm").fillna(sm_0_1)

    diff_rad = _pick_model_series(hourly_df, "diffuse_radiation").fillna(sw_rad * 0.4)
    dir_rad = _pick_model_series(hourly_df, "direct_radiation").fillna(np.maximum(0.0, sw_rad - diff_rad))

    wind_ms = wind_kmh / 3.6
    gusts_ms = _pick_model_series(hourly_df, "wind_gusts_10m", default_val=0.0) / 3.6
    wind_dir = _pick_model_series(hourly_df, "wind_direction_10m", default_val=0.0)

    snowfall_cm = _pick_model_series(hourly_df, "snowfall", default_val=0.0)
    rain_raw = _pick_model_series(hourly_df, "rain")
    rain_fallback = pd.Series(
        np.where(snowfall_cm > 0.0, 0.0, precip_raw),
        index=hourly_df.index,
        dtype=np.float64,
    )
    rain_mm = rain_raw.fillna(rain_fallback)

    df_norm["is_day_flag"] = _pick_model_series(hourly_df, "is_day", default_val=1.0).astype(bool)
    df_norm["temp_2m_c"] = t_air
    df_norm["dew_point_2m_c"] = t_dew
    df_norm["wet_bulb_2m_c"] = t_wb
    df_norm["relative_humidity_pct"] = rh_adj
    df_norm["soil_temp_0cm_c"] = t_soil0
    df_norm["soil_temp_6cm_c"] = t_soil6
    df_norm["soil_moisture_0_1cm_m3m3"] = sm_0_1
    df_norm["soil_moisture_1_3cm_m3m3"] = sm_1_3
    df_norm["shortwave_rad_wm2"] = sw_rad
    df_norm["direct_rad_wm2"] = dir_rad
    df_norm["diffuse_rad_wm2"] = diff_rad
    df_norm["cloud_cover_low_pct"] = _pick_model_series(hourly_df, "cloud_cover_low", default_val=50.0)
    df_norm["wind_speed_10m_ms"] = wind_ms
    df_norm["wind_direction_10m_deg"] = wind_dir
    df_norm["wind_gusts_10m_ms"] = gusts_ms
    df_norm["rain_mm"] = rain_mm
    df_norm["snowfall_cm"] = snowfall_cm
    df_norm["snow_depth_m"] = _pick_model_series(hourly_df, "snow_depth", default_val=0.0)
    df_norm["visibility_m"] = _pick_model_series(hourly_df, "visibility", default_val=10000.0)
    df_norm["weather_code"] = _pick_model_series(hourly_df, "weather_code", default_val=0.0).astype(np.int32)
    df_norm["evapotranspiration_mm"] = _pick_model_series(hourly_df, "evapotranspiration", default_val=0.0)
    df_norm["vpd_kpa"] = vpd_adj

    df_norm["track_bearing_deg"] = float(track_bearing_deg)
    df_norm["instant_speed_kmh"] = float(instant_speed_kmh)
    df_norm["surface_type"] = str(surface_type)
    df_norm["is_bridge_flag"] = bool(is_bridge)
    df_norm["is_shaded_flag"] = bool(is_shaded)
    df_norm["is_gravel_flag"] = bool(is_gravel) or (str(surface_type).lower() == "gravel")

    return df_norm


def map_winter_to_core_alarm(winter_row: pd.Series) -> tuple[str, int, str]:
    lvl = int(winter_row["alert_level"])
    code = str(winter_row["alert_code"])
    msg = str(winter_row["alert_message"])

    if lvl == 4:
        return "🔴 ROSSO (Estremo)", 5, msg
    elif lvl == 3:
        return "🟠 ARANCIONE (Pericolo Fondo)", 4, msg
    elif lvl == 2:
        if code in ("SEVERE_WINDCHILL", "EXTREME_COLD"):
            return "🔵 BLU (Freddo Intenso)", 3, msg
        if code == "DENSE_FOG":
            return "🟡 GIALLO (Nebbia Fitta)", 3, msg
        return "🟡 GIALLO (Fondo / Gravel)", 3, msg
    elif lvl == 1:
        return "💧 CIANO (Freddo / Umido)", 2, msg
    else:
        wc = float(winter_row["wind_chill_bike_c"])
        ts = float(winter_row["t_surf_local_c"])
        return "🟢 VERDE (Standard)", 1, f"Percepita: {wc:.1f}°C | Suolo: {ts:.1f}°C. Aderenza regolare."
