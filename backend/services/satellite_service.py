"""
Satellite Remote Sensing (NDVI) & IoT Smart Irrigation Telemetry Service.
Simulates Sentinel-2 multispectral vegetation indices and IoT soil moisture
telemetry to automate precision irrigation scheduling and variable-rate spraying.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Tuple
import numpy as np


@dataclass
class FieldNDVIAnalysis:
    """Satellite spectral index analysis across a farm plot."""
    mean_ndvi: float
    max_ndvi: float
    min_ndvi: float
    healthy_canopy_percentage: float
    stressed_area_percentage: float
    stressed_area_acres: float
    grid_matrix: List[List[float]]
    zone_distribution: Dict[str, float]
    drone_spray_waypoints: List[Dict[str, Any]]
    agronomic_action: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IoTTelemetryState:
    """Live edge telemetry from smart agricultural sensor node."""
    soil_moisture_10cm_pct: float
    soil_moisture_25cm_pct: float
    soil_moisture_50cm_pct: float
    electrical_conductivity_ds_m: float
    salinity_status: str
    canopy_temperature_c: float
    solar_radiation_w_m2: float
    et0_evapotranspiration_mm_day: float
    water_deficit_mm: float
    pump_status: str
    recommended_runtime_mins: int
    water_saved_vs_flood_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PrecisionFarmingService:
    """Precision Remote Sensing & IoT Automation Engine for smart agriculture."""

    def generate_field_ndvi(
        self,
        farm_acres: float = 2.0,
        grid_dim: int = 12,
        stress_level: str = "moderate",
        base_lat: float = 16.3067,
        base_lon: float = 80.4365,
    ) -> FieldNDVIAnalysis:
        np.random.seed(42 if stress_level == "low" else 101)

        if stress_level == "low":
            nir_base = 0.58
            red_base = 0.08
            noise = 0.06
        elif stress_level == "high":
            nir_base = 0.38
            red_base = 0.16
            noise = 0.10
        else:
            nir_base = 0.48
            red_base = 0.11
            noise = 0.08

        x, y = np.meshgrid(np.linspace(0, 1, grid_dim), np.linspace(0, 1, grid_dim))
        spatial_patch = 0.12 * np.sin(3 * x) * np.cos(3 * y)

        nir = np.clip(nir_base + spatial_patch + np.random.normal(0, noise, (grid_dim, grid_dim)), 0.15, 0.85)
        red = np.clip(red_base - (spatial_patch * 0.5) + np.random.normal(0, noise * 0.5, (grid_dim, grid_dim)), 0.02, 0.40)

        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        ndvi = np.clip(ndvi, -0.1, 0.92)

        total_cells = grid_dim * grid_dim
        vigorous = float(np.count_nonzero(ndvi >= 0.65) / total_cells * 100)
        moderate = float(np.count_nonzero((ndvi >= 0.45) & (ndvi < 0.65)) / total_cells * 100)
        stressed = float(np.count_nonzero((ndvi >= 0.25) & (ndvi < 0.45)) / total_cells * 100)
        bare_soil = float(np.count_nonzero(ndvi < 0.25) / total_cells * 100)

        mean_ndvi = float(np.mean(ndvi))
        max_ndvi = float(np.max(ndvi))
        min_ndvi = float(np.min(ndvi))

        stressed_pct = stressed + bare_soil
        stressed_acres = round(farm_acres * (stressed_pct / 100.0), 2)

        drone_waypoints: List[Dict[str, Any]] = []
        low_indices = np.argwhere(ndvi < 0.38)
        for idx in low_indices[:3]:
            r, c = int(idx[0]), int(idx[1])
            lat = base_lat + (r - grid_dim / 2) * 0.0003
            lon = base_lon + (c - grid_dim / 2) * 0.0003
            drone_waypoints.append({
                "grid_cell": f"({r}, {c})",
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "local_ndvi": round(float(ndvi[r, c]), 3),
                "action": "Variable-rate micronutrient + bio-stimulant foliar spray"
            })

        if stressed_pct < 15.0:
            action = "Uniform vigorous canopy. Standard maintenance schedule."
        elif stressed_pct < 35.0:
            action = f"Localized stress detected in {stressed_acres} acres. Deploy variable-rate drip fertigation."
        else:
            action = f"Critical vegetative stress across {stressed_acres} acres ({stressed_pct:.1f}%). Immediate targeted scouting required."

        return FieldNDVIAnalysis(
            mean_ndvi=round(mean_ndvi, 3),
            max_ndvi=round(max_ndvi, 3),
            min_ndvi=round(min_ndvi, 3),
            healthy_canopy_percentage=round(vigorous + moderate, 1),
            stressed_area_percentage=round(stressed_pct, 1),
            stressed_area_acres=stressed_acres,
            grid_matrix=np.round(ndvi, 3).tolist(),
            zone_distribution={
                "Vigorous Canopy (NDVI > 0.65)": round(vigorous, 1),
                "Moderate Growth (0.45 - 0.65)": round(moderate, 1),
                "Nutrient/Water Stress (0.25 - 0.45)": round(stressed, 1),
                "Bare Soil / Severe Chlorosis (< 0.25)": round(bare_soil, 1),
            },
            drone_spray_waypoints=drone_waypoints,
            agronomic_action=action
        )

    def get_iot_telemetry(
        self,
        soil_moisture_level: str = "deficit",
        temperature_c: float = 31.5,
        solar_rad_w: float = 620.0,
        farm_acres: float = 2.0,
    ) -> IoTTelemetryState:
        if soil_moisture_level == "deficit":
            sm10 = 21.4
            sm25 = 26.8
            sm50 = 32.1
            field_capacity = 38.0
            deficit_mm = round((field_capacity - sm25) * 0.8, 1)
            pump_status = "PUMP ACTIVE - IRRIGATING"
            runtime_mins = int((deficit_mm * 4.05 * farm_acres) / (12.0 * farm_acres) * 60)
            runtime_mins = max(20, min(180, runtime_mins))
        elif soil_moisture_level == "optimal":
            sm10 = 36.2
            sm25 = 38.5
            sm50 = 41.0
            deficit_mm = 0.0
            pump_status = "PUMP STANDBY - FIELD OPTIMAL"
            runtime_mins = 0
        else:
            sm10 = 46.8
            sm25 = 48.2
            sm50 = 49.5
            deficit_mm = 0.0
            pump_status = "PUMP STANDBY - DRAINAGE ALERT"
            runtime_mins = 0

        ec = 1.15 if soil_moisture_level != "saturated" else 1.85
        if ec < 1.0:
            salinity = "Non-Saline (Safe for all crops)"
        elif ec <= 2.0:
            salinity = "Slightly Saline (Safe for cotton, wheat, barley)"
        else:
            salinity = "Moderately Saline (Potential yield penalty)"

        t_mean = temperature_c
        t_range = 11.2
        ra_equivalent = solar_rad_w / 40.0
        et0 = round(0.0023 * ra_equivalent * (t_mean + 17.8) * np.sqrt(t_range), 2)
        et0 = max(2.5, min(8.5, et0))

        water_saved_pct = 42.5

        return IoTTelemetryState(
            soil_moisture_10cm_pct=sm10,
            soil_moisture_25cm_pct=sm25,
            soil_moisture_50cm_pct=sm50,
            electrical_conductivity_ds_m=ec,
            salinity_status=salinity,
            canopy_temperature_c=temperature_c,
            solar_radiation_w_m2=solar_rad_w,
            et0_evapotranspiration_mm_day=et0,
            water_deficit_mm=deficit_mm,
            pump_status=pump_status,
            recommended_runtime_mins=runtime_mins,
            water_saved_vs_flood_pct=water_saved_pct,
        )


_precision_service = None

def get_precision_service() -> PrecisionFarmingService:
    global _precision_service
    if _precision_service is None:
        _precision_service = PrecisionFarmingService()
    return _precision_service