"""Deterministic, realistic synthetic dataset generator for Bengaluru emergency mobility.

All generated data is explicitly labeled as synthetic/simulated (`data_source` / `capacity_source`)
and modeled around real Bengaluru neighborhood and hospital anchor coordinates for research
and simulation purposes only.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from configs.settings import get_settings
from src.utils.geo import clamp, classify_bengaluru_zone, haversine_km
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Curated Bengaluru road junctions & neighborhood anchors across 5 zones
BENGALURU_LANDMARKS: List[Tuple[str, str, float, float, bool]] = [
    # Central
    ("N_CTR_01", "Vidhana Soudha Circle", 12.9796, 77.5907, True),
    ("N_CTR_02", "Majestic Kempegowda", 12.9767, 77.5713, True),
    ("N_CTR_03", "MG Road Trinity", 12.9756, 77.6066, True),
    ("N_CTR_04", "Shivajinagar Bus Stand", 12.9857, 77.6057, True),
    ("N_CTR_05", "Richmond Circle", 12.9660, 77.5983, True),
    ("N_CTR_06", "Hudson Circle", 12.9665, 77.5870, True),
    ("N_CTR_07", "Lalbagh West Gate", 12.9507, 77.5848, True),
    ("N_CTR_08", "Malleswaram Circle", 13.0031, 77.5643, True),
    ("N_CTR_09", "Ulsoor Lake Junction", 12.9817, 77.6285, True),
    ("N_CTR_10", "Cunningham Road", 12.9850, 77.5920, False),
    ("N_CTR_11", "Shantinagar Junction", 12.9562, 77.5947, False),
    ("N_CTR_12", "Basavanagudi Gandhi Bazaar", 12.9446, 77.5738, False),
    # East
    ("N_EST_01", "Indiranagar 100ft Rd", 12.9784, 77.6408, True),
    ("N_EST_02", "Domlur Flyover", 12.9610, 77.6387, True),
    ("N_EST_03", "HAL Old Airport Rd", 12.9585, 77.6650, True),
    ("N_EST_04", "Marathahalli Bridge", 12.9591, 77.6974, True),
    ("N_EST_05", "KR Puram Hanging Bridge", 13.0012, 77.6950, True),
    ("N_EST_06", "Tin Factory Junction", 12.9960, 77.6600, True),
    ("N_EST_07", "Whitefield ITPL Gate", 12.9855, 77.7364, True),
    ("N_EST_08", "Hope Farm Circle", 12.9830, 77.7520, True),
    ("N_EST_09", "Varthur Kodi", 12.9406, 77.7460, False),
    ("N_EST_10", "Bellandur Gate ORR", 12.9279, 77.6762, True),
    ("N_EST_11", "Mahadevapura ORR", 12.9915, 77.6870, True),
    ("N_EST_12", "Hoodi Circle", 12.9922, 77.7159, False),
    ("N_EST_13", "CV Raman Nagar", 12.9858, 77.6645, False),
    ("N_EST_14", "Kundalahalli Gate", 12.9685, 77.7147, True),
    ("N_EST_15", "Sarjapur Wipro Gate", 12.9120, 77.6840, True),
    ("N_EST_16", "Brookefield Junction", 12.9660, 77.7160, False),
    # North
    ("N_NTH_01", "Mekhri Circle", 13.0143, 77.5818, True),
    ("N_NTH_02", "Hebbal Flyover", 13.0358, 77.5970, True),
    ("N_NTH_03", "Nagavara Manyata", 13.0452, 77.6207, True),
    ("N_NTH_04", "Hennur Cross ORR", 13.0280, 77.6380, True),
    ("N_NTH_05", "Yelahanka New Town", 13.1007, 77.5963, True),
    ("N_NTH_06", "Jakkur Aerodrome", 13.0760, 77.6040, False),
    ("N_NTH_07", "Kogilu Cross", 13.0950, 77.6190, False),
    ("N_NTH_08", "RT Nagar Main Rd", 13.0210, 77.5960, False),
    ("N_NTH_09", "Banaswadi ORR", 13.0105, 77.6510, True),
    ("N_NTH_10", "Kalyan Nagar", 13.0220, 77.6430, False),
    ("N_NTH_11", "Sahakarnagar", 13.0620, 77.5800, False),
    ("N_NTH_12", "Vidyaranyapura", 13.0790, 77.5580, False),
    ("N_NTH_13", "Bagalur Cross", 13.1280, 77.6250, True),
    ("N_NTH_14", "Thanisandra Main Rd", 13.0600, 77.6340, False),
    # South
    ("N_STH_01", "Koramangala Sony Signal", 12.9352, 77.6245, True),
    ("N_STH_02", "Silk Board Junction", 12.9177, 77.6233, True),
    ("N_STH_03", "BTM Layout 2nd Stage", 12.9166, 77.6101, True),
    ("N_STH_04", "Jayanagar 4th Block", 12.9250, 77.5938, True),
    ("N_STH_05", "JP Nagar 6th Phase", 12.9063, 77.5857, True),
    ("N_STH_06", "Banashankari Bus Stand", 12.9255, 77.5468, True),
    ("N_STH_07", "IIM Bangalore Bannerghatta", 12.8958, 77.6019, True),
    ("N_STH_08", "HSR Agara Junction", 12.9212, 77.6400, True),
    ("N_STH_09", "Bommanahalli Hosur Rd", 12.9031, 77.6288, True),
    ("N_STH_10", "Kudlu Gate", 12.8902, 77.6395, False),
    ("N_STH_11", "Electronic City Phase 1", 12.8452, 77.6602, True),
    ("N_STH_12", "Konanakunte Cross", 12.8850, 77.5670, False),
    ("N_STH_13", "Gottigere NICE Junction", 12.8560, 77.5890, True),
    ("N_STH_14", "Padmanabhanagar", 12.9150, 77.5580, False),
    ("N_STH_15", "Hulimavu Gate", 12.8775, 77.6020, False),
    # West
    ("N_WST_01", "Rajajinagar Navrang", 12.9982, 77.5530, True),
    ("N_WST_02", "Yeshwanthpur Circle", 13.0220, 77.5500, True),
    ("N_WST_03", "Goraguntepalya ORR", 13.0285, 77.5400, True),
    ("N_WST_04", "Peenya Industrial Area", 13.0330, 77.5160, True),
    ("N_WST_05", "Jalahalli Cross", 13.0470, 77.5140, True),
    ("N_WST_06", "Vijayanagar Metro", 12.9719, 77.5330, True),
    ("N_WST_07", "Nayandahalli Junction", 12.9410, 77.5230, True),
    ("N_WST_08", "Kengeri Satellite Town", 12.9077, 77.4820, True),
    ("N_WST_09", "RR Nagar Arch", 12.9220, 77.5180, True),
    ("N_WST_10", "Magadi Rd Tollgate", 12.9760, 77.5550, False),
    ("N_WST_11", "Sunkadakatte", 12.9900, 77.4980, False),
    ("N_WST_12", "Nagarabhavi Circle", 12.9610, 77.5100, True),
    ("N_WST_13", "BEL Circle", 13.0430, 77.5550, True),
    ("N_WST_14", "Mysore Rd Satellite", 12.9540, 77.5440, False),
]

# Explicit major corridor edges: (u, v, road_name, road_type, lanes, base_congestion)
MAJOR_CORRIDORS: List[Tuple[str, str, str, str, int, float]] = [
    # Outer Ring Road loop
    ("N_NTH_02", "N_NTH_03", "Outer Ring Rd (Hebbal-Nagavara)", "expressway", 6, 0.58),
    ("N_NTH_03", "N_NTH_04", "Outer Ring Rd (Nagavara-Hennur)", "expressway", 6, 0.52),
    ("N_NTH_04", "N_NTH_09", "Outer Ring Rd (Hennur-Banaswadi)", "expressway", 6, 0.55),
    ("N_NTH_09", "N_EST_06", "Outer Ring Rd (Banaswadi-Tin Factory)", "expressway", 6, 0.65),
    ("N_EST_06", "N_EST_11", "Outer Ring Rd (Tin Factory-Mahadevapura)", "expressway", 6, 0.68),
    ("N_EST_11", "N_EST_04", "Outer Ring Rd (Mahadevapura-Marathahalli)", "expressway", 6, 0.74),
    ("N_EST_04", "N_EST_10", "Outer Ring Rd (Marathahalli-Bellandur)", "expressway", 6, 0.78),
    ("N_EST_10", "N_STH_08", "Outer Ring Rd (Bellandur-Agara)", "expressway", 6, 0.75),
    ("N_STH_08", "N_STH_02", "Outer Ring Rd (Agara-Silk Board)", "expressway", 6, 0.84),
    ("N_STH_02", "N_STH_03", "Outer Ring Rd (Silk Board-BTM)", "arterial", 4, 0.72),
    ("N_STH_03", "N_STH_04", "Outer Ring Rd (BTM-Jayanagar)", "arterial", 4, 0.58),
    ("N_STH_04", "N_STH_05", "Jayanagar-JP Nagar Corridor", "arterial", 4, 0.52),
    ("N_STH_05", "N_STH_06", "Outer Ring Rd (JP Nagar-Banashankari)", "arterial", 4, 0.54),
    ("N_STH_06", "N_WST_07", "Outer Ring Rd (Banashankari-Nayandahalli)", "arterial", 4, 0.50),
    ("N_WST_07", "N_WST_12", "Outer Ring Rd (Nayandahalli-Nagarabhavi)", "arterial", 4, 0.46),
    ("N_WST_12", "N_WST_11", "Outer Ring Rd (Nagarabhavi-Sunkadakatte)", "arterial", 4, 0.45),
    ("N_WST_11", "N_WST_03", "Outer Ring Rd (Sunkadakatte-Goraguntepalya)", "arterial", 6, 0.62),
    ("N_WST_03", "N_WST_13", "Outer Ring Rd (Goraguntepalya-BEL)", "arterial", 6, 0.56),
    ("N_WST_13", "N_NTH_02", "Outer Ring Rd (BEL-Hebbal)", "expressway", 6, 0.60),
    # North-South Central Spine (Airport -> Bellary Rd -> Central -> Hosur Rd -> E-City)
    ("N_NTH_13", "N_NTH_05", "NH-44 Airport Expressway (Bagalur-Yelahanka)", "expressway", 6, 0.34),
    ("N_NTH_05", "N_NTH_06", "NH-44 Bellary Rd (Yelahanka-Jakkur)", "expressway", 6, 0.38),
    ("N_NTH_06", "N_NTH_02", "NH-44 Bellary Rd (Jakkur-Hebbal)", "expressway", 6, 0.48),
    ("N_NTH_02", "N_NTH_01", "Bellary Rd (Hebbal-Mekhri)", "expressway", 6, 0.56),
    ("N_NTH_01", "N_CTR_10", "Bellary Rd (Mekhri-Cunningham)", "arterial", 4, 0.55),
    ("N_CTR_10", "N_CTR_01", "Palace Rd (Cunningham-Vidhana Soudha)", "arterial", 4, 0.50),
    ("N_CTR_01", "N_CTR_06", "Nrupathunga Rd (Vidhana Soudha-Hudson)", "arterial", 4, 0.58),
    ("N_CTR_06", "N_CTR_11", "KH Rd (Hudson-Shantinagar)", "arterial", 4, 0.60),
    ("N_CTR_11", "N_STH_01", "Hosur-Koramangala Link", "arterial", 4, 0.64),
    ("N_STH_01", "N_STH_02", "Hosur Rd (Koramangala-Silk Board)", "arterial", 4, 0.78),
    ("N_STH_02", "N_STH_09", "Hosur Elevated / NH-44 (Silk Board-Bommanahalli)", "expressway", 6, 0.62),
    ("N_STH_09", "N_STH_10", "Hosur Rd (Bommanahalli-Kudlu)", "expressway", 6, 0.54),
    ("N_STH_10", "N_STH_11", "Hosur Elevated (Kudlu-Electronic City)", "expressway", 6, 0.42),
    # West-East Corridor (Tumkur/Magadi -> Majestic -> MG Rd -> Indiranagar -> Whitefield)
    ("N_WST_05", "N_WST_04", "Tumkur Rd (Jalahalli-Peenya)", "expressway", 6, 0.55),
    ("N_WST_04", "N_WST_03", "Tumkur Rd (Peenya-Goraguntepalya)", "expressway", 6, 0.65),
    ("N_WST_03", "N_WST_02", "Tumkur Rd (Goraguntepalya-Yeshwanthpur)", "arterial", 4, 0.62),
    ("N_WST_02", "N_CTR_08", "Dr Rajkumar Rd (Yeshwanthpur-Malleswaram)", "arterial", 4, 0.54),
    ("N_CTR_08", "N_CTR_02", "Platform Rd (Malleswaram-Majestic)", "arterial", 4, 0.64),
    ("N_CTR_02", "N_CTR_01", "Sheshadri Rd (Majestic-Vidhana Soudha)", "arterial", 4, 0.60),
    ("N_CTR_01", "N_CTR_03", "MG Rd (Vidhana Soudha-Trinity)", "arterial", 4, 0.62),
    ("N_CTR_03", "N_CTR_09", "Ulsoor Rd (Trinity-Ulsoor)", "sub_arterial", 4, 0.58),
    ("N_CTR_09", "N_EST_01", "CMH Rd (Ulsoor-Indiranagar)", "arterial", 4, 0.63),
    ("N_EST_01", "N_EST_06", "Old Madras Rd (Indiranagar-Tin Factory)", "arterial", 4, 0.66),
    ("N_EST_06", "N_EST_05", "Old Madras Rd (Tin Factory-KR Puram)", "arterial", 4, 0.72),
    ("N_EST_05", "N_EST_12", "ITPL Main Rd (KR Puram-Hoodi)", "arterial", 4, 0.68),
    ("N_EST_12", "N_EST_07", "ITPL Main Rd (Hoodi-Whitefield)", "arterial", 4, 0.66),
    ("N_EST_07", "N_EST_08", "Whitefield Main Rd (ITPL-Hope Farm)", "sub_arterial", 4, 0.60),
    # HAL / Marathahalli / Whitefield / Sarjapur East Links
    ("N_CTR_03", "N_CTR_05", "Residency Rd (MG Rd-Richmond)", "sub_arterial", 4, 0.58),
    ("N_CTR_05", "N_EST_02", "Inner Ring Rd (Richmond-Domlur)", "arterial", 4, 0.56),
    ("N_EST_02", "N_EST_01", "100ft Rd (Domlur-Indiranagar)", "sub_arterial", 4, 0.62),
    ("N_EST_02", "N_EST_03", "HAL Airport Rd (Domlur-HAL)", "arterial", 4, 0.58),
    ("N_EST_03", "N_EST_04", "HAL Airport Rd (HAL-Marathahalli)", "arterial", 4, 0.68),
    ("N_EST_04", "N_EST_14", "Varthur Rd (Marathahalli-Kundalahalli)", "arterial", 4, 0.70),
    ("N_EST_14", "N_EST_16", "Brookefield Rd", "collector", 2, 0.58),
    ("N_EST_16", "N_EST_07", "ITPL Back Gate Rd", "sub_arterial", 4, 0.61),
    ("N_EST_14", "N_EST_09", "Varthur Main Rd (Kundalahalli-Varthur)", "sub_arterial", 2, 0.62),
    ("N_EST_09", "N_EST_08", "Whitefield-Varthur Rd (Varthur-Hope Farm)", "sub_arterial", 2, 0.56),
    ("N_EST_10", "N_EST_15", "Sarjapur Main Rd (Bellandur-Wipro)", "arterial", 4, 0.69),
    ("N_STH_01", "N_EST_02", "Inner Ring Rd (Koramangala-Domlur)", "arterial", 4, 0.64),
    ("N_STH_01", "N_STH_08", "Sarjapur-Koramangala Rd (Sony-Agara)", "sub_arterial", 4, 0.66),
    # South Radial Corridors (Bannerghatta, Kanakapura, Mysore Rd)
    ("N_CTR_07", "N_CTR_12", "RV Rd (Lalbagh-Basavanagudi)", "sub_arterial", 4, 0.52),
    ("N_CTR_12", "N_STH_04", "Jayanagar 11th Main", "sub_arterial", 4, 0.50),
    ("N_CTR_11", "N_STH_03", "Bannerghatta Rd North (Shantinagar-BTM)", "arterial", 4, 0.60),
    ("N_STH_03", "N_STH_07", "Bannerghatta Rd (BTM-IIM)", "arterial", 4, 0.65),
    ("N_STH_07", "N_STH_15", "Bannerghatta Rd (IIM-Hulimavu)", "arterial", 4, 0.58),
    ("N_STH_15", "N_STH_13", "Bannerghatta Rd (Hulimavu-Gottigere)", "arterial", 4, 0.50),
    ("N_STH_13", "N_STH_11", "NICE Link (Gottigere-Electronic City)", "expressway", 6, 0.32),
    ("N_STH_05", "N_STH_12", "Kanakapura Rd (JP Nagar-Konanakunte)", "arterial", 4, 0.52),
    ("N_STH_12", "N_STH_13", "NICE Link (Konanakunte-Gottigere)", "expressway", 4, 0.34),
    ("N_STH_06", "N_STH_14", "Padmanabhanagar Link", "collector", 2, 0.44),
    # West Radial Corridors (Mysore Rd, Magadi Rd)
    ("N_CTR_02", "N_WST_14", "Mysore Rd (Majestic-Satellite)", "arterial", 4, 0.62),
    ("N_WST_14", "N_WST_07", "Mysore Rd (Satellite-Nayandahalli)", "arterial", 4, 0.56),
    ("N_WST_07", "N_WST_09", "Mysore Rd (Nayandahalli-RR Nagar)", "expressway", 6, 0.48),
    ("N_WST_09", "N_WST_08", "Mysore Rd (RR Nagar-Kengeri)", "expressway", 6, 0.42),
    ("N_CTR_02", "N_WST_10", "Magadi Rd (Majestic-Tollgate)", "sub_arterial", 4, 0.60),
    ("N_WST_10", "N_WST_06", "Chord Rd (Tollgate-Vijayanagar)", "arterial", 4, 0.55),
    ("N_WST_06", "N_WST_12", "Vijayanagar-Nagarabhavi Rd", "sub_arterial", 4, 0.48),
    ("N_WST_10", "N_WST_01", "Chord Rd (Tollgate-Rajajinagar)", "arterial", 4, 0.54),
    ("N_WST_01", "N_WST_02", "Chord Rd (Rajajinagar-Yeshwanthpur)", "arterial", 4, 0.56),
    # North Cross Links
    ("N_CTR_04", "N_CTR_10", "Queens Rd (Shivajinagar-Cunningham)", "sub_arterial", 4, 0.56),
    ("N_CTR_04", "N_NTH_08", "Tannery-RT Nagar Link", "sub_arterial", 2, 0.52),
    ("N_NTH_08", "N_NTH_02", "RT Nagar-Hebbal Link", "sub_arterial", 4, 0.54),
    ("N_NTH_09", "N_NTH_10", "Kalyan Nagar 80ft Rd", "sub_arterial", 4, 0.50),
    ("N_NTH_10", "N_NTH_04", "Hennur-Kalyan Nagar Rd", "collector", 2, 0.48),
    ("N_NTH_03", "N_NTH_14", "Thanisandra Main Rd", "sub_arterial", 2, 0.54),
    ("N_NTH_14", "N_NTH_07", "Thanisandra-Kogilu Rd", "collector", 2, 0.42),
    ("N_NTH_07", "N_NTH_05", "Yelahanka-Kogilu Rd", "sub_arterial", 4, 0.40),
    ("N_NTH_02", "N_NTH_11", "Sahakarnagar Link", "collector", 2, 0.42),
    ("N_NTH_11", "N_NTH_12", "Vidyaranyapura Main Rd", "sub_arterial", 2, 0.44),
    ("N_NTH_12", "N_WST_13", "BEL-Vidyaranyapura Rd", "sub_arterial", 2, 0.46),
    ("N_EST_13", "N_EST_01", "CV Raman Nagar-Indiranagar", "collector", 2, 0.52),
    ("N_EST_13", "N_EST_11", "CV Raman Nagar-Mahadevapura", "collector", 2, 0.56),
]

# Curated Bengaluru Hospitals (approximate public locations; capacities are explicitly SIMULATED)
BENGALURU_HOSPITALS: List[Dict[str, object]] = [
    ("H_01", "Victoria Hospital (BMCRI)", 12.9636, 77.5738, "KR Market / Fort", "Public Tertiary", 1, True, True, True, True, 42, 6, 24, 3),
    ("H_02", "NIMHANS Emergency & Neuro", 12.9402, 77.5968, "Wilson Garden / Hosur Rd", "Public Specialty", 1, False, True, False, False, 30, 5, 28, 4),
    ("H_03", "Bowring & Lady Curzon Hospital", 12.9822, 77.6041, "Shivajinagar", "Public Tertiary", 2, True, False, False, True, 28, 7, 14, 3),
    ("H_04", "St. John's Medical College Hospital", 12.9296, 77.6203, "Koramangala", "Charitable Tertiary", 1, True, True, True, True, 36, 5, 26, 4),
    ("H_05", "Manipal Hospital HAL Old Airport Rd", 12.9587, 77.6489, "HAL Airport Rd", "Private Quaternary", 1, True, True, False, True, 32, 6, 30, 5),
    ("H_06", "Manipal Hospital Whitefield", 12.9845, 77.7282, "Whitefield ITPL", "Private Tertiary", 1, True, True, False, True, 24, 5, 20, 4),
    ("H_07", "Sakra World Hospital", 12.9261, 77.6844, "Bellandur ORR", "Private Tertiary", 1, True, True, False, True, 26, 4, 22, 3),
    ("H_08", "Kauvery Hospital Marathahalli", 12.9558, 77.7013, "Marathahalli", "Private Multi-Specialty", 2, True, True, False, True, 20, 6, 14, 4),
    ("H_09", "Aster CMI Hospital", 13.0543, 77.5917, "Hebbal", "Private Quaternary", 1, True, True, False, True, 30, 7, 26, 5),
    ("H_10", "Baptist Hospital Bengaluru", 13.0355, 77.5892, "Hebbal / Bellary Rd", "Charitable Tertiary", 2, True, True, False, True, 24, 5, 16, 3),
    ("H_11", "Sparsh Hospital Yelahanka", 13.1009, 77.5920, "Yelahanka", "Private Trauma", 1, True, True, False, True, 20, 6, 14, 4),
    ("H_12", "Apollo Hospital Bannerghatta", 12.8958, 77.5985, "Bannerghatta Rd", "Private Quaternary", 1, True, True, False, True, 28, 5, 24, 4),
    ("H_13", "Fortis Hospital Bannerghatta", 12.8943, 77.5991, "IIM-B / Bannerghatta Rd", "Private Quaternary", 1, True, True, False, True, 30, 6, 25, 4),
    ("H_14", "Jayadeva Institute of Cardiology", 12.9182, 77.5999, "Jayanagar 9th Block", "Public Cardiac Specialty", 2, True, False, False, False, 34, 4, 32, 3),
    ("H_15", "Narayana Health City", 12.8095, 77.6948, "Bommasandra / E-City South", "Private Quaternary", 1, True, True, True, True, 44, 10, 40, 7),
    ("H_16", "BGS Gleneagles Global Hospital", 12.9016, 77.4969, "Kengeri", "Private Tertiary", 1, True, True, False, True, 24, 7, 18, 4),
    ("H_17", "MS Ramaiah Memorial Hospital", 13.0283, 77.5688, "Mathikere / New BEL Rd", "Teaching Tertiary", 1, True, True, True, True, 34, 7, 24, 5),
    ("H_18", "Manipal Hospital Yeshwanthpur", 13.0189, 77.5562, "Yeshwanthpur", "Private Tertiary", 1, True, True, False, True, 24, 5, 18, 3),
    ("H_19", "Fortis Hospital Cunningham Rd", 12.9873, 77.5936, "Cunningham Rd", "Private Multi-Specialty", 2, True, True, False, True, 20, 4, 16, 3),
    ("H_20", "KIMS Hospital Bengaluru", 12.9547, 77.5742, "VV Puram", "Teaching Tertiary", 2, True, True, False, True, 26, 6, 18, 4),
]

HOSPITAL_COLS = [
    "hospital_id",
    "name",
    "lat",
    "lon",
    "area",
    "hospital_type",
    "trauma_level",
    "has_cardiac",
    "has_stroke",
    "has_burn",
    "has_maternity",
    "total_er_beds",
    "simulated_available_er_beds",
    "total_icu_beds",
    "simulated_available_icu_beds",
]


def _generate_road_network(rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build Bengaluru road nodes and edges DataFrames with corridor & local street connectors."""
    settings = get_settings()
    speed_limits = settings.speed_limits_kmph

    nodes: List[Dict[str, object]] = []
    node_coords: Dict[str, Tuple[float, float]] = {}

    for node_id, name, lat, lon, is_major in BENGALURU_LANDMARKS:
        zone = classify_bengaluru_zone(lat, lon)
        nodes.append(
            {
                "node_id": node_id,
                "name": name,
                "zone": zone,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "is_major_junction": is_major,
                "data_source": "synthetic_bengaluru_landmark_graph",
            }
        )
        node_coords[node_id] = (lat, lon)

    # Add intermediate local/collector nodes between major zones for richer routing alternatives
    zone_boxes = {
        "Central": (12.950, 12.995, 77.565, 77.620),
        "East": (12.920, 13.005, 77.645, 77.755),
        "North": (13.020, 13.120, 77.560, 77.650),
        "South": (12.845, 12.935, 77.550, 77.665),
        "West": (12.910, 13.040, 77.485, 77.555),
    }
    local_idx = 1
    for zone, (lat_lo, lat_hi, lon_lo, lon_hi) in zone_boxes.items():
        for _ in range(14):
            lat = float(rng.uniform(lat_lo, lat_hi))
            lon = float(rng.uniform(lon_lo, lon_hi))
            node_id = f"N_LOC_{local_idx:03d}"
            local_idx += 1
            nodes.append(
                {
                    "node_id": node_id,
                    "name": f"{zone} Local Sector {local_idx - 1}",
                    "zone": classify_bengaluru_zone(lat, lon),
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "is_major_junction": False,
                    "data_source": "synthetic_bengaluru_landmark_graph",
                }
            )
            node_coords[node_id] = (lat, lon)

    nodes_df = pd.DataFrame(nodes)

    edges: List[Dict[str, object]] = []
    seen_pairs = set()
    edge_counter = 1

    def add_edge(
        u: str,
        v: str,
        road_name: str,
        road_type: str,
        lanes: int,
        base_congestion: float,
    ) -> None:
        nonlocal edge_counter
        pair = tuple(sorted((u, v)))
        if u == v or pair in seen_pairs:
            return
        seen_pairs.add(pair)
        lat1, lon1 = node_coords[u]
        lat2, lon2 = node_coords[v]
        # Road distance typically 1.15x-1.28x straight-line distance in urban street grid
        straight = haversine_km(lat1, lon1, lat2, lon2)
        tortuosity = float(rng.uniform(1.12, 1.26))
        length_km = round(max(0.25, straight * tortuosity), 3)
        mid_lat = 0.5 * (lat1 + lat2)
        mid_lon = 0.5 * (lon1 + lon2)
        edges.append(
            {
                "edge_id": f"E_{edge_counter:04d}",
                "source_node": u,
                "target_node": v,
                "road_name": road_name,
                "road_type": road_type,
                "zone": classify_bengaluru_zone(mid_lat, mid_lon),
                "length_km": length_km,
                "lanes": int(lanes),
                "speed_limit_kmph": float(speed_limits[road_type]),
                "base_congestion": round(clamp(base_congestion, 0.10, 0.92), 3),
                "is_oneway": False,
                "data_source": "synthetic_bengaluru_landmark_graph",
            }
        )
        edge_counter += 1

    for u, v, rname, rtype, lanes, base_c in MAJOR_CORRIDORS:
        add_edge(u, v, rname, rtype, lanes, base_c)

    # Connect local nodes and ensure dense k-NN local connectivity (prevents disconnected components)
    all_ids = list(node_coords.keys())
    for nid in all_ids:
        lat1, lon1 = node_coords[nid]
        dists = []
        for other in all_ids:
            if other == nid:
                continue
            lat2, lon2 = node_coords[other]
            dists.append((haversine_km(lat1, lon1, lat2, lon2), other))
        dists.sort(key=lambda x: x[0])
        k_connect = 3 if nid.startswith("N_LOC_") else 2
        for d_km, other in dists[:k_connect]:
            if d_km <= 8.5:
                rtype = "local" if nid.startswith("N_LOC_") or other.startswith("N_LOC_") else "collector"
                lanes = 2
                base_c = float(rng.uniform(0.28, 0.56))
                add_edge(nid, other, f"Connector {nid[-3:]}-{other[-3:]}", rtype, lanes, base_c)

    edges_df = pd.DataFrame(edges)
    return nodes_df, edges_df


def _snap_to_nearest_node(lat: float, lon: float, nodes_df: pd.DataFrame) -> str:
    """Return nearest node_id in nodes_df."""
    best_id = str(nodes_df.iloc[0]["node_id"])
    best_dist = float("inf")
    for row in nodes_df.itertuples(index=False):
        d = haversine_km(lat, lon, float(row.lat), float(row.lon))
        if d < best_dist:
            best_dist = d
            best_id = str(row.node_id)
    return best_id


def _generate_hospitals(nodes_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for raw in BENGALURU_HOSPITALS:
        rec = dict(zip(HOSPITAL_COLS, raw))
        lat = float(rec["lat"])
        lon = float(rec["lon"])
        rec["zone"] = classify_bengaluru_zone(lat, lon)
        rec["nearest_node_id"] = _snap_to_nearest_node(lat, lon, nodes_df)
        rec["capacity_source"] = "simulated_hospital_capacity"
        rows.append(rec)
    return pd.DataFrame(rows)


def _generate_ambulances(nodes_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    station_anchors = [
        ("AMB_01", "KA-01-EM-101", "ALS", "Central", "Vidhana Soudha EMS Hub", 12.9790, 77.5905, "available"),
        ("AMB_02", "KA-01-EM-102", "Cardiac-ICU", "Central", "Bowring Trauma Bay", 12.9820, 77.6040, "available"),
        ("AMB_03", "KA-01-EM-103", "BLS", "Central", "Majestic Central Post", 12.9765, 77.5718, "available"),
        ("AMB_04", "KA-01-EM-104", "ALS", "Central", "Lalbagh South Gate Bay", 12.9502, 77.5850, "on_mission"),
        ("AMB_05", "KA-01-EM-105", "BLS", "Central", "Malleswaram 18th Cross", 13.0035, 77.5650, "available"),
        ("AMB_06", "KA-01-EM-106", "ALS", "Central", "Ulsoor Fire & EMS", 12.9815, 77.6280, "available"),
        ("AMB_07", "KA-03-EM-201", "Cardiac-ICU", "East", "Indiranagar 100ft EMS", 12.9780, 77.6410, "available"),
        ("AMB_08", "KA-03-EM-202", "ALS", "East", "HAL Airport Rd Bay", 12.9588, 77.6645, "available"),
        ("AMB_09", "KA-03-EM-203", "ALS", "East", "Marathahalli ORR Post", 12.9592, 77.6970, "available"),
        ("AMB_10", "KA-03-EM-204", "BLS", "East", "KR Puram Station Bay", 13.0010, 77.6952, "available"),
        ("AMB_11", "KA-03-EM-205", "Cardiac-ICU", "East", "Whitefield ITPL Hub", 12.9850, 77.7360, "available"),
        ("AMB_12", "KA-03-EM-206", "BLS", "East", "Bellandur ORR Bay", 12.9280, 77.6765, "on_mission"),
        ("AMB_13", "KA-03-EM-207", "ALS", "East", "Varthur Kodi EMS", 12.9410, 77.7455, "available"),
        ("AMB_14", "KA-04-EM-301", "ALS", "North", "Hebbal Flyover EMS", 13.0358, 77.5972, "available"),
        ("AMB_15", "KA-04-EM-302", "Cardiac-ICU", "North", "Aster Hebbal Standby", 13.0540, 77.5920, "available"),
        ("AMB_16", "KA-04-EM-303", "BLS", "North", "Manyata Tech Park Gate", 13.0450, 77.6205, "available"),
        ("AMB_17", "KA-04-EM-304", "ALS", "North", "Yelahanka New Town Hub", 13.1005, 77.5960, "available"),
        ("AMB_18", "KA-04-EM-305", "BLS", "North", "Hennur Cross Post", 13.0282, 77.6382, "maintenance"),
        ("AMB_19", "KA-04-EM-306", "ALS", "North", "Banaswadi ORR Bay", 13.0108, 77.6512, "available"),
        ("AMB_20", "KA-05-EM-401", "Cardiac-ICU", "South", "Koramangala St John Bay", 12.9310, 77.6215, "available"),
        ("AMB_21", "KA-05-EM-402", "ALS", "South", "Silk Board EMS Post", 12.9180, 77.6230, "available"),
        ("AMB_22", "KA-05-EM-403", "BLS", "South", "Jayanagar 4th Block Bay", 12.9252, 77.5940, "available"),
        ("AMB_23", "KA-05-EM-404", "ALS", "South", "Bannerghatta Fortis Bay", 12.8950, 77.5990, "available"),
        ("AMB_24", "KA-05-EM-405", "BLS", "South", "Banashankari Bus Bay", 12.9255, 77.5470, "available"),
        ("AMB_25", "KA-05-EM-406", "Cardiac-ICU", "South", "Electronic City Ph1 Hub", 12.8455, 77.6600, "available"),
        ("AMB_26", "KA-05-EM-407", "ALS", "South", "HSR Agara Standby", 12.9210, 77.6402, "on_mission"),
        ("AMB_27", "KA-02-EM-501", "ALS", "West", "Rajajinagar Navrang Bay", 12.9980, 77.5532, "available"),
        ("AMB_28", "KA-02-EM-502", "Cardiac-ICU", "West", "Yeshwanthpur Circle Hub", 13.0218, 77.5502, "available"),
        ("AMB_29", "KA-02-EM-503", "BLS", "West", "Peenya Industrial EMS", 13.0332, 77.5162, "available"),
        ("AMB_30", "KA-02-EM-504", "ALS", "West", "Vijayanagar Metro Bay", 12.9718, 77.5332, "available"),
        ("AMB_31", "KA-02-EM-505", "BLS", "West", "Kengeri Satellite Bay", 12.9080, 77.4822, "available"),
        ("AMB_32", "KA-02-EM-506", "ALS", "West", "RR Nagar Arch Standby", 12.9222, 77.5182, "available"),
    ]
    equip_map = {"Cardiac-ICU": 0.96, "ALS": 0.88, "BLS": 0.72}
    rows = []
    for amb_id, call_sign, utype, zone, station, lat, lon, status in station_anchors:
        rows.append(
            {
                "ambulance_id": amb_id,
                "call_sign": call_sign,
                "unit_type": utype,
                "zone": zone,
                "base_station": station,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "nearest_node_id": _snap_to_nearest_node(lat, lon, nodes_df),
                "status": status,
                "assigned_incident_id": "INC_ACTIVE_01" if status == "on_mission" else None,
                "shift_hours_elapsed": round(float(rng.uniform(1.0, 9.5)), 2),
                "missions_completed_today": int(rng.integers(0, 6)),
                "equipment_score": equip_map[utype],
                "data_source": "synthetic_fleet_registry",
            }
        )
    return pd.DataFrame(rows)


def _generate_weather(rng: np.random.Generator, days: int = 90) -> pd.DataFrame:
    """Generate hourly Bengaluru weather over 90 days (monsoon/post-monsoon profile)."""
    end_dt = datetime(2026, 11, 25, 23, 0, 0)
    start_dt = end_dt - timedelta(days=days) + timedelta(hours=1)
    rows = []
    for step in range(days * 24):
        ts = start_dt + timedelta(hours=step)
        hour = ts.hour
        # Bengaluru diurnal weather pattern: morning mist, afternoon clouds/evening showers
        if 5 <= hour <= 7:
            probs = [0.45, 0.25, 0.08, 0.02, 0.20]
        elif 16 <= hour <= 21:
            probs = [0.35, 0.30, 0.22, 0.11, 0.02]
        else:
            probs = [0.58, 0.28, 0.10, 0.03, 0.01]
        cond = str(rng.choice(["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Mist/Fog"], p=probs))
        temp_base = 22.5 + 5.0 * np.sin((hour - 8) * np.pi / 12.0)
        temp_c = round(float(temp_base + rng.normal(0, 1.2)), 1)
        precip = {
            "Clear": 0.0,
            "Cloudy": 0.0,
            "Light Rain": float(rng.uniform(1.0, 6.5)),
            "Heavy Rain": float(rng.uniform(9.0, 28.0)),
            "Mist/Fog": 0.0,
        }[cond]
        vis = {
            "Clear": float(rng.uniform(9.0, 12.0)),
            "Cloudy": float(rng.uniform(7.5, 10.0)),
            "Light Rain": float(rng.uniform(4.5, 7.5)),
            "Heavy Rain": float(rng.uniform(1.8, 4.2)),
            "Mist/Fog": float(rng.uniform(1.5, 4.0)),
        }[cond]
        rows.append(
            {
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "hour": hour,
                "day_of_week": ts.weekday(),
                "weather_condition": cond,
                "temperature_c": temp_c,
                "precipitation_mm": round(precip, 2),
                "visibility_km": round(vis, 2),
                "data_source": "synthetic_weather_simulation",
            }
        )
    return pd.DataFrame(rows)


def _generate_traffic_observations(
    edges_df: pd.DataFrame, weather_df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate ~26,000 realistic Bengaluru traffic observations across road segments."""
    weather_lookup = weather_df.tail(24 * 14).reset_index(drop=True)  # 14-day recent observation window
    weather_severity_map = {
        "Clear": 0.0,
        "Cloudy": 0.03,
        "Mist/Fog": 0.08,
        "Light Rain": 0.13,
        "Heavy Rain": 0.24,
    }
    zone_pressure = {"Central": 0.10, "East": 0.12, "South": 0.09, "North": 0.03, "West": 0.04}
    road_type_peak_sensitivity = {
        "expressway": 0.18,
        "arterial": 0.25,
        "sub_arterial": 0.22,
        "collector": 0.16,
        "local": 0.10,
    }

    n_samples = 26000
    edge_indices = rng.integers(0, len(edges_df), size=n_samples)
    weather_indices = rng.integers(0, len(weather_lookup), size=n_samples)

    edge_records = edges_df.to_dict(orient="records")
    weather_records = weather_lookup.to_dict(orient="records")

    rows = []
    for idx in range(n_samples):
        e = edge_records[int(edge_indices[idx])]
        w = weather_records[int(weather_indices[idx])]
        hour = int(w["hour"])
        dow = int(w["day_of_week"])
        is_weekend = 1 if dow >= 5 else 0

        # Bimodal Bengaluru rush-hour curve (9-11 AM and 17:30-21:00)
        morning_peak = np.exp(-((hour - 9.5) ** 2) / (2 * 1.6 ** 2))
        evening_peak = np.exp(-((hour - 18.8) ** 2) / (2 * 2.1 ** 2))
        midday_bump = 0.22 * np.exp(-((hour - 13.5) ** 2) / (2 * 2.0 ** 2))

        if is_weekend:
            # Weekends have softer morning peak, sustained afternoon/evening mall/corridor traffic
            time_factor = 0.28 * morning_peak + 0.72 * evening_peak + 0.38 * midday_bump
        else:
            time_factor = 0.85 * morning_peak + 1.00 * evening_peak + midday_bump

        nearby_incident = 1 if rng.random() < (0.04 + 0.05 * time_factor) else 0
        incident_bump = 0.18 if nearby_incident else 0.0

        base_c = float(e["base_congestion"])
        rtype = str(e["road_type"])
        zone = str(e["zone"])
        w_cond = str(w["weather_condition"])
        lanes = int(e["lanes"])
        speed_limit = float(e["speed_limit_kmph"])
        length_km = float(e["length_km"])

        raw_congestion = (
            0.42 * base_c
            + road_type_peak_sensitivity[rtype] * time_factor
            + zone_pressure[zone]
            + weather_severity_map[w_cond]
            + incident_bump
            - 0.015 * max(0, lanes - 2)
            + float(rng.normal(0.0, 0.055))
        )
        congestion_level = round(clamp(raw_congestion, 0.05, 0.98), 4)

        # Greenshields-inspired speed-congestion curve
        free_flow = speed_limit * (0.94 if rtype != "expressway" else 0.96)
        estimated_speed = free_flow * ((1.0 - 0.76 * (congestion_level ** 1.15))) + float(
            rng.normal(0.0, 1.8)
        )
        observed_speed_kmph = round(clamp(estimated_speed, 6.0, speed_limit * 1.02), 2)
        travel_time_min = round((length_km / observed_speed_kmph) * 60.0, 2)

        if congestion_level < 0.35:
            cong_cat = "Low"
        elif congestion_level < 0.60:
            cong_cat = "Moderate"
        elif congestion_level < 0.80:
            cong_cat = "High"
        else:
            cong_cat = "Severe"

        rows.append(
            {
                "observation_id": f"OBS_{idx + 1:06d}",
                "timestamp": w["timestamp"],
                "edge_id": e["edge_id"],
                "road_type": rtype,
                "zone": zone,
                "length_km": length_km,
                "lanes": lanes,
                "speed_limit_kmph": speed_limit,
                "base_congestion": base_c,
                "hour": hour,
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "weather_condition": w_cond,
                "precipitation_mm": float(w["precipitation_mm"]),
                "visibility_km": float(w["visibility_km"]),
                "nearby_incident": nearby_incident,
                "congestion_level": congestion_level,
                "congestion_category": cong_cat,
                "observed_speed_kmph": observed_speed_kmph,
                "travel_time_min": travel_time_min,
                "data_source": "synthetic_traffic_simulation",
            }
        )
    return pd.DataFrame(rows)


def _generate_historical_demand(weather_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate 90 days x 24h x 5 zones hourly emergency demand."""
    zone_base_rate = {
        "Central": 3.4,
        "East": 4.2,     # large IT + residential belt (Whitefield/Marathahalli/Bellandur)
        "South": 4.0,    # Koramangala/BTM/Jayanagar/E-City
        "North": 2.9,    # Hebbal/Yelahanka/Manyata
        "West": 3.1,     # Rajajinagar/Peenya/Vijayanagar/Kengeri
    }
    weather_mult = {
        "Clear": 1.00,
        "Cloudy": 1.03,
        "Mist/Fog": 1.10,
        "Light Rain": 1.16,
        "Heavy Rain": 1.30,
    }
    rows = []
    for w in weather_df.itertuples(index=False):
        hour = int(w.hour)
        dow = int(w.day_of_week)
        is_weekend = 1 if dow >= 5 else 0
        # Diurnal emergency profile: rises during commute & evening/late-night RTA peaks
        diurnal = (
            0.55
            + 0.45 * np.exp(-((hour - 10.0) ** 2) / (2 * 2.5 ** 2))
            + 0.65 * np.exp(-((hour - 19.5) ** 2) / (2 * 3.0 ** 2))
            + 0.25 * np.exp(-((hour - 23.0) ** 2) / (2 * 1.8 ** 2))
        )
        weekend_mult = 1.12 if (is_weekend and (hour >= 19 or hour <= 2)) else (0.94 if is_weekend else 1.04)

        for zone, base in zone_base_rate.items():
            lam = base * diurnal * weekend_mult * weather_mult[str(w.weather_condition)]
            # Mild seasonal trend over 90 days
            count = int(rng.poisson(max(0.2, lam)))
            rows.append(
                {
                    "timestamp": w.timestamp,
                    "zone": zone,
                    "hour": hour,
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "weather_condition": w.weather_condition,
                    "precipitation_mm": float(w.precipitation_mm),
                    "incident_count": count,
                    "data_source": "synthetic_demand_history",
                }
            )
    return pd.DataFrame(rows)


def _generate_incidents(
    nodes_df: pd.DataFrame, weather_df: pd.DataFrame, rng: np.random.Generator, n_incidents: int = 450
) -> pd.DataFrame:
    """Generate realistic historical and active emergency incidents across Bengaluru."""
    node_records = nodes_df.to_dict(orient="records")
    weather_records = weather_df.tail(24 * 30).to_dict(orient="records")

    emergency_types = [
        "Cardiac",
        "Trauma/RTA",
        "Stroke",
        "Respiratory",
        "Obstetric",
        "Burn",
        "General Medical",
    ]
    type_probs = [0.22, 0.28, 0.12, 0.14, 0.08, 0.04, 0.12]

    rows = []
    for i in range(n_incidents):
        anchor = node_records[int(rng.integers(0, len(node_records)))]
        w = weather_records[int(rng.integers(0, len(weather_records)))]
        lat = clamp(float(anchor["lat"]) + float(rng.normal(0, 0.008)), 12.81, 13.15)
        lon = clamp(float(anchor["lon"]) + float(rng.normal(0, 0.008)), 77.45, 77.78)
        etype = str(rng.choice(emergency_types, p=type_probs))

        if etype in {"Cardiac", "Stroke"}:
            priority = int(rng.choice([1, 2], p=[0.75, 0.25]))
        elif etype in {"Trauma/RTA", "Burn", "Respiratory"}:
            priority = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
        else:
            priority = int(rng.choice([1, 2, 3], p=[0.18, 0.42, 0.40]))

        severity_base = {1: 0.85, 2: 0.60, 3: 0.35}[priority]
        severity = round(clamp(severity_base + float(rng.normal(0, 0.08)), 0.15, 0.99), 2)

        is_active = i >= (n_incidents - 12)
        rows.append(
            {
                "incident_id": f"INC_{i + 1:04d}",
                "timestamp": w["timestamp"],
                "zone": classify_bengaluru_zone(lat, lon),
                "area": str(anchor["name"]),
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "nearest_node_id": _snap_to_nearest_node(lat, lon, nodes_df),
                "emergency_type": etype,
                "priority": priority,
                "severity_score": severity,
                "weather_condition": str(w["weather_condition"]),
                "status": "active" if is_active else "resolved",
                "data_source": "synthetic_incident_log",
            }
        )
    return pd.DataFrame(rows)


def generate_all_datasets(output_dir: Path | None = None, seed: int | None = None) -> Dict[str, pd.DataFrame]:
    """Generate and persist all synthetic Bengaluru datasets under data/synthetic/."""
    settings = get_settings()
    target_dir = output_dir or (settings.data_dir / "synthetic")
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed if seed is not None else settings.random_seed)

    logger.info("Generating synthetic Bengaluru datasets in %s ...", target_dir)
    nodes_df, edges_df = _generate_road_network(rng)
    hospitals_df = _generate_hospitals(nodes_df)
    ambulances_df = _generate_ambulances(nodes_df, rng)
    weather_df = _generate_weather(rng, days=90)
    traffic_df = _generate_traffic_observations(edges_df, weather_df, rng)
    demand_df = _generate_historical_demand(weather_df, rng)
    incidents_df = _generate_incidents(nodes_df, weather_df, rng, n_incidents=450)

    datasets = {
        "road_nodes": nodes_df,
        "road_edges": edges_df,
        "hospitals": hospitals_df,
        "ambulances": ambulances_df,
        "weather_conditions": weather_df,
        "traffic_observations": traffic_df,
        "historical_demand": demand_df,
        "emergency_incidents": incidents_df,
    }

    for name, df in datasets.items():
        out_path = target_dir / f"{name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("Saved %s (%d rows) -> %s", name, len(df), out_path.name)

    return datasets
