"""Single source of truth for every literature-based input of the V4.2 model.

Each entry: value (point), low, high, unit, source, treatment.
`make_table()` renders the parameter table used in the documentation, so the
numbers in the table and the numbers in the code cannot drift apart.

Status flags in `treatment`:
  [data]        taken directly from a published number
  [derived]     computed from published numbers by the stated formula
  [assumption]  researcher choice, anchored on the cited source; goes to sensitivity
  [placeholder] stand-in until the listed file is uploaded
"""

YEARS = list(range(2024, 2036))

# ----------------------------------------------------------------------------- regions
# 10 regions built from the 49 EXIOBASE 3 regions.
REGIONS = {
    "CHN": ["CN"],
    "USA": ["US"],
    "EU27": ["AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR",
             "HU", "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK"],
    "EUR_OTH": ["GB", "NO", "CH"],
    "JPN": ["JP"],
    "KOR_TWN": ["KR", "TW"],
    "IND": ["IN"],
    "AME_OTH": ["CA", "MX", "BR", "WL"],
    "APAC_OTH": ["ID", "AU", "WA"],
    "ROW": ["RU", "TR", "ZA", "WE", "WF", "WM"],
}
REGION_NAMES = list(REGIONS)

# ----------------------------------------------------------------------------- sectors
# 20 sectors keyed by NACE Rev.1.1 two-digit division (the numeric part of ExioCode).
SECTORS = {
    "AGR": [1, 2, 5],
    "MIN_ENERGY": [10, 11, 12],
    "MIN_OTHER": [13, 14],
    "FOOD": [15, 16],
    "TEXT_WOOD_PAPER": [17, 18, 19, 20, 21, 22],
    "REFINING": [23],
    "CHEM_PLASTIC": [24, 25],
    "NONMETAL_MIN": [26],
    "METALS": [27, 28],
    "MACH_VEHICLES": [29, 34, 35, 36, 37],
    "ELECTRONICS": [30, 31, 32, 33],
    "ELECTRICITY": [],            # i40.11.*, i40.12, i40.13 (assigned by code prefix below)
    "GAS_WATER_WASTE": [41, 90],  # + i40.2, i40.3
    "CONSTRUCTION": [45],
    "TRADE_HOTELS": [50, 51, 52, 55],
    "TRANSPORT": [60, 61, 62, 63],
    "ICT": [64, 72],              # telecom + computer services: AI data-centre deduction sector
    "FIN_REALEST_BUS": [65, 66, 67, 70, 71, 73, 74],
    "PUBLIC_EDU_HEALTH": [75, 80, 85, 99],
    "OTHER_SERVICES": [91, 92, 93, 95],
}
SECTOR_NAMES = list(SECTORS)
ICT = SECTOR_NAMES.index("ICT")


def exio_code_to_sector(code: str) -> str:
    """ExioCode like 'i40.11.a', 'i72', 'i13.20.11' -> one of SECTOR_NAMES."""
    c = code.lstrip("i")
    if c.startswith("40.1"):
        return "ELECTRICITY"
    if c.startswith("40."):
        return "GAS_WATER_WASTE"
    div = int(c.split(".")[0])
    for s, divs in SECTORS.items():
        if div in divs:
            return s
    raise KeyError(f"unmapped EXIOBASE industry code {code}")


# ----------------------------------------------------------------------------- parameters
def P(value, low=None, high=None, unit="", source="", treatment=""):
    return dict(value=value, low=low, high=high, unit=unit, source=source, treatment=treatment)


PARAMS = {
    # ---------------------------------------------------------------- calibration (layer 6 / 3)
    "E_DC_2024": P(415, 400, 430, "TWh",
                   "IEA (2025) Energy and AI: global data-centre electricity 2024 ≈ 415 TWh",
                   "[data] facility level (IT + cooling + other), incl. crypto excluded per IEA"),
    "E_AIDC_2025": P(155, None, None, "TWh",
                     "IEA (2026) Key Questions on Energy and AI via OWID: AI-focused DCs 155 of 485 TWh in 2025",
                     "[data] used ONLY to back out the 2024 level and as the 2025 budget anchor, never as a model target"),
    "AIDC_growth_2025": P(0.50, None, None, "",
                          "IEA (2026): AI-focused DC electricity +50% in 2025",
                          "[data] V4.3 total AI electricity growth target for I_2025 calibration"),
    "I_sat_low": P(4, unit="I_2024 = 1", source="U_sat × K_sat; FRED, Eloundou et al.", treatment="[scenario] K_sat assumption"),
    "I_sat_base": P(12, unit="I_2024 = 1", source="U_sat × K_sat; FRED, Eloundou et al.", treatment="[scenario] K_sat assumption"),
    "I_sat_high": P(21, unit="I_2024 = 1", source="U_sat × K_sat; FRED, Eloundou et al.", treatment="[scenario] K_sat assumption"),
    "accel_share_server": P(0.24, 0.20, 0.28, "", "IEA (2025) p56: 24% of server electricity; 15% of facility electricity", "[data] IT-only ~62 TWh, ~88 TWh allocating overhead proportionally"),
    "E_AI_2024": P(103.0, 88.0, 115.0, "TWh", "IEA (2026) AI-focused DCs: 155/1.5 ≈ 103; IEA (2025) accelerated servers ~62 IT / ~88 facility TWh", "[derived] facility-level; 88 TWh sensitivity"),
    "E_AI_2024_sensitivity": P(88.0, unit="TWh", source="IEA (2025) accelerated servers, overhead allocated", treatment="[derived] S1 base sensitivity only"),
    "omega_train_2024": P(0.40, 0.25, 0.65, "", "Epoch AI (2025) training/experiments/inference ~thirds; McKinsey (2025-12) 23.1 GW training, 20.9 GW inference", "[assumption] all non-inference AI compute"),
    "omega_train_2030": P(0.30, 0.15, 0.45, "", "same; inference share rising (IEA 2026: agents, reasoning)", "[assumption]"),
    "omega_train_2035": P(0.25, 0.10, 0.40, "", "same", "[assumption]"),

    # ---------------------------------------------------------------- budget anchors (AI total, facility level)
    "AI_base_2030": P(465, None, None, "TWh", "IEA (2026) central: AI-focused DCs triple 155→465 TWh 2025–2030", "[data]"),
    "AI_base_2035": P(650, 550, 750, "TWh",
                      "IEA (2025) Base Case DC 1,200 TWh in 2035 × assumed AI share 0.54 (2030 share 465/945 = 0.49, rising)",
                      "[assumption] IEA does not publish the 2035 AI split on its web pages; replace with the PDF figure if available"),
    "low_factor_2030": P(0.83, source="IEA (2026) table A.1; 0.68 AI deviation share", treatment="[derived]"),
    "low_factor_2035": P(0.73, source="IEA (2026) table A.1; 0.70 AI deviation share", treatment="[derived]"),
    "high_factor_2030": P(1.09, source="IEA (2026) table A.1; 0.68 AI deviation share", treatment="[derived]"),
    "high_factor_2035": P(1.48, source="IEA (2026) table A.1; 0.70 AI deviation share", treatment="[derived]"),
    "wide_low_factor_2030": P(0.59, source="IEA (2025) table A.1", treatment="[scenario] S3/S4 sensitivity"),
    "wide_high_factor_2030": P(1.47, source="IEA (2025) table A.1", treatment="[scenario] S3/S4 sensitivity"),
    "wide_low_factor_2035": P(0.47, source="IEA (2025) table A.1", treatment="[scenario] S3/S4 sensitivity"),
    "wide_high_factor_2035": P(1.57, source="IEA (2025) table A.1", treatment="[scenario] S3/S4 sensitivity"),
    "china_relative_sensitivity": P(0.80, source="CNNIC report 57 / FRED; 42.8%/56%, rounded upward", treatment="[assumption] differing population denominators; S1 base sensitivity"),

    # ---------------------------------------------------------------- adoption (layer 3)
    "x_bar": P(0.50, 0.30, 0.70, "share of work hours",
               "Eloundou et al. (2024, Science): with LLM-based software 47–56% of tasks could be done significantly faster",
               "[assumption] uniform ceiling across sectors (sector differences live in tau)"),
    "nu": P(None, 0.15, 0.45, "1/yr",
            "Fitted: FRED RPSGENAIASSISTWRKHRSALL (St. Louis Fed RPS), share of US work hours assisted by genAI, 2024Q4–2026Q3",
            "[derived] least squares on logit(x/x_bar); value filled at build time"),
    "adopt_rel_region": P(None, None, None, "",
                          "Microsoft AI Economy Institute, AI user share H2 2025 (via OWID grapher), population-weighted country averages",
                          "[data] sets regional t0 so x_r(2025.5)/x_US(2025.5) = user-share ratio"),
    "hh_xbar": P(0.60, 0.45, 0.80, "", "ceiling of personal AI use share", "[assumption]"),
    "w_hh": P(0.35, 0.20, 0.50, "",
              "Chatterji et al. (2025) Table 1: 53% non-work messages; OpenAI CFO, Bloomberg 2024-10-28: ~75% consumer subscriptions",
              "[assumption] 0.53 × 0.65 ≈ 0.35"),

    # ---------------------------------------------------------------- modes (layer 3)
    "assist_frac": P(0.57, 0.45, 0.65, "",
                     "Anthropic Economic Index (Feb 2025): augmentation 57% vs automation 43% (Claude.ai, Dec 2024–Jan 2025)",
                     "[data] split of non-agent tasks; held constant (scalar in Params)"),
    "agent_2024": P(0.015, 0.005, 0.04, "", "Gartner (2025-06-25): 2024 daily decisions 0%, enterprise software with agents <1%", "[assumption] constrained"),
    "agent_2035_low": P(0.20, None, None, "", "scenario", "[assumption]"),
    "agent_2035_mid": P(0.45, None, None, "", "scenario", "[assumption]"),
    "agent_2035_high": P(0.70, None, None, "", "scenario", "[assumption]"),
    "agent_max": P(0.90, None, None, "", "logistic ceiling for agent share", "[assumption]"),
    "c_assist": P(1.0, None, None, "", "normalisation", "[assumption] scale absorbed by calibration"),
    "c_auto": P(1.0, 0.5, 2.0, "", "no direct measurement", "[assumption]"),
    "c_agent": P(4.0, 4.0, 15.0, "",
                 "Anthropic Engineering (2025): agents ≈4× tokens of chat, multi-agent ≈15×",
                 "[data] tokens used as energy proxy"),
    "c_agent_coding_sensitivity": P(50, source="Bai et al. arXiv 2604.22750 v3; Wu et al. input/output energy; order of magnitude", treatment="[assumption] S3 base main gamma only"),
    "gamma": P(0.30, 0.20, 0.50, "1/yr", "Epoch AI Trends 1.34x FLOP/W per year (ln = 0.29); IEA (2026) p30 30-40%; model-efficiency gains treated as reinvested in larger models", "[derived] hardware and system efficiency"),
    "gamma_high": P(0.30, source="uniform gamma across S0-S4", treatment="[derived]"),
    "gamma_legacy": P(0.20, source="V4.2 continuity", treatment="[scenario] sensitivity"),
    "gamma_model_efficiency": P(0.50, source="Model-efficiency gains retained instead of reinvested", treatment="[scenario] sensitivity"),
    "pue_2024": P(1.25, 1.15, 1.35, "", "IEA (2025) Table A.1 hyperscale 1.14→1.09; all DC 1.41→1.21; Uptime (2025)", "[assumption] AI-site PUE"),
    "pue_2035": P(1.15, 1.10, 1.25, "", "IEA (2025) Table A.1", "[assumption] only ratio enters model"),

    # ---------------------------------------------------------------- Hawkes (layer 4)
    "n_assist": P(0.05, 0.0, 0.15, "", "no data", "[assumption] low range per framework"),
    "n_auto": P(0.10, 0.0, 0.25, "", "no data", "[assumption] low range per framework"),
    "n_agent": P(0.60, 0.30, 0.95, "", "micro pilot (AIDev) pending — see micro_results.json interface", "[placeholder] scenario interval"),
    "beta": P(365.0, 52.0, 8760.0, "1/yr", "kernel decay; 1/β ≈ 1 day (framework: 1/β ≪ 1 yr)", "[assumption] results sensitive only near n≈1"),

    # ---------------------------------------------------------------- feedback (layers 1/3/5)
    "eta": P(0.8, 0.6, 1.0, "", "USDA ERS TB-1929 tables 2 and 4, weighted own-price ~0.76–0.77", "[derived] S1 .6; S0/S3 .8; S2/S4 1"),
    "s_phi": P(0.15, 0.05, 0.25, "", "Bick, Blandin & Deming (2025) 5.2%; Eloundou et al. (2024); Graetz & Michaels (2018)", "[derived] adopted-firm labour saving; full pass-through"),
    "s_phi_high": P(0.25, source="same as s_phi", treatment="[derived] S2/S4"),
    "kappa": P(0.05, 0.02, 0.10, "", "IEA (2026) pp79-80: 13.5 EJ ~3%; IEA (2025) pp145,250 freight ~4%", "[derived] upper-bound basis"),
    "kappa_high": P(0.10, source="same as kappa", treatment="[derived] S1/S2/S4"),
    "w_P_electronics": P(0.85, source="McKinsey 2025-04 60% developers + 25% energizers; both map to ELECTRONICS", treatment="[derived] aggregated NACE 30-33"),
    "w_P_construction": P(0.15, source="McKinsey 2025-04 builders", treatment="[derived] NACE 45"),
    "rho_P": P(0.0, 0.0, 500.0, "M EUR / TWh", "IEA (2025): $500bn / 415 TWh ≈ 1100 M EUR/TWh", "[assumption] switch: 0 / 50 / 500"),
    "rho_P_low": P(50.0, None, None, "M EUR / TWh", "", "[assumption]"),
    "rho_P_high": P(500.0, None, None, "M EUR / TWh", "", "[assumption]"),
}

# Microsoft AI user share, H2 2025 (2025-12-31), % working-age (OWID grapher
# 'estimated-share-people-generative-ai'); population weights in millions (rounded).
MS_SHARE_H2_2025 = {
    "USA": [("US", 28.3, 340)],
    "CHN": [("CN", 16.3, 1410)],
    "EU27": [("DE", 28.6, 84), ("FR", 44.0, 68), ("IT", 27.8, 59), ("ES", 41.8, 48),
             ("PL", 28.5, 37), ("NL", 38.9, 18)],
    "EUR_OTH": [("GB", 38.9, 68), ("NO", 46.4, 5.5), ("CH", 34.8, 9)],
    "JPN": [("JP", 19.1, 124)],
    "KOR_TWN": [("KR", 30.7, 52), ("TW", 28.4, 23)],
    "IND": [("IN", 15.7, 1440)],
    "AME_OTH": [("CA", 35.0, 40), ("MX", 17.8, 130), ("BR", 17.1, 215), ("AR", 19.6, 46)],
    "APAC_OTH": [("ID", 12.7, 280), ("AU", 36.9, 27), ("VN", 23.5, 100), ("PH", 18.3, 115)],
    "ROW": [("RU", 8.0, 144), ("TR", 14.6, 86), ("ZA", 21.1, 62), ("SA", 26.2, 36),
            ("NG", 9.3, 225), ("EG", 13.4, 110)],
}
# World user share (Microsoft): household adoption path
MS_WORLD = [(2025.5, 15.1), (2026.0, 16.3), (2026.25, 17.8), (2026.5, 18.8)]
# US share of work hours assisted by genAI (FRED RPSGENAIASSISTWRKHRSALL), quarter mid-points
FRED_HOURS = [(2024.875, 4.1046), (2025.125, 4.6802), (2025.375, 4.9123), (2025.625, 5.7326),
              (2025.875, 5.5926), (2026.125, 5.9682), (2026.375, 6.2717), (2026.625, 5.3125)]

# Regional allocation of the 2024 AI data-centre deduction (IEA 2025: US 45%, China 25%,
# Europe 15% of total DC electricity; remaining 15% split by the author). AI-specific split
# is not published; total-DC shares are used as proxy.
DC_REGION_SHARE = {"USA": 0.45, "CHN": 0.25, "EU27": 0.12, "EUR_OTH": 0.03, "JPN": 0.04,
                   "KOR_TWN": 0.03, "IND": 0.01, "AME_OTH": 0.03, "APAC_OTH": 0.03, "ROW": 0.01}

# Real GDP growth (%), IMF WEO Oct 2026 where found in text; others are placeholders until
# the WEO country file is uploaded. Columns: 2025, 2026, 2027, 2028-31 (avg), 2032-35 (held).
GDP_GROWTH = {
    #            2025  2026  2027  28-31  32-35   status
    "USA":      (2.0,  2.3,  2.3,  2.0,   1.9,  "2026-27 WEO Oct-2026 text; 2025 & later placeholder"),
    "CHN":      (5.0,  4.4,  4.1,  3.6,   3.2,  "placeholder"),
    "EU27":     (1.4,  1.2,  1.3,  1.3,   1.2,  "placeholder"),
    "EUR_OTH":  (1.3,  1.2,  1.4,  1.5,   1.4,  "placeholder"),
    "JPN":      (1.1,  0.7,  0.6,  0.5,   0.5,  "placeholder"),
    "KOR_TWN":  (2.5,  2.0,  2.1,  2.0,   1.8,  "placeholder"),
    "IND":      (7.0,  6.4,  6.4,  6.3,   6.0,  "placeholder"),
    "AME_OTH":  (2.2,  2.1,  2.2,  2.3,   2.3,  "Brazil/Mexico/LatAm 2026-27 WEO text; rest placeholder"),
    "APAC_OTH": (4.0,  3.8,  3.9,  4.0,   3.8,  "placeholder"),
    "ROW":      (2.4,  1.0,  3.8,  3.2,   3.0,  "ME&CA 2026 −0.3/2027 6.3, SSA 4.5 (WEO text) blended; placeholder"),
}


def make_table():
    rows = []
    for k, d in PARAMS.items():
        rng = "" if d["low"] is None else f"[{d['low']}, {d['high']}]"
        rows.append((k, d["value"], rng, d["unit"], d["source"], d["treatment"]))
    return rows
