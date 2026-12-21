"""Sector task intensity tau (relative only).

Chain: AEI O*NET task usage shares -> O*NET-SOC (task statements) -> SOC 6-digit
       -> OEWS May-2024 national industry-specific employment (NAICS 4-digit x SOC)
       -> NAICS -> NACE section -> 20 model sectors -> divide by US sector output (EXIOBASE).
Assumption (framework): same task composition for a sector in every region -> tau tiled.

Inputs are discovered by column names, not file names, because AEI release layouts differ.
"""
import glob
import os
import numpy as np
import pandas as pd

from params_sources import SECTOR_NAMES


def naics_to_sector(code) -> str:
    c = str(code).strip().split(".")[0]
    c = "".join(ch for ch in c if ch.isdigit())
    if not c:
        return None
    two, three, four = c[:2], c[:3], c[:4]
    if two == "11":
        return "AGR"
    if two == "21":
        if three in ("211", "213") or four == "2121":
            return "MIN_ENERGY"
        return "MIN_OTHER"
    if two == "22":
        return "ELECTRICITY" if four == "2211" else "GAS_WATER_WASTE"
    if two == "23":
        return "CONSTRUCTION"
    if two in ("31", "32", "33"):
        m = {"311": "FOOD", "312": "FOOD", "324": "REFINING", "325": "CHEM_PLASTIC", "326": "CHEM_PLASTIC",
             "327": "NONMETAL_MIN", "331": "METALS", "332": "METALS", "334": "ELECTRONICS",
             "335": "ELECTRONICS"}
        if three in m:
            return m[three]
        if three in ("313", "314", "315", "316", "321", "322", "323"):
            return "TEXT_WOOD_PAPER"
        return "MACH_VEHICLES"   # 333, 336, 337, 339
    if two in ("42", "44", "45") or three in ("721", "722"):
        return "TRADE_HOTELS"
    if two in ("48", "49"):
        return "ICT" if three in ("491", "492") else "TRANSPORT"   # post & couriers = NACE 64
    if two == "51":
        if four in ("5112", "5132") or three in ("517", "518", "519"):
            return "ICT"                                           # software publishers, telecom, hosting
        if three in ("511", "513"):
            return "TEXT_WOOD_PAPER"                               # publishing (NACE 22)
        return "OTHER_SERVICES"                                    # 512 film, 515/516 broadcasting (NACE 92)
    if two in ("52", "53", "55"):
        return "FIN_REALEST_BUS"
    if two == "54":
        return "ICT" if four == "5415" else "FIN_REALEST_BUS"      # 5415 = NACE 72; 5417 R&D = 73
    if two == "56":
        return "GAS_WATER_WASTE" if three == "562" else "FIN_REALEST_BUS"
    if two in ("61", "62", "92", "99"):
        return "PUBLIC_EDU_HEALTH"
    if two in ("71", "81"):
        return "OTHER_SERVICES"
    return None


def _read_any(path):
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_aei_task_shares(root):
    """Return Series task_text(lower) -> share (sums to 1), averaged over the Claude.ai and
    1P API files found under root (each normalised first)."""
    shares = []
    for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        try:
            head = pd.read_csv(f, nrows=5)
        except Exception:
            continue
        cols = set(head.columns)
        if {"facet", "variable", "value"} <= cols and ("cluster_name" in cols):
            df = pd.read_csv(f, low_memory=False)
            m = (df.facet == "onet_task") & df.variable.astype(str).str.endswith("_pct")
            if "geography" in df:
                m &= df.geography.astype(str).str.lower().eq("global")
            d = df[m]
            if d.empty:
                continue
            s = d.groupby(d.cluster_name.astype(str).str.strip().str.lower())["value"].sum()
            s = s[~s.index.isin(["none", "not_classified", "nan"])]
            shares.append((f, s / s.sum()))
        elif {"task_name", "pct"} <= cols:                  # release_2025_02_10 style
            df = pd.read_csv(f)
            s = df.groupby(df.task_name.str.strip().str.lower())["pct"].sum()
            shares.append((f, s / s.sum()))
    if not shares:
        raise FileNotFoundError("no AEI task-share file recognised under " + root)
    unique = []
    for f, s in shares:
        if not any(s.index.equals(previous.index) and
                   np.allclose(s.values, previous.values, rtol=0, atol=1e-15)
                   for _, previous in unique):
            unique.append((f, s))
    shares = unique  # raw/enriched and copied releases may repeat the same distribution
    allidx = sorted(set().union(*[s.index for _, s in shares]))
    avg = sum(s.reindex(allidx).fillna(0) for _, s in shares) / len(shares)
    return avg / avg.sum(), [f for f, _ in shares]


def load_task_statements(root):
    files = glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    files += glob.glob(os.path.join(root, "**", "*.xlsx"), recursive=True)
    for f in files:
        head = pd.read_excel(f, nrows=0) if f.endswith(".xlsx") else pd.read_csv(f, nrows=0)
        cols = {c.lower(): c for c in head.columns}
        code = next((cols[c] for c in cols if "soc" in c and "code" in c), None)
        task = cols.get("task")
        if code and task:
            df = _read_any(f)
            return df[[code, task]].rename(columns={code: "soc", task: "task"}), f
    raise FileNotFoundError("O*NET task statements (columns 'O*NET-SOC Code', 'Task') not found under " + root)


def load_oews(path_or_dir):
    files = [path_or_dir] if os.path.isfile(path_or_dir) else \
        glob.glob(os.path.join(path_or_dir, "**", "nat4d*.xlsx"), recursive=True)
    if not files:
        raise FileNotFoundError("OEWS nat4d_M2024_dl.xlsx not found (unzip oesm24in4.zip)")
    df = pd.read_excel(files[0])
    df.columns = [c.upper() for c in df.columns]
    if "O_GROUP" in df:
        df = df[df.O_GROUP.astype(str).str.lower() == "detailed"]
    df["TOT_EMP"] = pd.to_numeric(df.TOT_EMP, errors="coerce")
    df = df.dropna(subset=["TOT_EMP"])
    df["sector"] = df.NAICS.map(naics_to_sector)
    return df[["NAICS", "OCC_CODE", "TOT_EMP", "sector"]], files[0]


def remap_soc2010(soc_use, employment, crosswalk):
    """BLS 2010->2018; split one-to-many using destination OEWS employment."""
    cw = pd.read_excel(crosswalk, header=8, dtype=str)
    cw = cw.iloc[:, [0,2]].copy()
    cw.columns = ["old", "new"]
    for col in cw:
        cw[col] = cw[col].str.extract(r"(\d{2}-\d{4})",expand=False)
    cw = cw.dropna().drop_duplicates()
    mapped = {}
    for soc, mass in soc_use.items():
        targets = cw.loc[cw.old.eq(soc),"new"].tolist() or [soc]
        weights = employment.reindex(targets).fillna(0)
        if len(targets)==1:
            weights.iloc[0]=1
        elif weights.sum()<=0:
            targets, weights = [soc], pd.Series([1.])
        weights = weights/weights.sum()
        for target, weight in zip(targets,weights):
            mapped[target] = mapped.get(target,0.) + mass*weight
    return pd.Series(mapped)


def build_tau(aei_root, oews_path, x_us_sector, x_floor_share=1e-4):
    """Returns tau (20,) with output-weighted mean 1 and diagnostics."""
    task_share, aei_files = load_aei_task_shares(aei_root)
    ts, ts_file = load_task_statements(aei_root)
    ts["task_l"] = ts.task.astype(str).str.strip().str.lower()
    ts["soc6"] = ts.soc.astype(str).str[:7]
    ts = ts.drop_duplicates(["task_l", "soc6"])
    nsoc = ts.groupby("task_l").soc6.transform("count")
    ts["w"] = 1.0 / nsoc
    m = ts.merge(task_share.rename("share"), left_on="task_l", right_index=True, how="inner")
    matched = task_share[task_share.index.isin(m.task_l)].sum()
    soc_use = (m.share * m.w).groupby(m.soc6).sum()

    oews, oews_file = load_oews(oews_path)
    emp = oews.groupby(["OCC_CODE", "sector"]).TOT_EMP.sum()
    emp_share = emp / emp.groupby(level=0).transform("sum")
    coverage_before = float(soc_use[soc_use.index.isin(emp_share.index.get_level_values(0))].sum()/soc_use.sum())
    crosswalk = os.path.join(aei_root,"soc_2010_to_2018_crosswalk.xlsx")
    if os.path.isfile(crosswalk):
        soc_use = remap_soc2010(soc_use,emp.groupby(level=0).sum(),crosswalk)
    covered = soc_use[soc_use.index.isin(emp_share.index.get_level_values(0))]
    sec_use = pd.Series(0.0, index=SECTOR_NAMES)
    for soc, u in covered.items():
        for sec, w in emp_share.loc[soc].items():
            if sec in sec_use.index:
                sec_use[sec] += u * w
    x = np.maximum(np.asarray(x_us_sector, float), x_floor_share * np.sum(x_us_sector))
    tau = sec_use.values / x
    tau = tau / (np.sum(tau * x) / np.sum(x))
    diag = dict(aei_files=aei_files, task_statements=ts_file, oews=oews_file,
                soc_share_in_oews_before=coverage_before,
                soc_crosswalk=crosswalk if os.path.isfile(crosswalk) else None,
                task_share_matched=float(matched), soc_share_in_oews=float(covered.sum() / soc_use.sum()),
                sector_usage=sec_use.to_dict())
    return tau, diag


def standin_tau():
    """Placeholder until AEI + OEWS files are uploaded: tau = 1 for all sectors (no sector
    differentiation). Flagged STAND-IN."""
    return np.ones(len(SECTOR_NAMES)), dict(source="STAND-IN tau = 1 (uniform)")
