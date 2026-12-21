"""Country-by-country WEO aggregation, using user-approved geographic assignments."""
from pathlib import Path
import numpy as np
import pandas as pd
from params_sources import REGIONS, REGION_NAMES, YEARS


def load_gdp(data_dir, out_dir="outputs"):
    root, out = Path(data_dir), Path(out_dir)
    out.mkdir(exist_ok=True)
    path = next(root.glob("WEO*.xlsx"))
    c = pd.read_excel(path, sheet_name="Countries")
    comp = pd.read_excel(path, sheet_name="Country Group Composition")
    iso = pd.read_csv(next(root.glob("release_*/data/intermediate/iso_country_codes.csv")))
    iso_map = dict(zip(iso.iso_alpha_2, iso.iso_alpha_3))
    direct = {iso_map[k]: r for r, codes in REGIONS.items() for k in codes if not k.startswith("W")}
    def group(g):
        return set(comp.loc[comp.groupcode.eq(g), "countrycode"])
    central = set("ARM AZE GEO KAZ KGZ TJK TKM UZB".split())
    africa = set("DZA EGY LBY MAR TUN MRT SDN DJI SOM".split())
    buckets = {
        "WA": group("G505") | set("SGP HKG MAC NZL".split()) | central,
        "WL": group("G205") | {"PRI"},
        "WE": group("G903") | set("AND SMR LIE MCO VAT ISL".split()),
        "WF": group("G603") | africa,
        "WM": (group("G400") - africa - central) | {"ISR"},
    }
    dest = {"WA":"APAC_OTH", "WL":"AME_OTH", "WE":"ROW", "WF":"ROW", "WM":"ROW"}
    growth = c[c["INDICATOR.ID"].eq("NGDP_RPCH")].set_index("COUNTRY.ID")
    weights = c[c["INDICATOR.ID"].eq("NGDPD")].set_index("COUNTRY.ID")[2024]
    countries = c[["COUNTRY.ID", "COUNTRY"]].drop_duplicates()
    rows = []
    for code, name in countries.itertuples(index=False, name=None):
        hits = [b for b, members in buckets.items() if code in members] if code not in direct else ["direct"]
        region = direct.get(code) if code in direct else dest[hits[0]] if len(hits)==1 else None
        w = pd.to_numeric(weights.get(code, np.nan), errors="coerce")
        rates = pd.to_numeric(growth.loc[code, list(range(2025,2032))], errors="coerce") if code in growth.index else pd.Series(dtype=float)
        ok = len(rates)==7 and np.isfinite(rates).all() and np.isfinite(w) and w>0
        rows.append(dict(iso3=code, country=name, exio_bucket=hits[0] if len(hits)==1 else ",".join(hits),
                         region=region, assignment_count=len(hits), gdp_2024=w,
                         included=bool(ok), exclusion_reason="" if ok else "missing/nonpositive GDP or incomplete growth"))
    audit = pd.DataFrame(rows)
    audit.to_csv(out/"gdp_country_region_crosswalk.csv", index=False)
    excluded = audit[~audit.included]
    excluded.to_csv(out/"gdp_excluded_countries.csv", index=False)
    coverage = audit.groupby("region").apply(lambda d: pd.Series(dict(
        known_gdp_2024=d.gdp_2024.sum(), included_gdp_2024=d.loc[d.included,"gdp_2024"].sum(),
        coverage_share=d.loc[d.included,"gdp_2024"].sum()/d.gdp_2024.sum())),include_groups=False)
    coverage.to_csv(out/"gdp_region_coverage.csv")
    share = excluded.gdp_2024.sum()/audit.gdp_2024.sum()
    if audit.region.isna().any() or audit.assignment_count.ne(1).any():
        raise ValueError("STOP: WEO countries not assigned exactly once: " + str(audit.loc[audit.region.isna() | audit.assignment_count.ne(1),"iso3"].tolist()))
    if share > .01:
        raise ValueError(f"STOP: excluded GDP share {share:.6%} > 1%")
    indices = np.ones((len(YEARS),len(REGION_NAMES)))
    for r, name in enumerate(REGION_NAMES):
        d = audit[audit.region.eq(name) & audit.included]
        rates = growth.loc[d.iso3, list(range(2025,2032))].to_numpy(dtype=float)
        levels = np.column_stack([np.ones(len(d)), np.cumprod(1+rates/100,axis=1)])
        aggregate = d.gdp_2024.to_numpy() @ levels
        indices[:8,r] = aggregate/aggregate[0]
        for t in range(8,len(YEARS)):
            indices[t,r] = indices[t-1,r]*(indices[7,r]/indices[6,r])
    annual = pd.DataFrame(100*(indices[1:]/indices[:-1]-1),index=YEARS[1:],columns=REGION_NAMES)
    annual.index.name="year"
    annual.to_csv(out/"gdp_regional_growth.csv")
    status = dict(source=str(path), status="WEO Oct 2026 country aggregation; 2024 NGDPD weighted real GDP indices", excluded_known_gdp_share=float(share), missing_gdp_countries=audit.loc[audit.gdp_2024.isna(),"iso3"].tolist(), country_count=len(audit))
    import json
    (out/"gdp_status.json").write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding="utf-8")
    return indices, status


if __name__ == "__main__":
    import sys, json
    _, status = load_gdp(sys.argv[1])
    print(json.dumps(status,ensure_ascii=False,indent=2))
