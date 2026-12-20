import gradio as gr
import plotly.express as px
import plotly.graph_objects as go

from src.charts import MEDAL_COLORS, empty_fig, style
from src.filters import MEDAL_TYPES, apply_filters

TOP_N = 12
_CONTINENTS = {
    "Africa": "ALG ANG BDI BEN BOT BUR CAF CGO CHA CIV CMR COD COM CPV DJI EGY ERI ESW SWZ ETH GAB GAM GBS GEQ GHA GUI KEN LBA LBR LES MAD MAR MAW MLI MOZ MRI MTN NAM NGR NIG RSA RWA SEN SEY SLE SOM SSD STP SUD TAN TOG TUN UGA ZAM ZIM",
    "Americas": "ANT ARG ARU BAH BAR BER BIZ BOL BRA CAN CAY CHI COL CRC CUB DMA DOM ECU ESA GRN GUA GUY HAI HON ISV IVB JAM LCA MEX NCA PAN PAR PER PUR SKN SUR TTO URU USA VEN VIN",
    "Asia": "AFG BAN BHU BRN BRU CAM CHN HKG INA IND IRI IRQ JOR JPN KAZ KGZ KOR KSA KUW LAO LBN MAC MAS MDV MGL MYA NEP OMA PAK PHI PLE PRK QAT SGP SIN SRI SYR THA TJK TKM TLS TPE UAE UZB VIE YEM",
    "Europe": "ALB AND ARM AUT AZE BEL BIH BLR BUL CRO CYP CZE DEN ESP EST FIN FRA GBR GEO GER GRE HUN IRL ISL ISR ITA KOS LAT LIE LTU LUX MDA MKD MLT MNE MON NED NOR POL POR ROU RUS SMR SRB SUI SVK SLO SWE TUR UKR",
    "Oceania": "ASA AUS COK FIJ FSM GUM KIR MHL NRU NZL PLW PNG SAM SOL TGA TUV VAN",
}
CONTINENT = {code: name for name, codes in _CONTINENTS.items() for code in codes.split()}

# Plotly draws maps with ISO-3 codes, but Olympic (NOC) codes differ for some countries.
NOC_TO_ISO3 = {
    "ALG": "DZA", "ANG": "AGO", "ANT": "ATG", "ARU": "ABW", "BAH": "BHS", "BAN": "BGD",
    "BAR": "BRB", "BER": "BMU", "BHU": "BTN", "BIZ": "BLZ", "BOT": "BWA", "BRN": "BHR",
    "BRU": "BRN", "BUL": "BGR", "BUR": "BFA", "CAM": "KHM", "CAY": "CYM", "CGO": "COG",
    "CHA": "TCD", "CHI": "CHL", "CRC": "CRI", "CRO": "HRV", "DEN": "DNK", "ESA": "SLV",
    "FIJ": "FJI", "GAM": "GMB", "GBS": "GNB", "GEQ": "GNQ", "GER": "DEU", "GRE": "GRC",
    "GRN": "GRD", "GUA": "GTM", "GUI": "GIN", "HAI": "HTI", "HON": "HND", "INA": "IDN",
    "IRI": "IRN", "ISV": "VIR", "IVB": "VGB", "KOS": "XKX", "KSA": "SAU", "KUW": "KWT",
    "LAT": "LVA", "LBA": "LBY", "LES": "LSO", "LIB": "LBN", "MAD": "MDG", "MAS": "MYS",
    "MAW": "MWI", "MGL": "MNG", "MON": "MCO", "MRI": "MUS", "MTN": "MRT", "MYA": "MMR",
    "NCA": "NIC", "NED": "NLD", "NEP": "NPL", "NGR": "NGA", "NIG": "NER", "OMA": "OMN",
    "PAR": "PRY", "PHI": "PHL", "PLE": "PSE", "POR": "PRT", "PUR": "PRI", "RSA": "ZAF",
    "SAM": "WSM", "SEY": "SYC", "SKN": "KNA", "SLO": "SVN", "SOL": "SLB", "SRI": "LKA",
    "SUD": "SDN", "SUI": "CHE", "TAN": "TZA", "TGA": "TON", "TOG": "TGO", "TPE": "TWN",
    "UAE": "ARE", "URU": "URY", "VAN": "VUT", "VIE": "VNM", "VIN": "VCT", "ZAM": "ZMB",
    "ZIM": "ZWE",
}


def _by_country(f):
    """One row per country with its Gold, Silver, Bronze and Total."""
    t = (f.medals.groupby(["country_code", "country", "medal"]).size()
         .unstack("medal", fill_value=0).reset_index())
    for m in MEDAL_TYPES:
        if m not in t.columns:
            t[m] = 0
    t["Total"] = t[MEDAL_TYPES].sum(axis=1)
    return t


def medal_map(f) -> go.Figure:
    if f.medals.empty:
        return empty_fig("No medals for this selection", height=480)
    t = _by_country(f)
    t["iso3"] = t["country_code"].map(lambda c: NOC_TO_ISO3.get(c, c))
    fig = px.choropleth(
        t, locations="iso3", color="Total", hover_name="country",
        hover_data={"iso3": False, "Total": True, "Gold": True, "Silver": True, "Bronze": True},
        color_continuous_scale="Blues")
    fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth")
    fig.update_layout(coloraxis_colorbar=dict(title="Medals", thickness=12, len=0.7))
    return style(fig, "Medals by country (grey = no medal)", height=480)


def medal_hierarchy(f) -> go.Figure:
    if f.medals.empty:
        return empty_fig("No medals for this selection", height=520)
    m = f.medals.assign(continent=f.medals["country_code"].map(CONTINENT).fillna("Other"))
    d = m.groupby(["continent", "country", "discipline", "medal"]).size().reset_index(name="n")
    fig = px.treemap(
        d, path=[px.Constant("All medals"), "continent", "country", "discipline", "medal"],
        values="n", color="medal", color_discrete_map={"(?)": "#DCE6F4", **MEDAL_COLORS})
    fig.update_traces(maxdepth=3, root_color="#F3F6FB",
                      hovertemplate="%{label}<br>%{value} medals<extra></extra>")
    fig.update_layout(showlegend=False)
    return style(fig, "Medal hierarchy: continent > country > sport > medal (click to zoom)", height=520)


def grouped_bars(f) -> go.Figure:
    if f.medals.empty:
        return empty_fig("No medals for this selection", height=520)
    t = _by_country(f).sort_values(["Gold", "Silver", "Bronze"], ascending=False).head(TOP_N)
    order = t["country"].tolist()
    long = t.melt(id_vars="country", value_vars=MEDAL_TYPES, var_name="medal", value_name="medals")
    fig = px.bar(long, x="country", y="medals", color="medal", barmode="group",
                 color_discrete_map=MEDAL_COLORS,
                 category_orders={"country": order, "medal": MEDAL_TYPES},
                 labels={"country": "", "medals": "Medals", "medal": ""})
    fig.update_xaxes(tickangle=-30)
    fig = style(fig, f"Gold, silver and bronze side by side (top {len(order)})", height=520)
    fig.update_layout(legend=dict(y=-0.4), margin=dict(b=150))  
    return fig


def update(countries, sports, medal_types):
    f = apply_filters(countries, sports, medal_types)
    return medal_map(f), medal_hierarchy(f), grouped_bars(f)


def build(filters):
    gr.Markdown("### Medals around the world")
    world = gr.Plot(show_label=False)
    with gr.Row():
        hierarchy = gr.Plot(show_label=False)
        bars = gr.Plot(show_label=False)
    return [(update, list(filters), [world, hierarchy, bars])]


if __name__ == "__main__":
    f = apply_filters()
    t = _by_country(f)
    print("countries with medals:", len(t), "| total medals:", int(t["Total"].sum()))
    print(t.sort_values("Total", ascending=False).head(5).to_string(index=False))
    unknown = sorted(set(f.medals.loc[~f.medals["country_code"].isin(CONTINENT), "country_code"]))
    print("codes not in the continent table:", unknown)