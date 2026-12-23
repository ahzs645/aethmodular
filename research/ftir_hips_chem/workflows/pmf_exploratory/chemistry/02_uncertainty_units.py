"""What SPARTAN's XRF uncertainties are per: the scatter of elements near zero against UNC read three ways.

Also compares species measured twice (XRF and ions), for a proportional error.
"""

from pmf_chem import *

rf = raw()
V = rf["Sampled volume"].median()
U = dict(
    Tin=(0.0297, 0.0181),
    Copper=(0.0247, 0.0150),
    Cadmium=(0.0092, 0.0056),
    Nickel=(0.0068, 0.0042),
    Antimony=(0.0265, 0.0161),
)
for s, (m, u) in U.items():
    v = rf[s].dropna() * 1000
    sd = 1.4826 * (v - v.median()).abs().median()
    print(
        s,
        "robust sd ng/m3",
        round(sd, 2),
        "| as ng/m3",
        u,
        "| as ug/filter",
        round(u / V * 1000, 2),
        "| as ug/cm2*3.53",
        round(u * 3.53 / V * 1000, 2),
        " MDL/3 cm2",
        round(m * 3.53 / V * 1000 / 3, 2),
    )


# replicate species
def ods(x, y, f):
    d = (rf[x] - 0).to_frame("x").join(rf[y].rename("y")).dropna()
    r_ = d.y / d.x
    sl = np.polyfit(d.x, d.y, 1)
    res = d.y - np.polyval(sl, d.x)
    print(
        x,
        y,
        "n",
        len(d),
        "med ratio",
        r_.median().round(3),
        "fit",
        sl.round(3),
        "r",
        d.corr().iloc[0, 1].round(3),
        "robust resid sd",
        round(1.4826 * res.abs().median(), 4),
        "rel resid",
        round(1.4826 * (res / np.polyval(sl, d.x)).abs().median(), 3),
    )


ods("Sulfur", "Sulfate", 3)
ods("Potassium (element)", "Potassium", 1)
ods("Calcium (element)", "Calcium", 1)
ods("Sodium (element)", "Sodium", 1)
ods("HIPS BC", "EC (FTIR)", 1)
ods("Sulfate", "Ammonium", 1)
t = rf[["Sulfur", "Sulfate", "Potassium (element)", "Potassium"]].dropna()
t["S"] = t.Sulfate / t.Sulfur
t["K"] = t.Potassium / t["Potassium (element)"]
t["q"] = pd.to_datetime(rf.date).dt.to_period("Q").astype(str)
print(t.groupby("q")[["S", "K"]].agg(["median", "count"]).round(2).T.to_string())
