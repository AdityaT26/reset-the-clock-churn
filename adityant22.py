# %% [markdown]
# # Reset the Clock: a churn PoC for Company A
# **GCI World 2026 September · Final Assignment · Omnicampus: adityant22**
#
# This notebook reproduces every number and chart in the slide deck.
#
# **How to run.** Put this notebook next to the `telecom/` folder (the one holding `Client.csv` and `Record.csv`).
# On Google Colab, mount Drive and `%cd` into that folder first (cell 1.2).
# Runtime is about 10 to 15 minutes on a laptop CPU, mostly the cross-validation in section 6.
#
# **The idea in brief.** Churn follows a *contract clock* that starts when a customer gets a phone.
# For customers still on their first phone, risk doubles at month 11 and an upgrade restarts the clock.
# We score who is close to that point, rank them by money at risk, match each to an offer that pays
# and test the whole thing with a randomized pilot.
#
# **Sections**
# 1. Setup and data loading
# 2. Data quality and cleaning
# 3. EDA: four patterns that drive the proposal
# 4. Robustness checks (bootstrap and split-half)
# 5. Problem definition and feature engineering
# 6. Models: Logistic Regression vs Random Forest vs XGBoost vs LightGBM
# 7. What the model learned (SHAP), the real-world churn correction and a calibration check
# 8. Business impact: size of the prize, offer menu, fair comparison, sensitivity, unit economics
# 9. Beyond campaigns: what the contract itself is worth
# 10. Pilot design (sample size) and summary of slide numbers

# %% [markdown]
# ## 1. Setup and data loading
# ### 1.1 Libraries

# %%
import os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
import lightgbm as lgb
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 120)
SEED = 42
FIG = Path("figs"); FIG.mkdir(exist_ok=True)

# One consistent chart style for every slide figure.
# Colours: blue = main series, orange = comparison, aqua = third, grey = context/baseline.
GREEN, WARM, GREEN_LT, GREY = "#1e6b47", "#b4532a", "#9ccbae", "#a3a9a3"   # checked for colour-blind separation
INK, INK2, GRID = "#1c211e", "#565c57", "#e4e6e2"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 12,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 14, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    if len(fig.axes) == 1 or name.startswith("fig8"):           # slide copy: the slide headline replaces the chart title
        for a in fig.axes: a.set_title("")
        fig.savefig(FIG / name.replace(".png", "_slide.png"), bbox_inches="tight", facecolor="white")
    plt.show()

# %% [markdown]
# ### 1.2 Load and merge the two tables
# `Record.csv` holds usage, billing and call quality plus the `churn` target. `Client.csv` holds account,
# handset and household data. Both have one row per `Customer_ID`, so we join them 1:1.

# %%
# On Colab, uncomment:
# from google.colab import drive; drive.mount('/content/drive')
# %cd "/content/drive/MyDrive/Final Assignment"
client = pd.read_csv("telecom/Client.csv")
record = pd.read_csv("telecom/Record.csv")
print("Client:", client.shape, "| Record:", record.shape)
assert client.Customer_ID.is_unique and record.Customer_ID.is_unique
df = record.merge(client, on="Customer_ID", how="inner", validate="one_to_one")
print("Merged:", df.shape)
print("Churn rate in this sample: {:.2%}".format(df.churn.mean()))

# %% [markdown]
# ## 2. Data quality and cleaning
# Three things to handle before any analysis:
# * **Missing values.** Household/demographic columns are 20 to 50% missing. We keep "missing" as its own
#   category instead of dropping rows (dropping would throw away most of the data).
# * **Impossible values.** A few negative revenues (billing credits) and negative equipment ages. We clip them.
# * **The 50% churn rate is not real.** This is the Cell2Cell tournament sample, where churners were
#   oversampled to 50%. The source paper reports the carrier's real monthly churn at about **1.8%**
#   (Lemmens & Croux, 2006). All patterns below compare groups *inside* the sample, which oversampling
#   does not distort. Any money figure is computed only after rescaling to 1.8% (section 7.2).

# %%
miss = df.isna().mean().sort_values(ascending=False)
print("Columns with >20% missing:\n", (miss[miss > 0.2] * 100).round(1).to_string())
print("\nNegative rev_Mean:", (df.rev_Mean < 0).sum(), "| negative eqpdays:", (df.eqpdays < 0).sum())

df["rev_Mean"] = df["rev_Mean"].clip(lower=0)
df["eqpdays"] = df["eqpdays"].clip(lower=0)

# %% [markdown]
# ## 3. EDA: four patterns that drive the proposal
# We looked at the data from several angles (money, lifecycle, network quality, household)
# and then checked what a simple model still got wrong. Four patterns held up every time. Each one below is a
# churn-rate comparison between groups.
#
# Helper features used in this section (rebuilt formally in section 5):
# * `original_phone`: the customer still has the handset they joined with (phone age is about the same as tenure).
# * `clock_m`: months since the customer's last *contract event*: tenure for original-phone customers, phone age for upgraders.

# %%
df["phone_age_m"] = df.eqpdays / 30.4
df["original_phone"] = df.eqpdays >= (df.months - 1) * 30.4
df["lapsed_lines"] = df.uniqsubs - df.actvsubs
df["mou_trend"] = df.avg3mou / df.avg6mou.where(df.avg6mou > 0)

def churn_by(frame, col, bins=None, min_n=300):
    s = frame[col] if bins is None else pd.cut(frame[col], bins)
    t = frame.groupby(s, observed=True).churn.agg(["mean", "size"])
    return t[t["size"] >= min_n]

# %% [markdown]
# ### 3.1 Pattern 1: the contract cliff at month 11
# Churn sits around 30% while the first one-year contract runs, then **almost doubles at month 11** (65%).
# Every customer reaches this point. What differs is what happens next. Customers who upgraded their phone settle back
# to about 45%, while customers still on their first phone stay at 53 to 60% and drift upward.

# %%
orig = df[df.original_phone]
upg = df[~df.original_phone]
t_orig = churn_by(orig, "months", bins=np.arange(5.5, 37.5, 1))
t_upg = churn_by(upg, "months", bins=np.arange(5.5, 37.5, 1))
xo = [iv.right - 0.5 for iv in t_orig.index]; xu = [iv.right - 0.5 for iv in t_upg.index]

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.axvspan(10.5, 13.5, color=WARM, alpha=0.08, lw=0)
ax.plot(xo, t_orig["mean"] * 100, color=GREEN, lw=2.4, marker="o", ms=4, label="Still on first phone")
ax.plot(xu, t_upg["mean"] * 100, color=GREY, lw=2, marker="o", ms=3, label="Upgraded since joining")
ax.axhline(df.churn.mean() * 100, color=INK2, lw=1, ls=":")
ax.text(36.3, df.churn.mean() * 100 + 0.8, "sample average", color=INK2, fontsize=10, ha="right")
ax.annotate("Month 11: 65%", xy=(11, t_orig.loc[t_orig.index[[iv.right == 11.5 for iv in t_orig.index]], "mean"].iloc[0] * 100),
            xytext=(15, 69), color=INK, fontsize=11, arrowprops=dict(arrowstyle="-", color=INK2))
ax.set_xlabel("Months as a customer"); ax.set_ylabel("Churn rate in sample (%)")
ax.set_ylim(20, 75); ax.set_xlim(5.5, 36.5)
ax.legend(loc="lower right"); ax.set_title("Churn doubles at month 11 and stays high for customers who never upgrade")
save(fig, "fig1_clock.png")
print(t_orig.loc[[iv for iv in t_orig.index if 7 <= iv.right <= 15]].round(3))

# %% [markdown]
# ### 3.2 Pattern 2: an upgrade resets the clock
# For customers who upgraded (and so re-contracted), risk restarts low and climbs with phone age.
# The upgrade is the lever, because it moves a customer from the right of the curve back to the left.

# %%
bins = [-1, 3, 6, 9, 11, 13, 15, 18, 24, 60]
t_reset = churn_by(upg[upg.months >= 18], "phone_age_m", bins=bins)
labels = ["0-3", "3-6", "6-9", "9-11", "11-13", "13-15", "15-18", "18-24", "24+"]
fig, ax = plt.subplots(figsize=(9, 4.4))
cols = [GREEN if 3 <= i <= 5 else GREY for i in range(len(t_reset))]   # highlight the renewal window
bars = ax.bar(labels[:len(t_reset)], t_reset["mean"] * 100, color=cols, width=0.7)
for b, v in zip(bars, t_reset["mean"] * 100):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", color=INK, fontsize=10)
ax.text(4, 66, "renewal window: act here", ha="center", fontsize=10.5, color=GREEN, fontweight="bold")
ax.set_xlabel("Months since last upgrade (customers with 18+ months tenure)")
ax.set_ylabel("Churn rate in sample (%)"); ax.set_ylim(0, 72)
ax.set_title("After an upgrade, risk restarts at ~35% and climbs again")
save(fig, "fig2_reset.png")
print(t_reset.round(3))

# %% [markdown]
# ### 3.3 Pattern 3: event triggers the company can see coming
# * **Household line lost:** another line on the same account has already disconnected (`uniqsubs > actvsubs`).
# * **Usage decay:** last-3-month minutes below 80% of the 6-month level.
# * **Budget handset:** phone price of $30 or less.
#
# Each bar compares churn with and without the trigger. Whiskers are 95% bootstrap intervals.

# %%
rng = np.random.default_rng(SEED)
def gap_ci(mask_hi, mask_lo, n_boot=300):
    y = df.churn.values; hi = np.where(mask_hi)[0]; lo = np.where(mask_lo)[0]
    boots = [(y[rng.choice(hi, len(hi))].mean() - y[rng.choice(lo, len(lo))].mean()) * 100 for _ in range(n_boot)]
    return y[hi].mean() * 100, y[lo].mean() * 100, np.percentile(boots, [2.5, 97.5])

triggers = {
    "Household line\nalready lost": (df.lapsed_lines > 0, df.lapsed_lines <= 0),
    "Usage fell\n>20% (3 vs 6 mo)": (df.mou_trend < 0.8, df.mou_trend.between(0.95, 1.05)),
    "Budget handset\n(<= $30)": (df.hnd_price <= 30, df.hnd_price > 150),
    "Phone older\nthan 2 years": ((df.eqpdays > 730) & (df.months >= 15), (df.eqpdays < 180) & (df.months >= 15)),
}
rows = []
for name, (h, l) in triggers.items():
    a, b, ci = gap_ci(h.fillna(False).values, l.fillna(False).values)
    rows.append((name, a, b, ci[0], ci[1], int(h.fillna(False).sum())))
trig = pd.DataFrame(rows, columns=["trigger", "with", "without", "gap_lo", "gap_hi", "n_with"])
trig["gap"] = trig["with"] - trig["without"]
print(trig.round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4.4))
yy = np.arange(len(trig))
ax.barh(yy + 0.18, trig["with"], height=0.34, color=WARM, label="With trigger")
ax.barh(yy - 0.18, trig["without"], height=0.34, color=GREY, label="Comparison group")
for i, r in trig.iterrows():
    ax.text(r["with"] + 0.8, i + 0.18, f"{r['with']:.0f}%  (+{r['gap']:.0f} pts)", va="center", fontsize=10, color=INK)
    ax.text(r["without"] + 0.8, i - 0.18, f"{r['without']:.0f}%", va="center", fontsize=10, color=INK2)
ax.set_yticks(yy); ax.set_yticklabels(trig.trigger); ax.invert_yaxis()
ax.set_xlim(0, 85); ax.set_xlabel("Churn rate in sample (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2); ax.set_title("Visible events that come before churn")
save(fig, "fig3_triggers.png")

# %% [markdown]
# ### 3.4 Pattern 4: lost revenue is concentrated, risk is not
# Every revenue band churns at roughly the same rate, but the top 20% of customers by bill account for far more
# of the revenue lost. So the ranking has to weigh **money at risk** as well as risk.

# %%
d = df.copy(); d["dec"] = pd.qcut(d.rev_Mean.rank(method="first"), 10, labels=False) + 1
g = d.groupby("dec").apply(lambda x: pd.Series({"churn": x.churn.mean(), "lost_rev": x.rev_Mean[x.churn == 1].sum()}))
g["share_lost"] = g.lost_rev / g.lost_rev.sum() * 100
top20 = g.share_lost.loc[[9, 10]].sum()
print(g.round(3)); print(f"Top 20% of customers by bill = {top20:.1f}% of churned revenue")

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.bar(g.index, g.share_lost, color=[GREEN if i >= 9 else GREY for i in g.index], width=0.7)
for i, v in zip(g.index, g.share_lost):
    ax.text(i, v + 0.6, f"{v:.0f}%", ha="center", fontsize=10, color=INK)
ax.set_xticks(g.index); ax.set_xticklabels([f"D{int(i)}" for i in g.index])
ax.set_xlabel("Monthly bill decile (D1 lowest, D10 highest)"); ax.set_ylabel("Share of churned revenue (%)")
ax.set_title(f"Top 20% of customers carry {top20:.0f}% of the revenue lost to churn")
save(fig, "fig4_value.png")

# %% [markdown]
# ### 3.5 What we checked and dropped
# * **Demographics** (income, marital status, adults, home ownership, vehicles) move churn by 3 to 4 points at most,
#   against about 30 for the contract cliff, so they are not useful as levers. Length of residence moves it about 8 points (people who move house) and we keep it as context only.
# * **Network quality:** the dropped-call *rate* adds about 3 to 6 points for mid-usage customers. Raw counts stop mattering
#   once usage is controlled for, so this stays a secondary signal.
# * **Account spending limit (`asl_flag`):** customers *with* a limit actually have **more** overage and the flag sits
#   almost only in lower credit classes. It is a credit-control tool, so "add spending limits to stop bill shock"
#   is not supported by this data.
# * **Customer-care calls:** callers churn *less*. About half of that is just heavier usage and the rest holds for heavy users.
# * **Ethnicity:** left out of the model on purpose. Targeting offers by ethnicity would be unacceptable.

# %%
print("Overage by spending-limit flag (median $, share with any overage):")
print(df.groupby("asl_flag").ovrrev_Mean.agg(median="median", any_overage=lambda s: (s > 0).mean()).round(3))
print("\nSpending limit by credit class letter (share with asl=Y):")
print(df.groupby(df.crclscod.str[0]).asl_flag.apply(lambda s: (s == "Y").mean()).loc[list("ABCDEZ")].round(2))
for c in ["income", "marital", "adults", "ownrent"]:
    t = df.groupby(df[c].fillna("missing").astype(str)).churn.mean() * 100
    print(f"{c}: churn range {t.min():.1f}% to {t.max():.1f}%")

# %% [markdown]
# ## 4. Robustness: do the patterns survive resampling?
# A pattern found once could be luck. We recompute every gap on 300 bootstrap resamples and on two random halves
# of the data. A pattern is kept only if its interval excludes zero and both halves agree.

# %%
cands = {
    "Contract cliff (m11-13 vs m7-9)": (df.months.between(11, 13), df.months.between(7, 9)),
    "Phone 2y+ vs <6mo (tenure 15+)": triggers["Phone older\nthan 2 years"],
    "Budget vs premium handset": triggers["Budget handset\n(<= $30)"],
    "Usage decay": triggers["Usage fell\n>20% (3 vs 6 mo)"],
    "Household line lost": triggers["Household line\nalready lost"],
    "High dropped-call rate (top vs bottom 20%)": None,
}
dr = df.drop_vce_Mean / df.plcd_vce_Mean.where(df.plcd_vce_Mean > 0)
cands["High dropped-call rate (top vs bottom 20%)"] = (dr > dr.quantile(.8), dr < dr.quantile(.2))
half = rng.random(len(df)) < 0.5
y = df.churn.values
rob = []
for k, (h, l) in cands.items():
    h = h.fillna(False).values; l = l.fillna(False).values
    a, b, ci = gap_ci(h, l)
    g1 = (y[h & half].mean() - y[l & half].mean()) * 100; g2 = (y[h & ~half].mean() - y[l & ~half].mean()) * 100
    rob.append((k, a - b, ci[0], ci[1], g1, g2))
rob = pd.DataFrame(rob, columns=["pattern", "gap_pts", "ci_lo", "ci_hi", "half_1", "half_2"]).round(1)
print(rob.to_string(index=False))

# %% [markdown]
# ## 5. Problem definition and feature engineering
# **Business question.** *Which customers are about to leave, which of them are worth saving and what offer saves
# them at a profit?*
#
# **ML task.** Binary classification. Target `churn` (1 = left 31 to 60 days after the snapshot). The 30-day gap
# before the churn window is the company's action window.
#
# **Why churn and not revenue or usage?** EDA showed the strongest, most actionable structure in churn
# (the contract clock) and lost customers are the largest controllable cost in a saturated market.
#
# **Engineered features** (all from the client data):
# * `clock_m`: months since last contract event (tenure if original phone, else phone age). The key feature.
# * `near_anniv`: within one month of a 12-month anniversary.
# * `original_phone`, `phone_to_tenure`: has the customer ever upgraded and how old is the phone relative to tenure.
# * `lapsed_lines`: household lines already disconnected.
# * `mou_trend`, `rev_trend`, `cur_vs_life`: recent vs longer-run usage and spend.
# * `fail_rate`, `drop_rate`: dropped/blocked calls per attempt (rates, not counts).
# * `ovr_share`: overage share of the bill; `care_per_call`: care calls per attempted call.
# * `features_used`: uses call waiting, three-way calling or data.
# * `cc1`: first letter of the credit class code.

# %%
def build_features(frame):
    d = frame.copy()
    att = d.attempt_Mean.where(d.attempt_Mean > 0)
    d["phone_age_m"] = d.eqpdays / 30.4
    d["original_phone"] = (d.eqpdays >= (d.months - 1) * 30.4).astype(int)
    d["clock_m"] = np.where(d.original_phone == 1, d.months, d.phone_age_m)
    d["near_anniv"] = d.months.mod(12).isin([10, 11, 0]).astype(int)
    d["phone_to_tenure"] = d.eqpdays / (d.months * 30.4)
    d["lapsed_lines"] = d.uniqsubs - d.actvsubs
    d["mou_trend"] = d.avg3mou / d.avg6mou.where(d.avg6mou > 0)
    d["rev_trend"] = d.avg3rev / d.avg6rev.where(d.avg6rev > 0)
    d["cur_vs_life"] = d.rev_Mean / d.avgrev.where(d.avgrev > 0)
    d["fail_rate"] = d.drop_blk_Mean / att
    d["drop_rate"] = d.drop_vce_Mean / d.plcd_vce_Mean.where(d.plcd_vce_Mean > 0)
    d["ovr_share"] = d.ovrrev_Mean / d.rev_Mean.where(d.rev_Mean > 0)
    d["care_per_call"] = d.custcare_Mean / att
    d["features_used"] = ((d.callwait_Mean > 0) | (d.threeway_Mean > 0) | (d.plcd_dat_Mean > 0)).astype(int)
    d["cc1"] = d.crclscod.str[0]
    return d

feat = build_features(df)
DROP = ["Customer_ID", "churn", "ethnic", "phone_age_m"]  # ID, target, protected attribute, duplicate of eqpdays
X = feat.drop(columns=DROP)
y = feat.churn.values
cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]
for c in cat_cols:
    X[c] = X[c].fillna("missing").astype(str)
print(f"{X.shape[1]} features: {len(num_cols)} numeric, {len(cat_cols)} categorical")

# %% [markdown]
# ### 5.1 Leakage check and why one variable is not enough
# Every input describes the customer at or before the snapshot and the target is measured 31 to 60 days later. The file has
# no fields recorded after the churn decision (for example, no retention-call outcomes). As a second check, we score
# churn with each numeric field on its own. A field that leaked the answer would rank churners almost perfectly.

# %%
single = []
for c in num_cols:
    v = X[c].astype(float); m = v.notna().values
    if v[m].nunique() < 2: continue
    a = roc_auc_score(y[m], v[m]); single.append((c, max(a, 1 - a)))
single = pd.DataFrame(single, columns=["feature", "auc_alone"]).sort_values("auc_alone", ascending=False)
print(single.head(8).round(3).to_string(index=False))
print(f"Best single field: AUC {single.auc_alone.iloc[0]:.3f}. Nothing is suspiciously strong and no single field "
      "ranks customers well, which is why we combine all of them in a model.")

# %% [markdown]
# ## 6. Models: which one ranks customers best?
# **Metric choice.** The business action is "work down a ranked list of customers", so we need a model that
# *ranks* well. **ROC-AUC** measures exactly that (0.5 = coin flip, 1.0 = perfect). We also report:
# * **Accuracy** (meaningful here only because the sample is 50/50),
# * **Top-10% capture**: share of all churners found in the 10% of customers the model rates riskiest.
#
# **Validation.** Stratified 5-fold cross-validation with a fixed seed: every customer is scored by a model that
# never saw them and the folds give a spread (mean ± sd).
#
# **Models compared**
# * *Logistic Regression*: simple, explainable baseline (one-hot categories, median imputation, scaling).
# * *Random Forest*: many decision trees voting together, which handles non-linear patterns.
# * *XGBoost* and *LightGBM*: gradient-boosted trees, each tree fixing the previous trees' mistakes.
#   Strong on mixed tabular data, handle missing values natively.

# %%
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def make_model(name):
    if name == "Logistic Regression":
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200), cat_cols)])
        return make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))
    if name == "Random Forest":
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)])
        return make_pipeline(pre, RandomForestClassifier(n_estimators=250, min_samples_leaf=40,
                                                         max_features="sqrt", n_jobs=-1, random_state=SEED))
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8,
                                 colsample_bytree=0.7, min_child_weight=20, tree_method="hist",
                                 enable_categorical=True, eval_metric="auc", random_state=SEED, n_jobs=-1)
    if name == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=700, learning_rate=0.02, num_leaves=48, min_child_samples=80,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0,
                                  random_state=SEED, verbose=-1, n_jobs=-1)

X_tree = X.copy()
for c in cat_cols:
    X_tree[c] = X_tree[c].astype("category")

def top_capture(y_true, p, frac=0.10):
    k = int(len(p) * frac); idx = np.argsort(-p)[:k]
    return y_true[idx].sum() / y_true.sum()

results, oof = [], {}
CACHE = os.environ.get("CV_CACHE")          # developer shortcut only; unset = always retrain
if CACHE and os.path.exists(CACHE):
    _c = np.load(CACHE, allow_pickle=True); oof = _c["oof"].item(); results = list(_c["results"])
for name in ([] if results else ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]):
    Xm = X if name in ("Logistic Regression", "Random Forest") else X_tree
    p = np.zeros(len(y)); aucs, accs = [], []
    for tr, va in skf.split(Xm, y):
        m = make_model(name); m.fit(Xm.iloc[tr], y[tr])
        p[va] = m.predict_proba(Xm.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y[va], p[va])); accs.append(accuracy_score(y[va], p[va] > 0.5))
    oof[name] = p
    results.append({"model": name, "auc_mean": np.mean(aucs), "auc_sd": np.std(aucs),
                    "accuracy": np.mean(accs), "top10_capture": top_capture(y, p),
                    "top10_lift": top_capture(y, p) / 0.10})
    print(f"{name:20s} AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | acc {np.mean(accs):.4f} | "
          f"top-10% captures {top_capture(y, p):.1%} of churners")
if CACHE and not os.path.exists(CACHE):
    np.savez(CACHE, oof=np.array(oof, dtype=object), results=np.array(results, dtype=object))
res = pd.DataFrame(results).set_index("model")
res

# %% [markdown]
# ### 6.1 Do we need household demographics?
# Income, marital status, children, home ownership and similar household fields are personal. We retrain LightGBM
# without them to see what they add. Ethnicity is never used in either version.

# %%
DEMO = [c for c in ["income", "marital", "adults", "ownrent", "dwlltype", "dwllsize", "HHstatin", "numbcars", "lor",
                    "truck", "rv", "forgntvl", "infobase", "prizm_social_one", "creditcd",
                    "kid0_2", "kid3_5", "kid6_10", "kid11_15", "kid16_17"] if c in X_tree.columns]
X_nodemo = X_tree.drop(columns=DEMO)
_a = []
for tr, va in skf.split(X_nodemo, y):
    m = make_model("LightGBM"); m.fit(X_nodemo.iloc[tr], y[tr])
    _a.append(roc_auc_score(y[va], m.predict_proba(X_nodemo.iloc[va])[:, 1]))
auc_nodemo = np.mean(_a)
auc_full = res.loc["LightGBM", "auc_mean"]
print(f"LightGBM with household fields: AUC {auc_full:.4f} | without the {len(DEMO)} household fields: {auc_nodemo:.4f} "
      f"(± {np.std(_a):.4f}) | difference {auc_full - auc_nodemo:.4f}")

# %%
BEST = res.auc_mean.idxmax(); p_oof = oof[BEST]
print("Selected model:", BEST)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
order = res.sort_values("auc_mean").index
cols = [GREEN if m == BEST else GREY for m in order]
ax.barh(order, res.loc[order, "auc_mean"], xerr=res.loc[order, "auc_sd"], color=cols, height=0.6, error_kw={"ecolor": INK2})
for i, m in enumerate(order):
    ax.text(res.loc[m, "auc_mean"] + 0.004, i, f"{res.loc[m, 'auc_mean']:.3f}", va="center", fontsize=11, color=INK)
ax.axvline(0.5, color=INK2, ls=":", lw=1); ax.text(0.503, len(order) - 0.55, "coin flip", fontsize=9, color=INK2)
ax.set_xlim(0.48, 0.74); ax.set_xlabel("ROC-AUC (5-fold CV, mean ± sd)"); ax.set_title("Model comparison")

ax = axes[1]
frac = np.linspace(0, 1, 101); o = np.argsort(-p_oof); cum = np.cumsum(y[o]) / y.sum()
cap = [0] + [cum[int(len(o) * f) - 1] for f in frac[1:]]
ax.plot(frac * 100, np.array(cap) * 100, color=GREEN, lw=2.4, label=f"{BEST} ranking")
ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1.5, label="Random targeting")
for f in [0.1, 0.2]:
    c = cum[int(len(o) * f) - 1] * 100
    ax.scatter([f * 100], [c], color=GREEN, s=36, zorder=3)
    ax.text(f * 100 + 2, c - 5, f"top {int(f*100)}% → {c:.0f}% of churners", fontsize=10, color=INK)
ax.set_xlabel("Customers contacted, riskiest first (%)"); ax.set_ylabel("Churners reached (%)")
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.legend(loc="lower right"); ax.set_title("Who the model reaches first")
fig.tight_layout(); save(fig, "fig5_models.png")

# %% [markdown]
# ## 7. What the model learned and the real-world correction
# ### 7.1 Drivers (SHAP)
# SHAP splits each prediction into the contribution of each feature. We average the absolute contribution to
# rank drivers and tag each one: **can Company A act on it?**

# %%
final = make_model(BEST if BEST in ("XGBoost", "LightGBM") else "LightGBM")
final.fit(X_tree, y)
sample = X_tree.sample(4000, random_state=SEED)
sv = shap.TreeExplainer(final).shap_values(sample)
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(ascending=False)

NICE = {"eqpdays": "Phone age (days)", "phone_age_m": "Phone age (months)", "clock_m": "Contract clock (months since last contract event)",
        "months": "Tenure (months)", "hnd_price": "Handset price", "mou_Mean": "Minutes used per month",
        "change_mou": "Change in minutes vs 3-mo average", "mou_trend": "Usage trend (3 vs 6 months)",
        "totmrc_Mean": "Monthly plan charge", "phone_to_tenure": "Phone age / tenure", "hnd_webcap": "Handset web capability",
        "lapsed_lines": "Household lines already lost", "cur_vs_life": "Current vs lifetime bill", "area": "Region",
        "near_anniv": "Near 12-month anniversary", "cc1": "Credit class", "crclscod": "Credit class code",
        "avgqty": "Lifetime avg calls/month", "avgmou": "Lifetime avg minutes/month", "totcalls": "Lifetime calls",
        "rev_Mean": "Monthly revenue", "custcare_Mean": "Customer-care calls", "uniqsubs": "Lines on account",
        "avg3mou": "Avg minutes (3 months)", "adjmou": "Lifetime minutes (adj.)", "totmou": "Lifetime minutes",
        "drop_rate": "Dropped-call rate", "fail_rate": "Failed-call rate", "rev_trend": "Spend trend (3 vs 6 months)",
        "original_phone": "Still on first phone", "actvsubs": "Active lines", "avgrev": "Lifetime avg revenue",
        "ovr_share": "Overage share of bill", "dualband": "Dual-band handset", "refurb_new": "Refurbished handset",
        "asl_flag": "Spending limit flag", "lor": "Length of residence", "adjqty": "Lifetime calls (adj.)",
        "totrev": "Lifetime revenue", "adjrev": "Lifetime revenue (adj.)", "avg6mou": "Avg minutes (6 months)",
        "inonemin_Mean": "Inbound <1 min calls", "care_per_call": "Care calls per call", "models": "Handset models issued",
        "phones": "Handsets issued", "avg3qty": "Avg calls (3 months)", "avg6qty": "Avg calls (6 months)"}
ACTIONABLE = {"months", "eqpdays", "phone_age_m", "clock_m", "hnd_price", "mou_trend", "change_mou", "totmrc_Mean", "phone_to_tenure",
              "hnd_webcap", "lapsed_lines", "near_anniv", "drop_rate", "fail_rate", "original_phone", "ovr_share",
              "refurb_new", "custcare_Mean", "care_per_call", "models", "phones", "dualband", "cur_vs_life", "rev_trend"}
top = imp.head(12)[::-1]
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.barh([NICE.get(c, c) for c in top.index], top.values, color=[GREEN if c in ACTIONABLE else GREY for c in top.index], height=0.65)
ax.set_xlabel("Average impact on predicted churn (mean |SHAP|, log-odds)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREEN, label="Company can act on it or time it"), Patch(color=GREY, label="Context only")], loc="lower right")
ax.set_title("What drives the model: phone lifecycle and usage, not demographics")
save(fig, "fig6_shap.png")
print(imp.head(15).round(4))

# %% [markdown]
# ### 7.2 Rescaling to the real customer base
# The model learned on a 50/50 sample, but the real base churns about **1.8% a month** (Lemmens & Croux, 2006).
# Two corrections turn sample results into real-world numbers:
# 1. **Each customer's score** is rescaled with the standard prior correction:
#    $\text{odds}_{real} = \text{odds}_{model}\times\frac{\pi/(1-\pi)}{s/(1-s)}$, with $s$ = 49.6% (sample) and $\pi$ = 1.8% (real).
# 2. **Totals** ("per 100,000 customers") reweight the sample so churners count for 1.8% of the base, not 49.6%.
#    Each churner gets weight $\pi/s$ and each non-churner $(1-\pi)/(1-s)$.
#
# Check first that the raw scores are calibrated within the sample (predicted ≈ actual), so the rescaling is valid.

# %%
PI_REAL = 0.018
s_rate = y.mean()
def to_real(p):
    o = p / (1 - p) * (PI_REAL / (1 - PI_REAL)) / (s_rate / (1 - s_rate))
    return o / (1 + o)
W = np.where(y == 1, PI_REAL / s_rate, (1 - PI_REAL) / (1 - s_rate))   # population weights, sum = 100,000

cal = pd.DataFrame({"p": p_oof, "y": y}); cal["bin"] = pd.qcut(cal.p, 10, labels=False)
print("In-sample calibration (predicted vs actual churn by score decile):")
print(cal.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean")).round(3).T)

p_real = to_real(p_oof)
print(f"\nCheck: weighted real churn = {np.average(y, weights=W):.2%}, "
      f"weighted mean rescaled score = {np.average(p_real, weights=W):.2%}  (both should be ~1.8%)")

def wquantile(x, q, w=W):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(cw, q)]

thr10 = wquantile(p_real, 0.90)
top10 = p_real >= thr10
real_top10 = np.average(y[top10], weights=W[top10])
leaver_share_top10 = (W * y)[top10].sum() / (W * y).sum()
print(f"Riskiest 10% of the real base: {real_top10:.1%} churn a month vs {PI_REAL:.1%} average "
      f"({real_top10/PI_REAL:.1f}x) and they hold {leaver_share_top10:.0%} of next month's leavers")

# %% [markdown]
# ### 7.3 Do the rescaled risks match reality?
# Every dollar figure below multiplies these rescaled risks, so we check them against what actually happened.
# We split the real base into ten equal groups by predicted risk and compare the average predicted monthly churn
# with the actual (reweighted) churn in each group. All scores are out-of-fold, so no customer is scored by a model
# that saw them.

# %%
cal_r = pd.DataFrame({"p": p_real, "y": y, "w": W})
_o = np.argsort(cal_r.p.values); _cw = np.cumsum(cal_r.w.values[_o]) / cal_r.w.sum()
_dec = np.empty(len(cal_r), int); _dec[_o] = np.minimum((_cw * 10).astype(int), 9)
cal_r["decile"] = _dec + 1
calt = cal_r.groupby("decile").apply(lambda d: pd.Series({"predicted": np.average(d.p, weights=d.w),
                                                          "actual": np.average(d.y, weights=d.w)}))
print((calt * 100).round(2).T)
cal_gap = (calt.predicted - calt.actual).abs().max()
print(f"Largest gap between predicted and actual monthly churn in any decile: {cal_gap*100:.2f} points")

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.bar(calt.index, calt.actual * 100, color=GREEN_LT, width=0.7, label="Actual monthly churn")
ax.plot(calt.index, calt.predicted * 100, color=GREEN, lw=2.2, marker="o", ms=6, label="Predicted by the model")
ax.axhline(PI_REAL * 100, color=INK2, lw=1, ls=":")
ax.text(1.0, PI_REAL * 100 + 0.12, "average 1.8%", color=INK2, fontsize=10)
ax.text(10, calt.actual.iloc[-1] * 100 + 0.25, f"{calt.actual.iloc[-1]*100:.1f}%", ha="center", fontsize=10, color=INK)
ax.set_xticks(range(1, 11)); ax.set_xlabel("Risk decile (1 = safest 10%, 10 = riskiest 10%)")
ax.set_ylabel("Monthly churn, real base (%)"); ax.legend(loc="upper left", frameon=False)
ax.set_title("Predicted risk matches real churn in every decile")
save(fig, "fig9_calibration.png")

# %% [markdown]
# ## 8. Business impact: who to target, which offer, what it is worth
# ### 8.1 Size of the prize and the assumptions
# Before any campaign, how much margin is lost to churn each year? Everything below is per 100,000 customers,
# in 2026 dollars, using the rescaled real-world risk from section 7.2.
#
# | Item | Value | Source / reasoning |
# |---|---|---|
# | Real monthly churn | 1.8% | Lemmens & Croux (2006), same dataset |
# | Money in 2026 dollars | x1.876 | CPI-U Oct 2026 337.511 / 2002 avg 179.9 (BLS). Purchasing power only |
# | Margin on service revenue | 45% | Verizon Consumer EBITDA margin, Q3 2026 (11.97 / 26.43) |
# | Value of a customer saved by a **contract offer** | 12 months locked + expected year 2 | A renewal locks a new 12-month term. In year 2 the customer churns at the normal 1.8% a month, so year 2 is worth Σ 0.982^k ≈ 10.7 months. Total ≈ 22.7 months of margin |
# | Value of a customer saved by a **non-contract offer** | 12 months of margin | No lock-in, so we stop at one year |
# | Risk horizon | 12 months | From the rescaled monthly score |

# %%
CPI = 337.511 / 179.9
MARGIN = 0.45
YEAR2 = sum((1 - PI_REAL) ** k for k in range(1, 13))           # expected months kept in year 2 at normal churn
arpu26 = feat.rev_Mean.fillna(feat.rev_Mean.median()).values * CPI
month_margin = arpu26 * MARGIN
V_PLAIN = 12 * month_margin                                       # non-contract offers
V_CONTRACT = (12 + YEAR2) * month_margin                          # contract offers: locked year + expected year 2
risk12 = 1 - (1 - p_real) ** 12

leavers_12m = (risk12 * W).sum()
prize = (risk12 * V_PLAIN * W).sum()
print(f"Expected leavers per 100k in 12 months: {leavers_12m:,.0f} ({leavers_12m/1e5:.1%} annual churn)")
print(f"Margin lost with them (12 months of margin each): ${prize/1e6:.1f}M per 100k customers")
print(f"Average margin lost per leaver: ${prize/leavers_12m:,.0f} a year (= ${prize/1e6:.1f}M / {leavers_12m:,.0f} leavers)")
print(f"Year-2 value factor: {YEAR2:.1f} months -> a contract save is worth {12+YEAR2:.1f} months of margin")

# %% [markdown]
# ### 8.2 The offer menu
# Each offer is matched to the reason the customer is at risk.
#
# | Offer | Eligible when | Cost if taken | Take-up | Contact | Save rate | Contract? |
# |---|---|---|---|---|---|---|
# | **Upgrade + renew** | phone ≥ 9 months old | $150 | 50% | $5 | 25% | yes |
# | **Renewal credit** (early-upgrade eligibility + $50 credit for renewing) | inside the renewal window: months 9 to 12 on the first phone, or 9 to 13 months since the last upgrade | $50 | 50% | $3 | 15% | yes |
# | **Family save call** + one-month credit | household line already lost | $30 | 60% | $5 | 15% | no |
# | **Digital check-in** + small usage bonus | anyone | $5 | 50% | $1 | 5% | no |
#
# *Save rate* = share of would-be leavers the offer keeps. Both clock offers renew a contract and customers inside a
# contract churn 56% less than those outside it (0.84% vs 1.92% a month, section 9). With half of those offered accepting,
# that is about 28% of would-be leavers kept. We assume 25% for the upgrade and a more cautious 15% for the lighter renewal credit.
# Digital (5%) matches a real randomized telecom campaign: 3.6% churn in control vs 3.4% contacted, about 6% relative
# (Verhelst et al., 2023). The pilot measures all four.
#
# **Rules.** Each customer gets at most one offer, the one with the highest expected net value. We only make contact if
# that value is at least **$2 per customer**. Below that the gain is too small to justify the contact (fatigue, opt-outs).

# %%
OFFERS = {  # name: (cost if taken, take-up, contact cost, save rate, is a contract offer)
    "Upgrade + renew": (150, 0.50, 5, 0.25, True),
    "Renewal credit": (50, 0.50, 3, 0.15, True),
    "Family save call": (30, 0.60, 5, 0.15, False),
    "Digital check-in": (5, 0.50, 1, 0.05, False),
}
orig_phone = feat.original_phone.values == 1
in_window = (orig_phone & feat.months.between(9, 12).values) | (~orig_phone & feat.phone_age_m.between(9, 13).values)
ELIGIBLE = {
    "Upgrade + renew": (feat.phone_age_m >= 9).values,
    "Renewal credit": in_window,
    "Family save call": (feat.lapsed_lines > 0).values,
    "Digital check-in": np.ones(len(feat), bool),
}
MIN_EV = 2.0

def offer_values(save_mult=1.0, cost_mult=1.0, contract_value=V_CONTRACT, offers=OFFERS):
    """Expected net value of each offer for each customer (−inf where not eligible)."""
    ev = {}
    for o, (cost, take, contact, sr, contract) in offers.items():
        value = contract_value if contract else V_PLAIN
        e = risk12 * min(sr * save_mult, 1) * value - (cost * take + contact) * cost_mult
        ev[o] = np.where(ELIGIBLE[o], e, -np.inf)
    return pd.DataFrame(ev)

def plan(save_mult=1.0, cost_mult=1.0, contract_value=V_CONTRACT, min_ev=MIN_EV, offers=OFFERS):
    ev = offer_values(save_mult, cost_mult, contract_value, offers)
    best = ev.idxmax(axis=1).values; best_ev = ev.max(axis=1).values
    act = best_ev >= min_ev
    sr = np.array([min(offers[b][3] * save_mult, 1) for b in best])
    return pd.DataFrame({"offer": np.where(act, best, "No contact"), "net": np.where(act, best_ev, 0.0),
                         "saved": np.where(act, risk12 * sr, 0.0), "w": W})

base = plan()
summary = base.groupby("offer").apply(lambda d: pd.Series({"customers": d.w.sum(), "net_value": (d.net * d.w).sum(),
                                                            "kept": (d.saved * d.w).sum()}))
summary["net_per_customer"] = summary.net_value / summary.customers
print("Per 100,000 customers, 2026 $:"); print(summary.round(1))
total_net = (base.net * W).sum(); total_kept = (base.saved * W).sum()
n_target = W[base.offer.values != "No contact"].sum()
print(f"\nContacted {n_target:,.0f} ({n_target/1e5:.0%}) | net value ${total_net/1e6:.2f}M | kept {total_kept:,.0f} customers "
      f"| annual churn {leavers_12m/1e5:.1%} -> {(leavers_12m-total_kept)/1e5:.1%}")
contract_share = summary.loc[[o for o in ["Upgrade + renew", "Renewal credit"] if o in summary.index], "net_value"].sum() / total_net
print(f"Share of value from the two clock offers: {contract_share:.0%}")

# conservative floor: every save valued at 12 months only
floor = plan(contract_value=V_PLAIN)
floor_net = (floor.net * W).sum(); print(f"Floor (all saves valued at 12 months): ${floor_net/1e6:.2f}M")
no_cap = plan(min_ev=0)
print(f"Without the $2 contact floor: ${(no_cap.net*W).sum()/1e6:.2f}M with {W[no_cap.offer.values!='No contact'].sum():,.0f} contacted")

# %% [markdown]
# ### 8.3 Compared with fair alternatives
# To see where the value comes from, we hold the economics fixed and change one decision at a time:
# 1. **Blanket upgrade at the anniversary**: upgrade offer to everyone at months 10 to 12.
# 2. **Risk-only top 20%, upgrade for all**: the common "score and offer" campaign.
# 3. **Risk-only top 20%, best-matched offer**: same list, but each customer gets the offer that suits them.
# 4. **Reset the Clock**: rank by money at risk, matched offer, contact only when it pays.

# %%
ev_all = offer_values()
cost, take, contact, sr, _ = OFFERS["Upgrade + renew"]
e_up = risk12 * sr * V_CONTRACT - (cost * take + contact)         # upgrade value for every customer
top20 = p_real >= wquantile(p_real, 0.80)
anniv = feat.months.between(10, 12).values
comp = pd.DataFrame({
    "approach": ["Blanket upgrade at anniversary", "Risk-only top 20%, upgrade for all",
                 "Risk-only top 20%, best-matched offer", "Reset the Clock"],
    "net_value": [(e_up * W)[anniv].sum(), (e_up * W)[top20].sum(),
                  (ev_all.max(axis=1).values * W)[top20].sum(), total_net],
    "contacted": [W[anniv].sum(), W[top20].sum(), W[top20].sum(), n_target]})
print(comp.assign(net_M=(comp.net_value / 1e6).round(2)))

fig, ax = plt.subplots(figsize=(9.5, 4.3))
colors = [GREY, GREY, GREY, GREEN]
bars = ax.barh(comp.approach, comp.net_value / 1e6, color=colors, height=0.58)
for b, v, n in zip(bars, comp.net_value / 1e6, comp.contacted):
    sign = "+" if v >= 0 else "−"
    ax.text(max(v, 0) + 0.02, b.get_y() + b.get_height() / 2, f"{sign}${abs(v):.2f}M  ({n:,.0f} contacted)",
            va="center", ha="left", fontsize=10.5, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_xlim(min(0, comp.net_value.min() / 1e6) * 1.3 - 0.05, comp.net_value.max() / 1e6 + 0.55)
ax.set_xlabel("Net value per 100,000 customers (2026 $M)")
ax.set_title("Same customers, same offers: the decision rule makes the difference")
save(fig, "fig7_approaches.png")

# %% [markdown]
# ### 8.4 Stress test: what if our assumptions are wrong?
# The plan picks customers and offers using the base-case assumptions. The honest stress test keeps those choices
# fixed and asks what they would earn if the truth were different: lower save rates, higher costs, a lower real churn
# rate or a thinner margin. We also show what the plan earns once the pilot has revealed the truth and the targeting
# is redone with it, because that is what the pilot buys.

# %%
def scenario(save_mult=1.0, cost_mult=1.0, pi=PI_REAL, margin=MARGIN, retarget=False, year2=True):
    """Net value per 100k ($M) and customers contacted when the truth is the given scenario."""
    o_ = p_oof / (1 - p_oof) * (pi / (1 - pi)) / (s_rate / (1 - s_rate)); p_ = o_ / (1 + o_)
    w_ = np.where(y == 1, pi / s_rate, (1 - pi) / (1 - s_rate))
    r12_ = 1 - (1 - p_) ** 12
    mm_ = arpu26 * margin
    v_p = 12 * mm_; v_c = (12 + sum((1 - pi) ** k for k in range(1, 13))) * mm_ if year2 else v_p
    ev_true = pd.DataFrame({o: np.where(ELIGIBLE[o], r12_ * min(sr * save_mult, 1) * (v_c if c else v_p)
                                        - (cost * take + contact) * cost_mult, -np.inf)
                            for o, (cost, take, contact, sr, c) in OFFERS.items()})
    if retarget:                                   # targeting redone with the true numbers
        best = ev_true.max(axis=1).values; act = best >= MIN_EV; net = np.where(act, best, 0.0)
    else:                                          # targeting fixed by the base-case plan
        act = base.offer.values != "No contact"
        net = np.zeros(len(y))
        for o in OFFERS:
            m = base.offer.values == o; net[m] = ev_true[o].values[m]
    return (net * w_).sum() / 1e6, w_[act].sum()

cols = [0.75, 1.0, 1.5]; rows = [0.5, 1.0, 1.5]
grid = pd.DataFrame([[scenario(sm, cm)[0] for cm in cols] for sm in rows],
                    index=["Saves halved", "Base saves", "Saves +50%"], columns=["Costs −25%", "Base costs", "Costs +50%"])
grid_rt = pd.DataFrame([[scenario(sm, cm, retarget=True)[0] for cm in cols] for sm in rows],
                       index=grid.index, columns=grid.columns)
print("Plan fixed, truth varies ($M per 100k):"); print(grid.round(2))
print("\nAfter the pilot re-targets with the true numbers ($M per 100k):"); print(grid_rt.round(2))

spend_total = sum(((OFFERS[o][0] * OFFERS[o][1] + OFFERS[o][2]) * W[base.offer.values == o]).sum() for o in OFFERS)
gross_total = total_net + spend_total
breakeven_mult = spend_total / gross_total
print(f"\nThe fixed plan breaks even if offers save {breakeven_mult:.0%} of the customers we assume "
      f"(upgrade {OFFERS['Upgrade + renew'][3]*breakeven_mult:.0%}, renewal credit {OFFERS['Renewal credit'][3]*breakeven_mult:.0%})")

fig, ax = plt.subplots(figsize=(7.6, 3.6))
vmax = np.abs(grid.values).max()
from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", [WARM, "#f4f4f1", GREEN])
ax.imshow(grid.values.astype(float), cmap=div, vmin=-vmax, vmax=vmax)
for i in range(3):
    for j in range(3):
        v = grid.values[i, j]
        ax.text(j, i, f"{'+' if v >= 0 else '−'}${abs(v):.2f}M", ha="center", va="center", fontsize=12,
                color="white" if abs(v) > vmax * 0.55 else INK)
ax.set_xticks(range(3)); ax.set_xticklabels(list(grid.columns), fontsize=11)
ax.set_yticks(range(3)); ax.set_yticklabels(list(grid.index))
ax.grid(False); ax.set_title("Targeting fixed: what the plan earns if the truth differs")
for s_ in ax.spines.values(): s_.set_visible(False)
save(fig, "fig8_sensitivity.png")

be = {}
for o in ["Upgrade + renew", "Renewal credit"]:
    m = base.offer.values == o
    cost, take, contact, sr, contract = OFFERS[o]
    be[o] = wquantile((cost * take + contact) / (risk12[m] * V_CONTRACT[m]), 0.5, W[m])
    print(f"{o}: median break-even save rate among its targets = {be[o]:.1%} (assumed {sr:.0%})")

# %% [markdown]
# ### 8.5 What if Company A's real churn or margin is lower?
# Our base case uses the dataset's published real churn of 1.8% a month. Today's Big Three run at about 0.9 to 1.1%.
# If Company A were as sticky as them, every customer's risk would be lower, so the same plan is worth less.
# We also try a 35% margin and a combined downside where everything goes wrong at once.

# %%
cases = {"Base case": dict(),
         "Real churn 1.2%": dict(pi=0.012), "Real churn 1.0%": dict(pi=0.010),
         "Margin 35%": dict(margin=0.35), "Costs +50%": dict(cost_mult=1.5),
         "Saves valued for one year only": dict(year2=False),
         "Saves halved": dict(save_mult=0.5),
         "Combined downside": dict(save_mult=0.5, cost_mult=1.5, pi=0.010, margin=0.35)}
sens = pd.DataFrame([(k, scenario(**v)[0], scenario(**v, retarget=True)[0], scenario(**v, retarget=True)[1])
                     for k, v in cases.items()], columns=["case", "plan_fixed_M", "after_retarget_M", "contacted_after"])
print(sens.round(3).to_string(index=False))
downside_fixed = sens.set_index("case").loc["Combined downside", "plan_fixed_M"]
rate_sens = sens.set_index("case").loc[["Base case", "Real churn 1.2%", "Real churn 1.0%"]]
print(f"Scale check: at 1 million customers the base case is worth about ${total_net*10/1e6:.1f}M a year")
print(f"Combined downside with the plan rolled out untested: ${downside_fixed:.2f}M per 100k "
      f"(${downside_fixed*10:.1f}M a year at 1M customers)")

# %% [markdown]
# ### 8.6 Unit economics and who each offer reaches
# What the plan spends, what each kept customer costs and what the customers in each offer group look like
# (medians and averages in the real base, 2026 $). These profiles are the customer groups on the playbook slide.

# %%
spend_c = np.zeros(len(base))
for o, (cost, take, contact, sr, c) in OFFERS.items():
    spend_c[base.offer.values == o] = cost * take + contact
gross_c = base.net.values + spend_c          # expected margin kept, before costs
rows = []
for o in list(OFFERS) + ["No contact"]:
    m = base.offer.values == o; w = W[m]
    rows.append({"offer": o, "customers": w.sum(), "spend_k": (spend_c[m] * w).sum() / 1e3,
                 "kept": (base.saved.values[m] * w).sum(), "net_k": (base.net.values[m] * w).sum() / 1e3,
                 "tenure_m": wquantile(feat.months.values[m], .5, w), "phone_age_m": wquantile(feat.phone_age_m.values[m], .5, w),
                 "bill_2026": wquantile(arpu26[m], .5, w), "risk_12m": np.average(risk12[m], weights=w),
                 "first_phone": np.average(orig_phone[m], weights=w), "lost_a_line": np.average(feat.lapsed_lines.values[m] > 0, weights=w)})
ue = pd.DataFrame(rows).set_index("offer")
ue["cost_per_kept"] = ue.spend_k * 1e3 / ue.kept.replace(0, np.nan)
ue["net_per_dollar"] = ue.net_k / ue.spend_k.replace(0, np.nan)
print(ue.round(2).to_string())
total_spend = (spend_c * W).sum()
print(f"\nSpend ${total_spend/1e6:.2f}M -> net ${total_net/1e6:.2f}M: every $1 spent returns ${1+total_net/total_spend:.2f} of margin")
print(f"Cost per customer kept ${total_spend/total_kept:,.0f} vs margin kept per customer ${(gross_c*W).sum()/total_kept:,.0f}")

# %% [markdown]
# **Left out on purpose.** A lost customer usually has to be replaced and acquisition spend per customer runs
# 5 to 8 times retention spend (Min et al., 2016). Counting the avoided replacement cost would raise the value. We leave it out
# so the case doesn't depend on it.
#
# ### 8.7 How much do the numbers move with the sample?
# The assumptions (save rates, costs) are the big uncertainty and are stress-tested above. As a check on the data itself,
# we bootstrap the 100,000 customers 500 times and recompute the net value.

# %%
_rng = np.random.default_rng(SEED); _nv = base.net.values * W
boot = [ _nv[_rng.integers(0, len(_nv), len(_nv))].sum() for _ in range(500) ]
boot_lo, boot_hi = np.percentile(boot, [2.5, 97.5]) / 1e6
print(f"Net value 95% bootstrap interval: ${boot_lo:.2f}M to ${boot_hi:.2f}M per 100k (sampling only, assumptions fixed)")

# %% [markdown]
# ### 8.8 Assumptions and risks at a glance
# This is the table behind slide 13. Every figure comes from sections 8.4 and 8.5 above. "As planned" keeps the base-case
# targeting fixed; "re-targeted" redoes it with the true numbers, which is what happens after the pilot.
#
# | Assumption and value used | Why we chose it | If it is wrong | How the pilot checks it |
# |---|---|---|---|
# | **Save rates:** 25% upgrade, 15% renewal credit and family call, 5% digital | Churn inside a contract is 56% lower, so if half accept about 28% of leavers stay. The 5% comes from a real telecom trial (Verhelst et al., 2023) | The plan as targeted breaks even at about half the assumed rates (13% upgrade, 8% renewal credit). Saves halved: −$0.03M as planned, +$0.16M once re-targeted | Random hold-out group in every offer |
# | **Real churn:** 1.8% a month | Published rate for this carrier (Lemmens & Croux, 2006) | At 1.2% the plan makes $0.36M and at 1.0% $0.18M ($0.40M and $0.28M once re-targeted) | Re-estimated on current customers in weeks 1 to 4 |
# | **Economics:** 45% margin, offer costs, 50 to 60% take-up | Verizon consumer margin, Q3 2026. The $150 subsidy is below the median handset ($188 in 2026 money) | Costs 50% higher: $0.39M. Margin of 35%: $0.45M | Actual take-up and cost per save tracked |
# | **Time horizon:** risk held for 12 months, a save worth 12 months of margin or 22.7 if a contract renews | 12 locked months plus a second year at normal churn | Counting one year only: $0.13M as planned, $0.35M once re-targeted | 90-day read-out, then a 12-month follow-up |
#
# **Everything at once.** Saves halved, costs +50%, real churn 1.0% and a 35% margin together would lose $0.91M per 100k if the
# plan were rolled out untested. That is the case for piloting first: the pilot reads the true numbers by week 20, and
# re-targeting with them brings the same scenario back to about break-even.
#
# **Main risks.** The data is from the early 2000s, so we retrain on current customers first and check AUC and calibration
# every month. Customers who chose to upgrade may differ from those we push, so random hold-outs measure the true effect.
# Some takers would have stayed anyway, which our numbers already allow for because every taker is charged the offer cost.
# Contact fatigue and fairness are handled by giving at most one offer, skipping contacts worth under $2 and using no
# protected attributes.

# %% [markdown]
# ## 9. Beyond campaigns: the structural lever
# Campaigns rescue customers one at a time. The data also tells us what the *contract itself* is worth.
# We rescale the churn of customers **inside** their first contract (months 7 to 9) and **after** it
# (months 14 to 24) to real monthly rates, using the same prior correction applied to groups.

# %%
def group_real(rate):
    o = rate / (1 - rate) * (PI_REAL / (1 - PI_REAL)) / (s_rate / (1 - s_rate)); return o / (1 + o)
locked = df.churn[df.months.between(7, 9)].mean(); unlocked = df.churn[df.months.between(14, 24)].mean()
r_locked, r_unlocked = group_real(locked), group_real(unlocked)
print(f"Real monthly churn: in contract {r_locked:.2%} vs out of contract {r_unlocked:.2%} "
      f"({r_unlocked/r_locked:.1f}x)")
extra_year = 1 - (1 - r_locked) ** 12; free_year = 1 - (1 - r_unlocked) ** 12
print(f"12-month churn if locked: {extra_year:.1%} vs out of contract: {free_year:.1%} "
      f"-> each customer moved onto a longer term avoids ~{(free_year-extra_year)*100:.0f} points of churn in that year")

# %% [markdown]
# This is why US carriers moved to 24- and 36-month device plans (Light Reading). It is a pricing decision for
# Company A's leadership rather than a campaign, so it sits in the roadmap as the phase-3 test and stays out of the PoC numbers.

# %% [markdown]
# ## 10. Pilot design and summary
# ### 10.1 How big must the pilot be?
# The pilot randomly holds back part of each targeted group (no offer) so the real save rate can be measured.
# Sized to detect the base-case effect on **90-day churn** with 80% power at 5% significance (two-proportion test).

# %%
from math import ceil
def n_per_arm(p1, p2, z_a=1.96, z_b=0.8416):
    return ceil((z_a + z_b) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2)
pilot = []
for o in OFFERS:
    m = base.offer.values == o
    if m.sum() == 0: continue
    p90 = np.average(1 - (1 - p_real[m]) ** 3, weights=W[m]); p90_t = p90 * (1 - OFFERS[o][3])
    pilot.append((o, W[m].sum(), p90, p90_t, n_per_arm(p90, p90_t)))
pilot = pd.DataFrame(pilot, columns=["offer", "customers_per_100k", "churn_90d_control", "churn_90d_offer", "n_per_arm"])
pilot["customer_months_needed_k"] = 2 * pilot.n_per_arm / (pilot.customers_per_100k / 1e5) / 1e3   # treated + hold-out
pilot["offer_budget_k"] = [n * (OFFERS[o][0] * OFFERS[o][1] + OFFERS[o][2]) / 1e3 for o, n in zip(pilot.offer, pilot.n_per_arm)]
print(pilot.round(3).to_string(index=False))

# %% [markdown]
# **Reading the table.** `customer_months_needed_k` is how many customer snapshots (in thousands) must pass through the
# pilot to fill both arms, given how many customers qualify for each offer. The two clock offers, 84% of the value,
# fill in a single monthly wave once the base passes about 210k customers. The family call and digital check-in need about
# 1.5M and 1M customer-months, so they pool monthly waves (three waves at 500k customers). The clock offers read out at
# week 20 from the first wave and the pooled family and digital arms read out by month 7, when the last 90-day window closes.
#
# ### 10.2 Numbers used on the slides

# %%
nums = {"auc": res.loc[BEST, "auc_mean"], "auc_sd": res.loc[BEST, "auc_sd"], "accuracy": res.loc[BEST, "accuracy"],
        "model": BEST, "real_top10_monthly": real_top10, "leaver_share_top10": leaver_share_top10,
        "real_top20_monthly": np.average(y[top20], weights=W[top20]),
        "leavers_12m": leavers_12m, "prize_M": prize / 1e6, "net_value_M": total_net / 1e6, "floor_M": floor_net / 1e6,
        "kept": total_kept, "contacted": n_target, "churn_after": (leavers_12m - total_kept) / 1e5,
        "share_of_prize": total_net / prize, "contract_share": contract_share,
        "locked_monthly": r_locked, "unlocked_monthly": r_unlocked, "calibration_gap_pts": cal_gap * 100,
        "spend_M": total_spend / 1e6, "auc_nodemo": auc_nodemo, "breakeven_save_mult": breakeven_mult,
        "downside_fixed_M": downside_fixed, "saves_halved_fixed_M": grid.loc["Saves halved", "Base costs"],
        "saves_halved_retarget_M": grid_rt.loc["Saves halved", "Base costs"], "cost_per_kept": total_spend / total_kept, "boot_lo_M": boot_lo, "boot_hi_M": boot_hi,
        "margin_per_leaver": prize / leavers_12m}
for k, v in nums.items():
    print(f"{k:22s} {v:,.4f}" if isinstance(v, float) else f"{k:22s} {v}")
print(res.round(4))
