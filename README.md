# Reset the Clock

A churn prediction and retention proof of concept for a US wireless carrier ("Company A"). This was my final assignment for **GCI World 2026 September** (Matsuo-Iwasawa Lab, University of Tokyo).

The brief was to act as an IT consultancy and pitch Company A a data-driven proof of concept. This repo holds the notebook that reproduces every number and chart in the 15-slide deck.

## The idea in brief

Churn follows a **contract clock**. For customers still on their first phone, churn nearly doubles at month 11, when the first contract ends, and an upgrade starts the clock again. The plan does four things:

1. Score who is close to that point.
2. Rank them by money at risk.
3. Give each the cheapest offer that still pays.
4. Test the whole thing with a randomized pilot before scaling.

![The contract cliff](figures/fig1_clock.png)

## Results (per 100,000 customers a year, 2026 dollars)

| | |
|---|---|
| Margin lost to churn today | **$10.9M** (18,400 leavers × ~$595) |
| Net value of the plan | **+$0.84M**, about 47% more than the best conventional campaign |
| Customers kept | 1,203 (annual churn 18.4% → 17.2%) |
| Cost per customer kept | $741, against $1,438 of margin kept |
| Return | $1.94 of margin for every $1 spent |
| Break-even | Offers need to save only about half as many customers as assumed |

## Method

**Data.** 100,000 customers and 99 fields from an early-2000s US carrier (the Cell2Cell tournament sample).

**Rescaling.** Churners were over-sampled to 50/50, so every count and dollar figure is rescaled to the real 1.8% monthly churn (Lemmens & Croux 2006) using the prior correction for samples drawn by outcome (King & Zeng 2001).

**EDA.** Four patterns held up across 300 bootstrap resamples and two random halves of the data:
- the month-11 contract cliff
- the reset after an upgrade
- four warning signs (lost household line, falling usage, budget handset, old phone)
- money concentration: the top 20% of customers by bill carry 42% of the revenue lost

**Models.** Four models compared with stratified 5-fold cross-validation:

| Model | ROC-AUC |
|---|---|
| **LightGBM (chosen)** | **0.700 ± 0.002** |
| XGBoost | 0.697 |
| Random Forest | 0.678 |
| Logistic Regression | 0.639 |

**Checks.**
- **Leakage:** no single field beats AUC 0.57.
- **Household demographics:** removing them lowers AUC by only 0.0035.
- **Calibration:** predicted churn is within 0.34 points of actual churn in every risk decile.
- **Interpretation:** SHAP shows phone age, tenure and change in usage drive the scores.

**Decision rule.** Expected value = 12-month risk × save rate × margin kept − cost, for each offer a customer qualifies for. The best offer wins, and contact happens only if it is worth at least $2. The four offers are:
- upgrade + renew
- renewal credit
- family save call
- digital check-in

**Stress test.** Targeting is kept fixed and the truth is varied: save rates, costs, real churn and margin. The test also shows what re-targeting after the pilot recovers. Everything going wrong at once would lose $0.91M if the plan were rolled out untested, which is the case for piloting first.

**Pilot.** A 20-week test with random hold-out groups. Its results then train an uplift model.

## Repository

| Path | What it is |
|---|---|
| `adityant22.ipynb` | The submitted notebook, with all outputs |
| `adityant22.py` | The same notebook as a plain script (jupytext percent format) |
| `figures/` | The charts used in the deck |
| `REFERENCES.md` | Numbered sources, matching the deck's citations |
| `requirements.txt` | Python packages |

## Running it

The course dataset is not included here, as it was provided for the course and isn't mine to redistribute. To run the notebook, put a `telecom/` folder holding `Client.csv` and `Record.csv` next to it, then:

```bash
pip install -r requirements.txt
jupyter notebook adityant22.ipynb
```

A full run takes about 15 minutes on a laptop CPU.

## AI use

Generative AI (Claude and Gemini) helped with analysis, code and slide drafting, as allowed and disclosed under the course rules. I checked all results myself.
