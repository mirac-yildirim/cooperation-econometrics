# What Drives Cooperation in Repeated Games?

An econometrics project using the experimental data of Dal Bó and Fréchette (2011).
In the experiment, 266 students played repeated prisoner's dilemma games under six
different sets of rules. This project asks two questions:

1. How much do the rules of the game change cooperation?
2. What predicts who will cooperate: the rules, past experience or a student's own past choices?

**Full report:** [report/cooperation_report.pdf](report/cooperation_report.pdf)

## Main results

The rules are the reward for mutual cooperation (R) and the probability that the game
continues after each round (delta). The table shows how often students cooperated in the
first round of a game (%):

| | R = 32 | R = 40 | R = 48 |
|---|---|---|---|
| delta = 0.50 | 9.8 | 18.7 | 39.0 |
| delta = 0.75 | 25.6 | 61.1 | 85.1 |

- **The rules matter, and they strengthen each other.** Raising R from 32 to 48 increases
  cooperation by 29 percentage points when delta = 0.50, and by 59 points when delta = 0.75.
- **A simple comparison overstates the effect of the previous partner.** Students whose
  previous partner cooperated are 34.0 points more likely to cooperate. After controlling for
  the session and its time trend, the gap is 5.8 points.
- **Own past choices predict best.** They classify 88.0% of decisions correctly in sessions
  the model has not seen, compared with 76.5% for the rules.

![First-round cooperation over the first 23 games](figures/learning.png)

The data come from only 18 sessions, so some estimates are imprecise. The report discusses
this and other limitations.

## Code

| Script | What it does | In the report |
|---|---|---|
| `01_table3.py` | Cooperation rates by treatment | Section 4 |
| `02_ols.py` | OLS with interactions, standard errors clustered by session, F-test | Table 2 |
| `03_figure.py` | Cooperation over the first 23 games | Figure 1 |
| `04_experience.py` | Effect of the previous partner's choice, four models | Table 3 |
| `05_probit.py` | Probit as a robustness check | Section 5 |
| `06_predict.py` | Prediction on unseen sessions with OLS, Ridge and Lasso | Table 4 |

## How to run

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/01_table3.py

The scripts do not depend on each other, so they can be run in any order. The data file is
included in `data/`.

## Data

Dal Bó, Pedro, and Guillaume R. Fréchette (2019). Replication data for: The Evolution of
Cooperation in Infinitely Repeated Games: Experimental Evidence. American Economic
Association [publisher], ICPSR [distributor]. https://doi.org/10.3886/E112401V1

The data file is unchanged and is shared under CC BY 4.0 (see `data/LICENSE.txt`).

Original paper: Dal Bó, Pedro, and Guillaume R. Fréchette (2011). The Evolution of Cooperation
in Infinitely Repeated Games: Experimental Evidence. *American Economic Review*, 101(1), 411–429.
