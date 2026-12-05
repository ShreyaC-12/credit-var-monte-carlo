# Monte Carlo Credit VaR – Loan Portfolio

A Python model that estimates how much a lender could lose on a portfolio of corporate loans over one year, using Monte Carlo simulation and a single-factor Gaussian copula (the Vasicek model behind the Basel IRB capital formula).

## What it calculates

| Metric | Meaning |
|---|---|
| Expected Loss (EL) | Average loss: Σ PD × LGD × EAD |
| Credit VaR (99.9%) | Loss exceeded in only 1 year out of 1,000 |
| Expected Shortfall (99.9%) | Average loss in that worst 0.1% of years |
| Unexpected Loss / Economic Capital | Credit VaR − EL, the capital a bank holds against bad years |

## Method

1. **Portfolio:** 25 synthetic corporate borrowers across 8 sectors, each with an exposure at default (EAD), a 1-year probability of default (PD) and a loss given default (LGD).
2. **Correlated defaults:** each borrower's asset value is driven by one common economic factor and its own shock:
   `A = √ρ · Z + √(1−ρ) · ε`. A borrower defaults when `A < N⁻¹(PD)`.
3. **Simulation:** 100,000 one-year scenarios. In each, the model counts which borrowers default and adds up `EAD × LGD`.
4. **Cross-check:** the simulated expected loss is compared with the analytical EL, and the 99.9% loss with the Vasicek worst-case default rate formula.
5. **Stress test:** asset correlation ρ is raised from 0 to 0.30 to show how correlation fattens the tail.

## Results (ρ = 0.15)

| | INR crore |
|---|---|
| Total exposure | 2,734.6 |
| Expected Loss (analytical / simulated) | 44.03 / 43.87 |
| Credit VaR 99.9% | 436.44 |
| Expected Shortfall 99.9% | 495.22 |
| Unexpected Loss (Economic Capital) | 392.42 |

The Vasicek formula gives a lower 99.9% loss (≈297 crore) because it assumes a very large, fully diversified portfolio. With only 25 borrowers, single large defaults matter, so the simulation shows a fatter tail. That gap is concentration risk.

**Correlation stress test:** Credit VaR rises from ≈296 crore at ρ = 0 to ≈624 crore at ρ = 0.30. Expected Loss doesn't change with correlation, but the tail does: when borrowers are linked to the same economy, they default together.

![Loss distribution](outputs/loss_distribution.png)
![Correlation stress test](outputs/correlation_stress.png)

## Files

- `credit_var_model.py` – `Obligor` and `CreditPortfolio` classes, simulation engine, risk metrics, Vasicek cross-check
- `run_analysis.py` – runs the model, prints results, saves charts and the portfolio table
- `outputs/` – charts and `portfolio.csv`

## How to run

```bash
pip install -r requirements.txt
python run_analysis.py
```

## How I built this

I built this project with an AI assistant (Claude) as a coding partner, applying credit risk concepts from my FRM Part II studies (credit VaR, the Vasicek model, PD/LGD/EAD, economic capital).

*Shreya Chaurasia · FRM Part I & II passed · CFA Level I candidate*
