"""Runs the Credit VaR model, prints risk metrics and saves charts + tables."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from credit_var_model import CreditPortfolio, sample_portfolio, portfolio_table

CONF = 0.999
port = CreditPortfolio(sample_portfolio(), rho=0.15)
losses = port.simulate_losses(n_sims=100_000)
metrics = port.risk_metrics(losses, CONF)

print("Portfolio exposure (EAD): INR %.1f crore" % port.ead.sum())
for k, v in metrics.items():
    print(f"{k:38s} INR {v:8.2f} crore")

# Analytical cross-check: Vasicek large-portfolio approximation
wcdr = port.vasicek_wcdr(CONF)
print("Vasicek approx. 99.9%% loss:          INR %8.2f crore" % np.sum(wcdr * port.ead * port.lgd))

portfolio_table(port).to_csv("outputs/portfolio.csv", index=False)

# 1. Loss distribution
var = metrics[f"Credit VaR {CONF:.1%}"]
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, losses.max(), 80)
ax.hist(losses[losses < var], bins=bins, color="#4C72B0", label="Losses")
ax.hist(losses[losses >= var], bins=bins, color="#C44E52", label="Tail beyond VaR")
ax.axvline(metrics["Expected Loss (analytical)"], color="black", ls="--", label="Expected Loss")
ax.axvline(var, color="#C44E52", ls="--", label=f"Credit VaR {CONF:.1%}")
ax.set_yscale("log"); ax.set_xlabel("Portfolio loss (INR crore)"); ax.set_ylabel("Frequency (log)")
ax.set_title("Simulated 1-year portfolio loss distribution (100,000 scenarios)")
ax.legend(); fig.tight_layout(); fig.savefig("outputs/loss_distribution.png", dpi=150)

# 2. Stress test: how correlation fattens the tail
rhos = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
vars_ = []
for r in rhos:
    p = CreditPortfolio(port.obligors, rho=r)
    vars_.append(np.quantile(p.simulate_losses(50_000), CONF))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(rhos, vars_, marker="o")
ax.set_xlabel("Asset correlation (rho)"); ax.set_ylabel("Credit VaR 99.9% (INR crore)")
ax.set_title("Correlation stress test"); fig.tight_layout(); fig.savefig("outputs/correlation_stress.png", dpi=150)
for r, v in zip(rhos, vars_):
    print(f"rho = {r:.2f}  ->  Credit VaR = INR {v:7.2f} crore")
