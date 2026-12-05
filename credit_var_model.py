"""
Monte Carlo Credit VaR for a loan portfolio
Single-factor Gaussian copula (Vasicek / Basel IRB style)

Each obligor defaults when its latent asset value falls below a threshold:
    A_i = sqrt(rho) * Z + sqrt(1 - rho) * e_i      (Z = common economic factor)
    default if A_i < N^-1(PD_i)
Loss on default = EAD_i * LGD_i
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class Obligor:
    name: str
    sector: str
    ead: float   # exposure at default (INR crore)
    pd: float    # 1-year probability of default
    lgd: float   # loss given default (0-1)


class CreditPortfolio:
    def __init__(self, obligors, rho=0.15):
        self.obligors = obligors
        self.rho = rho
        self.ead = np.array([o.ead for o in obligors])
        self.pd = np.array([o.pd for o in obligors])
        self.lgd = np.array([o.lgd for o in obligors])
        self.threshold = norm.ppf(self.pd)

    def expected_loss(self):
        """EL = sum(PD x LGD x EAD)"""
        return float(np.sum(self.pd * self.lgd * self.ead))

    def simulate_losses(self, n_sims=100_000, seed=42):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_sims, 1))                      # systematic factor
        e = rng.standard_normal((n_sims, len(self.obligors)))     # idiosyncratic shocks
        assets = np.sqrt(self.rho) * z + np.sqrt(1 - self.rho) * e
        defaults = assets < self.threshold
        return defaults @ (self.ead * self.lgd)

    def risk_metrics(self, losses, confidence=0.999):
        el = self.expected_loss()
        var = float(np.quantile(losses, confidence))
        es = float(losses[losses >= var].mean())
        return {
            "Expected Loss (analytical)": el,
            "Expected Loss (simulated)": float(losses.mean()),
            f"Credit VaR {confidence:.1%}": var,
            f"Expected Shortfall {confidence:.1%}": es,
            "Unexpected Loss / Economic Capital": var - el,
        }

    def vasicek_wcdr(self, confidence=0.999):
        """Worst-case default rate per obligor (Basel IRB formula) - analytical cross-check."""
        return norm.cdf((norm.ppf(self.pd) + np.sqrt(self.rho) * norm.ppf(confidence))
                        / np.sqrt(1 - self.rho))


def sample_portfolio(seed=7):
    """25 synthetic corporate borrowers across sectors and rating buckets."""
    rng = np.random.default_rng(seed)
    sectors = ["Banking", "IT", "Infra", "Pharma", "FMCG", "Auto", "Metals", "Realty"]
    pd_buckets = [0.003, 0.007, 0.015, 0.03, 0.06]
    rows = []
    for i in range(25):
        rows.append(Obligor(
            name=f"Borrower_{i+1:02d}",
            sector=sectors[i % len(sectors)],
            ead=float(np.round(rng.uniform(20, 200), 1)),
            pd=float(rng.choice(pd_buckets)),
            lgd=float(np.round(rng.uniform(0.35, 0.65), 2)),
        ))
    return rows


def portfolio_table(portfolio):
    return pd.DataFrame([o.__dict__ for o in portfolio.obligors])
