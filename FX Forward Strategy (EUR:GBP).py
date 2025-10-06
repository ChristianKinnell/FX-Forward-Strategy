import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

spot = 0.85
tenors = np.array([30, 60, 90])    # days
fwd_points = np.array([-0.0008, -0.0016, -0.0025])
notional_eur = 9_811_012
vol_annual = 0.07
mu_drift = 0.067
np.random.seed(42)

# Option overlay settings
participation = 0.5  # 50% participation in favorable move
collar_floor = 0.84  # minimum EUR/GBP (importer protection)
collar_cap   = 0.86  # maximum EUR/GBP (gives up upside)


n_sims = 20_000
t_years = tenors / 252

sim_spots = {}
for t in t_years:
    sim_spots[t] = spot * np.exp((mu_drift - 0.5 * vol_annual**2) * t +
                                 vol_annual * np.sqrt(t) * np.random.randn(n_sims))

weights = np.array([0.3, 0.3, 0.4]) 
fwd_rates = spot + fwd_points
fwd_locked_cost = np.sum(weights * notional_eur * fwd_rates)

weighted_spot = np.sum([w * sim_spots[t] for w, t in zip(weights, t_years)], axis=0)
unhedged_cost = notional_eur * weighted_spot

rfwd_strike = fwd_rates[-1]  
range_forward_effective = np.where(weighted_spot < rfwd_strike,
                                   rfwd_strike,
                                   rfwd_strike + participation * (weighted_spot - rfwd_strike))
range_forward_cost = notional_eur * range_forward_effective

collar_effective = np.clip(weighted_spot, collar_floor, collar_cap)
collar_cost = notional_eur * collar_effective

pnl_unhedged = fwd_locked_cost - unhedged_cost
pnl_forward  = np.zeros(n_sims)
pnl_rangefwd = fwd_locked_cost - range_forward_cost
pnl_collar   = fwd_locked_cost - collar_cost

def var_stats(pnl):
    return {
        "Mean": np.mean(pnl),
        "VaR_95": np.percentile(pnl, 5),
        "VaR_99": np.percentile(pnl, 1),
        "ES_95": np.mean(pnl[pnl < np.percentile(pnl, 5)])
    }

results = {
    "Unhedged": var_stats(pnl_unhedged),
    "Forward": var_stats(pnl_forward),
    "Range Forward": var_stats(pnl_rangefwd),
    "Collar": var_stats(pnl_collar)
}

summary = pd.DataFrame(results).T
summary["Mean"] = summary["Mean"].round(0)
summary["VaR_95"] = summary["VaR_95"].round(0)
summary["VaR_99"] = summary["VaR_99"].round(0)
summary["ES_95"] = summary["ES_95"].round(0)
summary = summary.applymap(lambda x: f"£{abs(x):,.0f}")

print("\n=== FX HEDGING STRATEGY COMPARISON ===")
print(summary)

plt.figure(figsize=(10,6))
plt.hist(pnl_unhedged/1e3, bins=60, alpha=0.4, label="Unhedged")
plt.hist(pnl_rangefwd/1e3, bins=60, alpha=0.4, label="Range Forward")
plt.hist(pnl_collar/1e3, bins=60, alpha=0.4, label="Collar Hedge")
plt.title("P&L Distribution: EUR/GBP Importer Hedge Strategies")
plt.xlabel("GBP P&L (£000s, vs Forward Baseline)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.3)
plt.show()