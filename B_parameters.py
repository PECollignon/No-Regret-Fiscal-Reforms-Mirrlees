from scipy.stats import lognorm, pareto
import numpy as np
import matplotlib.pyplot as plt
import os

# Elasticty of private/public consumption and labour
sigma = 1.0
xi = 1.0
psi = 2.0

# probability of high low shock
p_L = 0.6
p_H = 0.4
theta_L_no_shock = 0.5

theta_H_no_shock = 0.5
theta_H_shock = 1.0

# Grid: assets and skills
n_a = 7
n_w = 7


# Decision vector layout: 2 globals + 6 matrices on the (assets × skills) grid
shape = (6, n_a, n_w)




# WEALTH DISTRIBUTION PARAMETERS
# mass at zero wealth
p_a_zero=0.5
# a ~ Pareto(alpha, scale=xm)
alpha_asset = 1.65


# Grid for wealth distribution
a_max = 1.5
a_min = 0.

a_line=np.linspace(a_min, a_max, n_a)

a=np.tile(a_line, (n_w,1)).T*1. 


# Density for wealth distribution
mean_positive_assets = 1.0 / (1.0 - p_a_zero)


xm = mean_positive_assets * (alpha_asset - 1.0) / alpha_asset
print("xm", xm)

i_xm = np.argmin(np.abs(a_line - xm))


density_a = np.ones((n_a, n_w), dtype=np.float64)

density_a[:i_xm, :] = density_a[:i_xm, :] / np.sum(density_a[:i_xm, :]) * p_a_zero


density_a[i_xm:, :] = pareto.pdf(a[i_xm:, :], b=alpha_asset, scale=a_line[i_xm])  # *a because assets are on a log-like scale
density_a[i_xm:, :] = density_a[i_xm:, :] / np.sum(density_a[i_xm:, :]) * (1.0 - p_a_zero)

# density_a = np.zeros((n_a, n_w), dtype=np.float64)
# density_a[1:, :] = pareto.pdf(a[1:, :], b=alpha_asset, scale=xm)  # *a because assets are on a log-like scale
# density_a[1:, :] = density_a[1:, :] / np.sum(density_a[1:, :]) * (1.0 - p_a_zero)
# density_a[0, :] = p_a_zero / n_w
# # Normalization: E[a | a>0] = alpha_asset*xm/(alpha_asset-1) = 1/(1-p_a_zero).


# LABOUR INCOME DISTRIBUTION PARAMETERS
# w ~ LogNorm(mu, sigma)
# mu = -0.7     # Target: Labour income represents 66% of total consumption
mu = -0.7     # Target: Labour income represents 66% of total consumption
sigma_labour = 0.65 # Target: Labour income coefficient of variation: 0.65


w_min = np.exp(mu -2*sigma_labour)
w_max = np.exp(mu +2*sigma_labour)


w_line =  np.linspace(w_min, w_max, n_w)*1.0
w=np.tile(w_line, (n_a,1))*1.0


density_w =  lognorm.pdf(w, s=sigma_labour, scale=np.exp(mu))   # the term *w comes from the fact that we use a log scale   # pareto
density_w=density_w/np.sum(density_w)

# joint density with an indepedendence assumption 
density = density_a * density_w
density=density/np.sum(density)



################## Redistribution weights ################## 

# indiividual pareto weights normalized
omega_L_no_shock  = np.ones((n_a, n_w))

# 1) Shock to preference for public spending: neutral high-state weights
omega_H_no_shock  = np.ones((n_a, n_w))

# 2) Shock to preference for low skill
omega_H_low_skill = np.ones((n_a, n_w))
omega_H_low_skill[:, 0] = 1/np.sum( density[:, 0] )
omega_H_low_skill[:, 1:] = 0.


# 3) Shock to preference for low wealth
omega_H_low_wealth = np.ones((n_a, n_w))
omega_H_low_wealth[0, :] = 1/np.sum( density[0, :] )
omega_H_low_wealth[1:, :] = 0.

# print("omega_H_no_shock", omega_H_no_shock)
# print("omega_H_low_skill", omega_H_low_skill)
# print("omega_H_low_wealth", omega_H_low_wealth)

# print("--------------------------------")

# print("np.sum(omega_H_low_skill * density)", np.sum(omega_H_low_skill * density))
# print("np.sum(omega_H_no_shock * density)", np.sum(omega_H_no_shock * density))
# print("np.sum(omega_H_low_wealth * density)", np.sum(omega_H_low_wealth * density))


# a_max = 4.
# a_min = 0.

# a_min = 1.
# a_max = 2.

# # w_max = 0.9
# # w_min = 0.1

# w_max = 1.
# w_min = 0.5

# # # (n_a, n_w): assets vary along rows, skills along columns
# a = np.tile(np.linspace(a_min, a_max, n_a), (n_w, 1)).T * 1.0
# w = np.tile(np.linspace(w_min, w_max, n_w), (n_a, 1)) * 1.0

# # # grid density (same shape as a, w so optimization arrays cannot drift)
# density = np.ones_like(a, dtype=np.float64)
# density = density / np.sum(density)

print("a[0,:]", a[0,:])
print("a[:,0]", a[:,0])

print("a_min", a_min)
print("a_max", a_max)

print("w_min", w_min)
print("w_max", w_max)



# print("density", density)


# print("density_a[1,0] ", density_a[1,0] )
# print("density_a[1,1] ", density_a[1,1] )
# print("density_a[1,2] ", density_a[1,2] )
# Marginal densities f(a) = sum_w f(a,w), f(w) = sum_a f(a,w) on the grid


plt.figure()



fig_m, (ax_ma, ax_mw) = plt.subplots(1, 2, figsize=(10, 4))
ax_ma.plot(a_line, density[:,0], marker="o", color="C0")
ax_ma.set_xlabel(r"asset $a$")
ax_ma.set_ylabel(r"marginal mass $\sum_w f(a,w)$")
ax_ma.set_title(r"Marginal density of $a$")

ax_mw.plot(w_line, density[0,:], marker="o", color="C1")
ax_mw.set_xlabel(r"skill $w$")
ax_mw.set_ylabel(r"marginal mass $\sum_a f(a,w)$")
ax_mw.set_title(r"Marginal density of $w$")

ax_ma.axhline(0, color="white", linewidth=1.0, zorder=5)
ax_mw.axhline(0, color="white", linewidth=1.0, zorder=5)

plt.tight_layout()
plt.savefig(
    "marginal_density_a_w.png",
    dpi=150,
    bbox_inches="tight",
)
# plt.show()