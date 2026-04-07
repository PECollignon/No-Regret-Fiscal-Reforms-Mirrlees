import numpy as np
from scipy.optimize import brentq
from C_functions import utility, objective
from B_parameters import shape
from numba import njit


def boosted_objective(x_flat_benchmark,theta_L, theta_H, omega_L, omega_H,a,w,alpha):
    g_L=x_flat_benchmark[0]
    g_H=x_flat_benchmark[1]
    x_indiv=x_flat_benchmark[2:].reshape(shape)
    tax = x_indiv[0,:,:]
    y0  = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]


    tax_boosted = tax*alpha - (alpha-1)*y0- (alpha-1)*a
    c_L_boosted = c_L*alpha
    c_H_boosted = c_H*alpha

    x_flat_benchmark_boosted = np.concatenate([ np.array([g_L]), np.array([g_H]), tax_boosted.flatten(), y0.flatten(), c_L_boosted.flatten(), c_H_boosted.flatten(), y_L.flatten(), y_H.flatten()])

    
    return objective(x_flat_benchmark_boosted, theta_L, theta_H, omega_L, omega_H,a,w)

# Initial guess for alpha


def consumption_equivalent(x_flat_benchmark,theta_L, theta_H, omega_L, omega_H,a,w,goal_welfare_level):
#
    bounds_alpha = (0.01, 20)

    return brentq(lambda alpha: boosted_objective(x_flat_benchmark,theta_L, theta_H, omega_L, omega_H,a,w,alpha)-goal_welfare_level, bounds_alpha[0], bounds_alpha[1], maxiter=500)


    






# resCE_SB_NC = minimize(lambda alpha, x_flat=result_NC.x, benchmark=result_SB.fun: consumption_equivalent(x_flat,theta_L, theta_H, omega_L, omega_H,a*alpha[0],w,benchmark_welfare,alpha),alpha0, bounds=bounds_alpha, method='L-BFGS-B',
#                options={ 'maxiter': 500})



# resCE_NR_NC = minimize(lambda alpha, x_flat=result_NC.x, benchmark=-result_NR.fun: consumption_equivalent(x_flat,benchmark,alpha),alpha0, bounds=bounds_alpha, method='L-BFGS-B',
#                options={ 'maxiter': 500})

# # resCE_NC_LF = minimize(lambda alpha, x_flat=result_LF.x, benchmark=-result_NC.fun: consumption_equivalent(x_flat,benchmark,alpha),alpha0, bounds=bounds_alpha, method='L-BFGS-B',
# #                options={ 'maxiter': 500})


# print("")
# print("For the estimations of parameters, I use the optimal contingent mechanism.")
# # print("The coefficient of variation initial wealth is",(np.sum((a*f-np.sum(a*f))**2))**0.5/np.sum(a*f))
# Labour_income= np.sum((y0_SB + p_H*y_H_SB + p_L*y_L_SB)*f)
# Total_consumption= np.sum((c0_SB + p_H*c1_H_SB + p_L*c1_L_SB)*f)+p_H*g_H_SB+ p_L*g_L_SB
# print("Labour income represent",Labour_income/Total_consumption*100, "% of total consumption")
# print("The coefficient of variation of labour income is", (np.sum((y0_SB + p_H*y_H_SB + p_L*y_L_SB)**2*f)-Labour_income**2)**0.5/Labour_income)

# print("Public consumption represents",(p_H*g_H_SB+ p_L*g_L_SB)/( np.sum(c0_SB*f) + p_H*np.sum(c1_H_SB*f)+ p_L*np.sum(c1_L_SB*f)+p_H*g_H_SB+ p_L*g_L_SB)*100, "% of total consumption")
# print("Public consumption standard deviation is",((p_H*g_H_SB**2+ p_L*g_L_SB**2)-  (p_H*g_H_SB+ p_L*g_L_SB)**2)**0.5/( np.sum(c0_SB*f) + p_H*np.sum(c1_H_SB*f)+ p_L*np.sum(c1_L_SB*f)+p_H*g_H_SB+ p_L*g_L_SB)*100, "% of total consumption")

# print("The standard deviation of initial wealth is", (resCE_NR_NC.x[0]-1)/(resCE_SB_NC.x[0]-1)*100, "% of total consumption")




# print("")
# print("Welfare Gain with Second Best compared to Non Contingent Second Best in consumption equivalent", (resCE_SB_NC .x[0]-1)*100, "%")
# print("Welfare Gain with No Regret compared to Non Contingent Second Best in consumption equivalent", (resCE_NR_NC .x[0]-1)*100, "%")
# print("No Regret reforms achieve ", (resCE_NR_NC.x[0]-1)/(resCE_SB_NC.x[0]-1)*100, "% of the shock-coping done under Second Best")

