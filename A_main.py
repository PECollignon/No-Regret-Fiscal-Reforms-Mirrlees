
import numpy as np
from scipy.optimize import minimize
# from cyipopt import minimize_ipopt

from B_parameters import n_a, n_w, a, w, shape, density, theta_L_no_shock, theta_H_no_shock, theta_H_shock, omega_L_no_shock, omega_H_no_shock, omega_H_low_skill, omega_H_low_wealth
import C_functions as f
from F_plot_solutions import plot_solutions
from D_Compute_welfare_differences import consumption_equivalent









bounds_g_L= [(0.01, 100)]
bounds_g_H= [(0.01, 100)]
bounds_tax=[(-10, 10)]    *  n_a*n_w
bounds_y_0= [(0.01, 100)] *  n_a*n_w
bounds_c_L= [(0.01, 100)] *  n_a*n_w   
bounds_c_H= [(0.01, 100)] *  n_a*n_w
bounds_y_L= [(0.01, 100)] *  n_a*n_w
bounds_y_H= [(0.01, 100)] *  n_a*n_w


# Combine all bounds
bounds = bounds_g_L + bounds_g_H + bounds_tax + bounds_y_0+ bounds_c_L+ bounds_c_H + bounds_y_L+ bounds_y_H


# Initial declaration of all optimization variables
x_initial_flat=np.ones(2+6*n_a*n_w)

# public spending L and H
x_initial_flat[0]=0.1
x_initial_flat[1]=0.1

x0_indiv =np.ones(shape)    

# tax
x0_indiv[0,:,:]=-1.0*np.ones((n_a,n_w))

# production t=0
x0_indiv[1,:,:]=1.5*np.ones((n_a,n_w))
# consumption L
x0_indiv[2,:,:]=0.5*np.ones((n_a,n_w))
# consumption H
x0_indiv[3,:,:]=0.5*np.ones((n_a,n_w))
# production L
x0_indiv[4,:,:]=1.5*np.ones((n_a,n_w))
# production  H
x0_indiv[5,:,:]=1.5*np.ones((n_a,n_w))

x_initial_flat[2:]=x0_indiv.flatten()


res = minimize(fun=lambda x_flat: -f.objective(x_flat, theta_L_no_shock, theta_H_no_shock, omega_L_no_shock, omega_H_no_shock,a,w),\
     x0=x_initial_flat, bounds=bounds, constraints=f.constraints_no_redistribution_non_contingent(), options={'maxiter': 1000, 'disp': False})


res = minimize(fun=lambda x_flat: -f.objective(x_flat, theta_L_no_shock, theta_H_no_shock, omega_L_no_shock, omega_H_no_shock,a,w),\
     x0=res.x, bounds=bounds, constraints=f.constraints_no_redistribution_non_contingent(), options={'maxiter': 1000, 'disp': False})


x_initial_flat = res.x





SHOCK_TYPE = [
    ["no shock",                                theta_L_no_shock, theta_H_no_shock      , omega_L_no_shock, omega_H_no_shock],
    ["shock to preference for public spending", theta_L_no_shock, theta_H_shock         , omega_L_no_shock, omega_H_no_shock],
    ["shock to preference for low skill",       theta_L_no_shock, theta_H_no_shock      , omega_L_no_shock, omega_H_low_skill],
    ["shock to preference for low wealth",      theta_L_no_shock, theta_H_no_shock      , omega_L_no_shock, omega_H_low_wealth],
]




for label_shock, theta_L, theta_H, omega_L, omega_H in SHOCK_TYPE:
    print("--------------------------------")
    print("Running scenario: ", label_shock)

    # (builder, objective, label, x0 source: "initial" or "Lumpsum_tax", minimize options or None)
    SCENARIOS_Opti = [
        # (f.constraints_first_best                      , f.objective, "FIRST BEST"                      ,"orange"),
        # (f.constraints_no_redistribution_non_contingent, f.objective, "NON-CONTINGENT NO REDISTRIBUTION","purple"),
        # (f.constraints_no_redistribution               , f.objective, "NO REDISTRIBUTION"               ,"black"),
        (f.constraints_second_best_non_contingent      , f.objective, "NON-CONTINGENT SECOND BEST"      ,"green"),
        (f.constraints_no_regret                       , f.objective, "NO REGRET"                       ,"red"),
        (f.constraints_second_best                     , f.objective, "SECOND BEST"                     ,"blue"),
    ]


    results = []

    
    
    for build_constraints, objective_fn, label, color in SCENARIOS_Opti:
        constraints = build_constraints()

        x0_flat=x_initial_flat.copy()
        res = minimize(fun=lambda x_flat: -f.objective(x_flat, theta_L, theta_H, omega_L, omega_H,a,w), x0=x0_flat, bounds=bounds, constraints=constraints, options={'maxiter': 1000, 'disp': False})
        # res = minimize_ipopt
        x0_flat = res.x

        iter_count = 0
        while (not np.allclose(res.x, x0_flat)) and (iter_count < 5):
            res = minimize(fun=lambda x_flat: -f.objective(x_flat, theta_L, theta_H, omega_L, omega_H,a,w), x0=x0_flat, bounds=bounds, constraints=constraints, options={'maxiter': 1000, 'disp': False})
            x0_flat = res.x
            iter_count += 1
            print("iter "+label+" "+str(iter_count))
        
        # =x_initial_flat  res.x

        
        results.append(res)

        # next loop initial values are the solution of the previous loop
        # x_initial_flat = res.x


    i=0
    for build_constraints, objective_fn, label, color in SCENARIOS_Opti:

        print("At ", label)
        # print("Objective value: ", -results[i].fun if np.isfinite(-results[i].fun) else float("nan"))
        print("Objective value: ", f.objective(results[i].x, theta_L, theta_H, omega_L, omega_H,a,w) )
        print(" G_L: ", results[i].x[0])
        print(" G_H: ", results[i].x[1])
        i += 1  

    fig = plot_solutions(SCENARIOS_Opti, results)

    fig.savefig("consumption_C_L_C_H_"+label_shock+".png", dpi=150, bbox_inches="tight")


    i=0
    for build_constraints, objective_fn, label, color in SCENARIOS_Opti:
        if label == "NON-CONTINGENT SECOND BEST":
            x_flat_benchmark = results[i].x
            print("Benchmark NON-CONTINGENT SECOND BEST welfare is", -results[i].fun)
            break
        i += 1

    i=0
    for build_constraints, objective_fn, label, color in SCENARIOS_Opti:
        if label != "NON-CONTINGENT SECOND BEST":
            goal_welfare_level = -results[i].fun
            resCE = consumption_equivalent(x_flat_benchmark, theta_L, theta_H, omega_L, omega_H,a,w,goal_welfare_level)
            # print("Consumption equivalent for ", label, "is", resCE)
            print("Consumption equivalent welfare gain above the benchmark for ", label, "is", (resCE-1)*100, "%")
        i += 1


fig.show()



# print(f"Time taken: {end_time - start_time:.2f} seconds")
