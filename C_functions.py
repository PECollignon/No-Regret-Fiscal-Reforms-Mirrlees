import math
import numpy as np
from numba import njit
import matplotlib.pyplot as plt
from B_parameters import sigma, xi, psi, p_L, p_H,  a, w, density, n_a, n_w, shape



@njit
def _unpack_x_indiv(x_flat):
    return x_flat[2 : 2 +  6 * n_a * n_w].reshape((6, n_a, n_w))


@njit
def u_g(g):

    if xi == 1.:
        # Log utility for sigma = 1 (special case)
        return math.log(g)
    else:
        # Vectorized power operation
        return (g ** (1. - xi) -1.) / (1. - xi)


@njit
def u(c):
    # Ensure ndarray (asarray works in Numba for scalars and arrays)
    c = np.asarray(c)
    
    if sigma == 1.:
        # Log utility for sigma = 1 (special case)
        return np.log(c)
    else:
        # Vectorized power operation
        return (c ** (1. - sigma) -1.) / (1. - sigma)


@njit
def v(y, w):
    y = np.asarray(y)
    w = np.asarray(w)
    large_penalty = 1e12

    # Avoid np.any(w == 0): it can trigger a Numba nditer lowering bug (i1* vs i8*).
    w_flat = w.ravel()
    for i in range(w_flat.shape[0]):
        if w_flat[i] == 0.0:
            raise ValueError("Elements of w must be non-zero to avoid division by zero")

    # Compute with non-negative y to avoid invalid powers, then penalize y < 0 heavily.
    y_safe = np.maximum(y, 0.0)
    base_value = ((y_safe / w) ** (1. + psi) -1.) / (1. + psi)
    return np.where(y < 0.0, large_penalty, base_value)


@njit
def utility(tax,y_0,c_1,y_1,a,w):
    return u(a+y_0-tax)-v(y_0,w)  +  u(c_1) - v(y_1,w) 




# produce expected utility levels over tax, consumption and labour for each asset and skill level.
@njit
def utility_expected(tax,y_0,c_L,c_H,y_L,y_H,a,w):
    return u(a+y_0-tax)-v(y_0,w)+p_L*(  u(c_L) - v(y_L,w)   ) + p_H*(  u(c_H) - v(y_H,w)  ) 





@njit
def objective(x_flat, theta_L, theta_H, omega_L, omega_H,a,w):
    g_L=x_flat[0]
    g_H=x_flat[1]
    x_indiv=x_flat[2:].reshape(shape)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]

    return np.sum(   (  p_L*utility(tax,y_0,c_L,y_L,a,w)*omega_L   + p_H*utility(tax,y_0,c_H,y_H,a,w)*omega_H     )*density )  \
           + p_L*theta_L*u_g(g_L)+ p_H*theta_H*u_g(g_H) 

# @njit
# def objective_NC(x_flat, theta_L, theta_H, omega_L, omega_H,a,w):
#     g_L=x_flat[0]
#     g_H=x_flat[1]
#     x_indiv=_unpack_x_indiv(x_flat)
#     tax = x_indiv[0,:,:]
#     y_0 = x_indiv[1,:,:]
#     c_L = x_indiv[2,:,:]
#     c_H = x_indiv[3,:,:]
#     y_L = x_indiv[4,:,:]
#     y_H = x_indiv[5,:,:]


@njit
def resource_L(x_flat):
    g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]

    return np.sum((tax+y_L-c_L-g_L)*density)

@njit
def resource_H(x_flat):
    # g_L=x_flat[0]
    g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]

    return np.sum((tax+y_H-c_H-g_H)*density)



# The individual resource/budget constraints
@njit
def resource_indiv_L(x_flat):
    g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]

    return ((tax+y_L-c_L-g_L)).flatten()


@njit
def resource_indiv_H(x_flat):
    # g_L=x_flat[0]
    g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]

    return ((tax+y_H-c_H-g_H)).flatten()
   

# for the incentive compatibility constraints between two types of agents
@njit
def delta_utility(i1,j1,i2,j2,x_flat):
    # g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]
    
    return utility_expected(tax[i1,j1],y_0[i1,j1],c_L[i1,j1],c_H[i1,j1],y_L[i1,j1],y_H[i1,j1],a[i1,j1],w[i1,j1])-utility_expected(tax[i2,j2],y_0[i2,j2],c_L[i2,j2],c_H[i2,j2],y_L[i2,j2],y_H[i2,j2],a[i1,j1],w[i1,j1])




@njit
def delta_utility_L(i1,j1,i2,j2,x_flat):
    # g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]
    
    return utility(tax[i1,j1],y_0[i1,j1],c_L[i1,j1],y_L[i1,j1],a[i1,j1],w[i1,j1])-utility(tax[i2,j2],y_0[i2,j2],c_L[i2,j2],y_L[i2,j2],a[i1,j1],w[i1,j1])

@njit
def delta_utility_H(i1,j1,i2,j2,x_flat):
    # g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]
    
    return utility(tax[i1,j1],y_0[i1,j1],c_H[i1,j1],y_H[i1,j1],a[i1,j1],w[i1,j1])-utility(tax[i2,j2],y_0[i2,j2],c_H[i2,j2],y_H[i2,j2],a[i1,j1],w[i1,j1])






 # for the Secon-Best incentive compatibility constraints   
@njit
def delta_utility_vec(i1,j1,x_flat):
    g_L=x_flat[0]
    g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]
    
    # return utility(tax[i1,j1],c_L[i1,j1],c_H[i1,j1],y_L[i1,j1],y_H[i1,j1],g_L,g_H,a[i1,j1],w[i1,j1])-utility(tax,c_L,c_H,y_L,y_H,g_L,g_H,a[i1,j1],w[i1,j1]).flatten()
    return (utility_expected(tax[i1,j1],y_0[i1,j1],c_L[i1,j1],c_H[i1,j1],y_L[i1,j1],y_H[i1,j1],a[i1,j1],w[i1,j1])-utility_expected(tax[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_0[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],c_L[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],c_H[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_L[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_H[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],a[i1,j1],w[i1,j1])).flatten()


 # for the NR incentive compatibility constraints   (for each state)
@njit
def delta_utility_vec_L(i1,j1,x_flat):
    g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]
    
    # return utility(tax[i1,j1],c_L[i1,j1],c_L[i1,j1],y_L[i1,j1],y_L[i1,j1],g_L,g_L,a[i1,j1],w[i1,j1])-utility(tax,c_L,c_L,y_L,y_L,g_L,g_L,a[i1,j1],w[i1,j1]).flatten()
    return (utility(tax[i1,j1],y_0[i1,j1],c_L[i1,j1],y_L[i1,j1],a[i1,j1],w[i1,j1])    -utility(tax[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_0[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],c_L[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_L[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],a[i1,j1],w[i1,j1])).flatten()




@njit
def delta_utility_vec_H(i1,j1,x_flat):
    # g_L=x_flat[0]
    g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]
    
    # return utility(tax[i1,j1],c_H[i1,j1],c_H[i1,j1],y_H[i1,j1],y_H[i1,j1],g_H,g_H,a[i1,j1],w[i1,j1])-utility(tax,c_H,c_H,y_H,y_H,g_H,g_H,a[i1,j1],w[i1,j1]).flatten()
    return (utility(tax[i1,j1],y_0[i1,j1],c_H[i1,j1],y_H[i1,j1],a[i1,j1],w[i1,j1])    -utility(tax[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_0[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],c_H[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],y_H[max(0,i1-1):min(n_a,i1+2),max(0,j1-2):min(n_w,j1+2)],a[i1,j1],w[i1,j1])).flatten()



@njit
def delta_L_H_indiv_vec(x_flat):
    g_L = x_flat[0]
    g_H = x_flat[1]
    x_indiv = _unpack_x_indiv(x_flat)
    # tax = x_indiv[0,:,:]
    # y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]

    # Vector of equalities H == L for individual variables and public good.
    return np.concatenate(((y_H - y_L).ravel(), (c_H - c_L).ravel(), np.array([g_H - g_L]),(y_L - y_H).ravel(), (c_L - c_H).ravel(), np.array([g_L - g_H])))




 
# To impose non-decreasingness on inv w.r.t to wealth

@njit
def delta_tax(x_flat):
    # g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=_unpack_x_indiv(x_flat)
    tax = x_indiv[0,:,:]
    # y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]
    return (tax[1:, :] - tax[:-1, :]).ravel()
   
# To impose non-decreasingness on y_L w.r.t to skill
@njit
def delta_y_L(x_flat):
     # g_L=x_flat[0]
     # g_H=x_flat[1]
    x_indiv=x_flat[2:].reshape(shape)
    # tax = x_indiv[0,:,:]
    # y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]

    return  (y_L[:, 1:] - y_L[:, :-1]).ravel()
 
 # To impose non-decreasingness on y_H w.r.t to skill
@njit
def delta_y_H(x_flat):
     # g_L=x_flat[0]
     # g_H=x_flat[1]
    x_indiv=x_flat[2:].reshape(shape)
    # tax = x_indiv[0,:,:]
    # y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    y_H = x_indiv[5,:,:]

    return  (y_H[:, 1:] - y_H[:, :-1]).ravel()
 
 # To impose non-decreasingness on c_L w.r.t to skill
@njit
def delta_c_L(x_flat):
    # g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=x_flat[2:].reshape(shape)
    # tax = x_indiv[0,:,:]
    # y_0 = x_indiv[1,:,:]
    c_L = x_indiv[2,:,:]
    # c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]

    return  (c_L[:, 1:] - c_L[:, :-1]).ravel()   

 # To impose non-decreasingness on c_H w.r.t to skill
@njit
def delta_c_H(x_flat):
    # g_L=x_flat[0]
    # g_H=x_flat[1]
    x_indiv=x_flat[2:].reshape(shape)
    # tax = x_indiv[0,:,:]
    # y_0 = x_indiv[1,:,:]
    # c_L = x_indiv[2,:,:]
    c_H = x_indiv[3,:,:]
    # y_L = x_indiv[4,:,:]
    # y_H = x_indiv[5,:,:]
    return  (c_H[:, 1:] - c_H[:, :-1]).ravel()





def constraints_first_best():
    c = [
        {"type": "ineq", "fun": resource_L},
        {"type": "ineq", "fun": resource_H},
    ]


    return c


def constraints_no_redistribution():

    c = [
        {"type": "ineq", "fun": resource_indiv_L},
        {"type": "ineq", "fun": resource_indiv_H},
    ]


    # c.append(   {"type": "ineq", "fun": delta_tax } )
    # c.append(   {"type": "ineq", "fun": delta_y_L } )
    # c.append(   {"type": "ineq", "fun": delta_y_H } )
    # c.append(   {"type": "ineq", "fun": delta_c_L } )
    # c.append(   {"type": "ineq", "fun": delta_c_H } )

    return c

 

def constraints_no_redistribution_non_contingent():

    c = [
        {"type": "ineq", "fun": resource_indiv_L},
        {"type": "ineq", "fun": resource_indiv_H},
    ]

    c.append(   {"type": "ineq", "fun": delta_L_H_indiv_vec } )


    return c

 

def constraints_second_best_non_contingent():
    c = [
        {"type": "ineq", "fun": resource_L},
        {"type": "ineq", "fun": resource_H},
    ]

    # c.append(   {"type": "ineq", "fun": delta_tax } )
    # c.append(   {"type": "ineq", "fun": delta_y_L } )
    # c.append(   {"type": "ineq", "fun": delta_y_H } )
    # c.append(   {"type": "ineq", "fun": delta_c_L } )
    # c.append(   {"type": "ineq", "fun": delta_c_H } )


    c.append(   {"type": "ineq", "fun": delta_L_H_indiv_vec } )


    for i1 in range(n_a):
        for j1 in range(n_w):
            for i2 in range(n_a):
                for j2 in range(n_w):
                    if (i2 == i1-1 and  j2 == j1-1) or (i2 == i1 and  j2 == j1-1) or (i2 == i1-1 and  j2 == j1):
                    # if abs(i1 - i2) <= 1 and abs(j1 - j2) <= 1 and (i1 != i2 or j1 != j2) :
                        c.append(
                            {
                                "type": "ineq",
                                "fun": lambda x_flat, i1=i1, j1=j1, i2=i2, j2=j2: delta_utility(i1, j1, i2, j2, x_flat),
                            }
                        )

    # for i1 in range(n_a):
    #     for j1 in range(n_w):
    #         c.append(
    #             {
    #                 "type": "ineq",
    #                 "fun": lambda x_flat, i1=i1, j1=j1: delta_utility_vec_L(i1, j1, x_flat),
    #             }
    #         )
    # for i1 in range(n_a):
    #     for j1 in range(n_w):
    #         c.append(
    #             {
    #                 "type": "ineq",
    #                 "fun": lambda x_flat, i1=i1, j1=j1: delta_utility_vec_H(i1, j1, x_flat),
    #             }
    #         )



    return c


def constraints_no_regret():
    c = [
        {"type": "ineq", "fun": resource_L},
        {"type": "ineq", "fun": resource_H},
    ]


    # c.append(   {"type": "ineq", "fun": delta_tax } )
    # c.append(   {"type": "ineq", "fun": delta_y_L } )
    # c.append(   {"type": "ineq", "fun": delta_y_H } )
    # c.append(   {"type": "ineq", "fun": delta_c_L } )
    # c.append(   {"type": "ineq", "fun": delta_c_H } )
    for i1 in range(n_a):
        for j1 in range(n_w):
            for i2 in range(n_a):
                for j2 in range(n_w):
                    if (i2 == i1-1 and  j2 == j1-1) or (i2 == i1 and  j2 == j1-1) or (i2 == i1-1 and  j2 == j1):
                        c.append(
                            {
                                "type": "ineq",
                                "fun": lambda x_flat, i1=i1, j1=j1, i2=i2, j2=j2: delta_utility_L(i1, j1, i2, j2, x_flat),
                            }
                        )
                        c.append(
                            {
                                "type": "ineq",
                                "fun": lambda x_flat, i1=i1, j1=j1, i2=i2, j2=j2: delta_utility_H(i1, j1, i2, j2, x_flat),
                            }
                        )


    # for i1 in range(n_a):
    #     for j1 in range(n_w):
    #         c.append(
    #             {
    #                 "type": "ineq",
    #                 "fun": lambda x_flat, i1=i1, j1=j1: delta_utility_vec_L(i1, j1, x_flat),
    #             }
    #         )
    # for i1 in range(n_a):
    #     for j1 in range(n_w):
    #         c.append(
    #             {
    #                 "type": "ineq",
    #                 "fun": lambda x_flat, i1=i1, j1=j1: delta_utility_vec_H(i1, j1, x_flat),
    #             }
    #         )
    return c


def constraints_second_best():
    c = [
        {"type": "ineq", "fun": resource_L},
        {"type": "ineq", "fun": resource_H},
    ]


    # c.append(   {"type": "ineq", "fun": delta_tax } )
    # c.append(   {"type": "ineq", "fun": delta_y_L } )
    # c.append(   {"type": "ineq", "fun": delta_y_H } )
    # c.append(   {"type": "ineq", "fun": delta_c_L } )
    # c.append(   {"type": "ineq", "fun": delta_c_H } )
    


    for i1 in range(n_a):
        for j1 in range(n_w):
            for i2 in range(n_a):
                for j2 in range(n_w):
                    if (i2 == i1-1 and  j2 == j1-1) or (i2 == i1 and  j2 == j1-1) or (i2 == i1-1 and  j2 == j1):
                        c.append(
                            {
                                "type": "ineq",
                                "fun": lambda x_flat, i1=i1, j1=j1, i2=i2, j2=j2: delta_utility(i1, j1, i2, j2, x_flat),
                            }
                        )


    # for i1 in range(n_a):
    #     for j1 in range(n_w):
    #         c.append(
    #             {
    #                 "type": "ineq",
    #                 "fun": lambda x_flat, i1=i1, j1=j1: delta_utility_vec(i1, j1, x_flat),
    #             }
    #         )
    return c




def unpack_solution(result):
    x_indiv = (result.x[2:]).reshape(shape)
    return {
        "c0": a - x_indiv[0, :, :],
        "tax": x_indiv[0, :, :],
        "y_0": x_indiv[1, :, :],
        "c1_L": x_indiv[2, :, :],
        "c1_H": x_indiv[3, :, :],
        "y_L": x_indiv[4, :, :],
        "y_H": x_indiv[5, :, :],
        "g_L": result.x[0],
        "g_H": result.x[1],
    }


def print_solution(label, result, u):
    print(f"Optimal {label} solution for c0 :", u["c0"])
    print(f"Optimal {label} solution for tax :", u["tax"])
    print(f"Optimal {label} solution for c1_L :", u["c1_L"])
    print(f"Optimal {label} solution for c1_H :", u["c1_H"])
    print(f"Optimal {label} solution for y_L :", u["y_L"])
    print(f"Optimal {label} solution for y_H :", u["y_H"])
    print(f"Optimal {label} solution for g_L :", u["g_L"])
    print(f"Optimal {label} solution for g_H :", u["g_H"])
    print(f"Objective value at {label} optimum:", -result.fun)
    print("Success:", result.success)
    print("Message:", result.message)

