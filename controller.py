import jax
import jax.numpy as jnp
from jax import jit,grad
import matplotlib.pyplot as plt
import pymupdf
import os
#print(os.getcwd())
from svgelements import *
import io 

x = jnp.arange(0,210)
y = jnp.arange(0,297)

X,Y = jnp.meshgrid(x,y) #mm
X = X * (72/25.4) #pdf points
Y = Y * (72/25.4) #pdf points

def gen_grid(grid_state = 0): 
    W = 210/25.4
    H = 297/25.4

    figsize = (W,H)
    fig, ax = plt.subplots(figsize = figsize)
    ax.set_xlim(0, 210 * 72/25.4)
    ax.set_ylim(0, 297 * 72/25.4)

    ax.set_aspect('equal')
    ax.grid(grid_state)
    return fig, ax

@jit
def U(t,T):
    s = t/T
    return 35*(s**4) - 84*(s**5) + 70*(s**6) - 20*(s**7)


def P(P0,P1,u):
    D = P1-P0
    return P0 + u*D

def optimize_points(points, pen_states): 
    #only applicable for linear case
    i=0
    points_optim = []
    pen_states_optim = []
    n = len(points)
    while i<len(points):
        #print("i= ",i)
        if i == 0 or i == n-1:
            points_optim.append(points[i])
            pen_states_optim.append(pen_states[i])
            i+=1
        else: 
            d1 = jnp.array(points[i]) - jnp.array(points[i-1])
            d2 = jnp.array(points[i+1]) - jnp.array(points[i])
            cross = jnp.cross(d1,d2)
            # print("d1 = ",d1)
            # print("d2 = ",d2)
            # print("cross = ",cross)
            if (pen_states[i] and (not jnp.isclose(cross,0) or pen_states[i]!=pen_states[i-1])) or (not pen_states[i] and pen_states[i-1]) : 
                points_optim.append(points[i])
                pen_states_optim.append(pen_states[i])
                i+=1
            else: 
                i+=1
    
    return jnp.array(points_optim), jnp.array(pen_states_optim)


def a_peak(D,T):
    D_mag = jnp.linalg.norm(D)
    Ca = 84*jnp.sqrt(5)/25
    return Ca*D_mag/(T**2) 
def j_peak(D,T):
    D_mag = jnp.linalg.norm(D)
    Cj = 52.5
    return Cj*D_mag/(T**3)
def A_acc(D,T):
    D_mag = jnp.linalg.norm(D)
    As = 280/11
    return As*(D_mag**2)/(T**3)
def J_acc(D,T):
    D_mag = jnp.linalg.norm(D)
    Js = 1120
    return Js*(D_mag**2)/(T**5)

def Sa(weights, x):
    Ta = jnp.array([x**-2, x**-3, x])
    return weights.T@Ta

def Sj(weights, x):
    Tj = jnp.array([x**-3, x**-5, x])
    return weights.T@Tj


def bisection(f, weights):
    a = 0.
    b = 1.
    thd = 0.5*1e-8
    while jnp.abs((b-a)/2) > thd:
        log_int = jnp.log10(jnp.abs(b-a))
        c = (a+b)/2
        val = f(weights,c)
        if val==jnp.zeros_like(val):
            return c
        elif f(weights,a)*f(weights,c)<0:
            b = c 
        else: 
            a = c 
    
    return c


grad_sa = grad(Sa,1)
grad_sj = grad(Sj,1)

a1,a2,a3 = -1,1,2 #-2Wa-3Wb+Wc>0
j1,j2,j3 = -1,1,2 #-3Wa-5Wb+Wc>0

wa = jnp.array([a1,a2,a3])
wj = jnp.array([j1,j2,j3])
ta = bisection(grad_sa,wa)
print(ta)
tj = bisection(grad_sj,wj)
print(tj)

doc = pymupdf.open("input.pdf")

for page_index, page in enumerate(doc):
    # Convert PDF page to SVG text in memory
    svg_content = page.get_svg_image(matrix=pymupdf.Identity)
    
    # Feed it into your exact original svgelements code
    svg = SVG.parse(io.StringIO(svg_content))

    paths = [element for element in svg.elements()
             if isinstance(element, Path)]
    points = []
    pen_states = []
    for path in paths:
        for segment in path:
            point = segment.end

            if point is not None:
                points.append(tuple(point))

                if isinstance(segment, Move):
                    pen_states.append(0)
                else:
                    pen_states.append(1)
    #print(points)
    #print(pen_states)

    points_optim, pen_states_optim = jnp.array(points), jnp.array(pen_states[1:])
    points_optim = 72*points_optim/96
    #print(points_optim)
    #print(len(pen_states))


    start = points_optim[:-1]
    end = points_optim[1:]
    D = end - start
    D_mag = jnp.linalg.norm(D, axis= 1)
    a_max = 10
    j_max = 10
    Ca,Cj = 84*jnp.sqrt(5)/25, 52.5
    tj_ref = jnp.cbrt(Cj*D_mag/j_max)
    ta_ref = jnp.sqrt(Ca*D_mag/a_max)
    a_ref = a_max
    j_ref = j_max
    As = 280/11
    Js = 1120

    T = ta*ta_ref 
    # print(T)
    t = jnp.linspace(0,T,10)
    u = U(t,T)

    # print(start, end = '\n\n')
    # print(D, end = '\n\n')
    # print(u, end = '\n\n')
    # print(t, end = '\n\n\n')

    # print(start.shape, end = '\n\n')
    # print(D.shape, end = '\n\n')
    # print(u.shape, end = '\n\n')
    # print(t.shape)

    P = start[None,:,:] + u[:,:,None]*D[None,:,:]
    P_trans = P.transpose(1,0,2)
    trajectory = P_trans.reshape((-1,2))
    # print(len(trajectory))
    # print(trajectory.shape)
    # print(P_trans.shape)


doc.close()
