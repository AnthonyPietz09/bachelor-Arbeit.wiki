import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import sys
from scipy import integrate
from scipy import special

#Runge Kutta 4 mit Diagonalform
def rk4(q_nu,q_du_p,q_su_p,q_du_m,q_su_m,t):
    k_1 = Q_nu(q_nu,t)
    k_2 = Q_nu(q_nu + h/2*k_1,t)
    k_3 = Q_nu(q_nu + h/2*k_2,t)
    k_4 = Q_nu(q_nu + h*k_3,t)

    k_11 = Q_du_p(q_du_p,t)
    k_22 = Q_du_p(q_du_p + h/2*k_1,t)
    k_33 = Q_du_p(q_du_p + h/2*k_2,t)
    k_44 = Q_du_p(q_du_p + h*k_3,t)
    
    k_111 = Q_su_p(q_su_p,t)
    k_222 = Q_su_p(q_su_p + h/2*k_1,t)
    k_333 = Q_su_p(q_su_p + h/2*k_2,t)
    k_444 = Q_su_p(q_su_p + h*k_3,t)
    
    k_5 = Q_du_m(q_du_m,t)
    k_6 = Q_du_m(q_du_m + h/2*k_1,t)
    k_7 = Q_du_m(q_du_m + h/2*k_2,t)
    k_8 = Q_du_m(q_du_m + h*k_3,t)
    
    k_55 = Q_su_m(q_su_m,t)
    k_66 = Q_su_m(q_su_m + h/2*k_1,t)
    k_77 = Q_su_m(q_su_m + h/2*k_2,t)
    k_88 = Q_su_m(q_su_m + h*k_3,t)
    
    q_nu = q_nu + h/6*(k_1 + 2*(k_2 + k_3) + k_4)
    q_du_p = q_du_p + h/6*(k_11 + 2*(k_22 + k_33) + k_44)
    q_su_p = q_su_p + h/6*(k_111 + 2*(k_222 + k_333) + k_444)
    q_du_m = q_du_m + h/6*(k_5 + 2*(k_6 + k_7) + k_8)
    q_su_m = q_su_m + h/6*(k_55 + 2*(k_66 + k_77) + k_88)
    
    return q_nu,q_du_p,q_su_p ,q_du_m,q_su_m

#Runge Kutta 4 mit gekoppelten DGL
def rk4_1(q_s,g,t):
    k_1 = Q_s(q_s,g,t)
    k_11 = G(q_s,g,t)
    
    k_2 = Q_s(q_s + h/2*k_1,g + h/2*k_11,t)
    k_22 = G(q_s + h/2*k_1,g + h/2*k_11,t)
    
    k_3 = Q_s(q_s + h/2*k_2,g + h/2*k_2,t)
    k_33 = G(q_s + h/2*k_1,g + h/2*k_11,t)
    
    k_4 = Q(q_s + h/2*k_3,g + h/2*k_33,t)
    k_44 = G(q_s + h/2*k_1,g + h/2*k_11,t)
    
    q_s = q_s + h/6*(k_1 + 2*(k_2 + k_3) + k_4
    g = g + h/6*(k_11 + 2*(k_22 + k_33))+ k_44
                     
    return q_s,g

#Der einfache Fall 
#Der Großbuchstabe stellt immer die Änderung der Verteilung an, wohingegen der Kleinbuchstabe für das jeweilige Punktteilchen steht
def Q_nu(t):
    return a_s(t)*I_P_qq_1(z,t)*q_nu(t)

def Q_du_p(t):
    return a_s(t)*I_P_qq_2(z,t)*q_du_p(t)

def Q_su_p(t):
    return a_s(t)*I_P_qq_3(z,t)*q_su_p(t)

def Q_du_m(t):
    return a_s(t)*I_P_qq_4(z,t)*q_du_m(t)

def Q_su_m(t):
    return a_s(t)*I_P_qq_5(z,t)*q_su_m(t)


#Der Fall der gekoppelten DGL 
def Q_s(t):
    return a_s(t)*I_P_qq_6*q_s(t) + a_s(t)*I_P_qg*g(t)
    #Hier sind die q_s und g's einträge des q[i] Vektors

def G(t):
    return a_s(t)*I_P_gq*q_s(t) + a_s(t)*I_P_gg*g(t)
    #Hier sind die q_s und g's einträge des q[i] Vektors

def a_s(t):
    return a

#Definitionen der Splitting Funtkionen, wobei Delta_Fkt separat ausgewertet wurden.
def I_P_qq_1(z,t):
    return (C_F)*(integrate.simps(((1+z**2)*w_beta1[1] - 2*w_beta[1])/(1 - z),z,0.001) + (2*np.ln(1-np.exp(-y1)) + 3/2)*w_beta[1])
def I_P_qq_2(z,t):
    return (C_F)*(integrate.simps(((1+z**2)*w_beta1[2] - 2*w_beta[2])/(1 - z),z,0.001) + (2*np.ln(1-np.exp(-y1)) + 3/2)*w_beta[2])
def I_P_qq_3(z,t):
    return (C_F)*(integrate.simps(((1+z**2)*w_beta1[3] - 2*w_beta[3])/(1 - z),z,0.001) + (2*np.ln(1-np.exp(-y1)) + 3/2)*w_beta[3])
def I_P_qq_4(z,t):
    return (C_F)*(integrate.simps(((1+z**2)*w_beta1[4] - 2*w_beta[4])/(1 - z),z,0.001) + (2*np.ln(1-np.exp(-y1)) + 3/2)*w_beta[4])
def I_P_qq_5(z,t):
    return (C_F)*(integrate.simps(((1+z**2)*w_beta1[5] - 2*w_beta[5])/(1 - z),z,0.001) + (2*np.ln(1-np.exp(-y1)) + 3/2)*w_beta[5])     
def I_P_qq_6(z,t):
    return (C_F)*(integrate.simps(((1+z**2)*w_beta1[6] - 2*w_beta[6])/(1 - z),z,0.001) + (2*np.ln(1-np.exp(-y1)) + 3/2)*w_beta[6])     
    #Überlegen was y1 in der exp. Funkt. genau ist

def I_P_qg(z,t):
    return T_F*integrate.simps(((z)**2 + (1-z)**2)*w_beta1[7],z,0.001)

def I_P_gq(z,t):
    return C_F*integrate.simps(((1 + (1-z)**2))/z*w_beta1[6],z,0.001)

def I_P_gg(z,t):
    return 2*C_A*(integrate.simps(6*(1-z)/z + z*(1-z) + (6*z*w_beta1[7]- 6*w_beta[7])/(1-z),z,0.001) + (6*np.ln(1-np.exp(-y1)) + (11*C_A- 4*n_f*T_F)/6)*w_beta[7])
    #Überlegen was y1 in der exp. Funkt. genau ist

#Lagrange Interpolation
def w_1(y,y1,y2,y3,y4,y5,y6):
    return (y-y2)/(y1-y2)*(y-y3)/(y1-y3)*(y-y4)/(y1-y4)*(y-y5)/(y1-y5)*(y-y6)/(y1-y6)
def w_11(y,y1,y2,y3,y4,y5,y6):
    y = y_alpha + np.ln(z)
    y1 = y_alpha1 + np.ln(z1)
    y2 = y_alpha2 + np.ln(z2)
    y3 = y_alpha3 + np.ln(z3)
    y4 = y_alpha4 + np.ln(z4)
    y5 = y_alpha5 + np.ln(z5)
    y6 = y_alpha6 + np.ln(z6)
    return (y-y2)/(y1-y2)*(y-y3)/(y1-y3)*(y-y4)/(y1-y4)*(y-y5)/(y1-y5)*(y-y6)/(y1-y6)

def w_2(y,y1,y2,y3,y4,y5,y6):
    return (y-y1)/(y2-y1)*(y-y3)/(y2-y3)*(y-y4)/(y2-y4)*(y-y5)/(y2-y5)*(y-y6)/(y2-y6)
def w_22(y,y1,y2,y3,y4,y5,y6):
    y = y_alpha + np.ln(z)
    y1 = y_alpha1 + np.ln(z1)
    y2 = y_alpha2 + np.ln(z2)
    y3 = y_alpha3 + np.ln(z3)
    y4 = y_alpha4 + np.ln(z4)
    y5 = y_alpha5 + np.ln(z5)
    y6 = y_alpha6 + np.ln(z6) 
    return (y-y1)/(y2-y1)*(y-y3)/(y2-y3)*(y-y4)/(y2-y4)*(y-y5)/(y2-y5)*(y-y6)/(y2-y6)

def w_3(y,y1,y2,y3,y4,y5,y6):
    return (y-y1)/(y3-y1)*(y-y2)/(y3-y2)*(y-y4)/(y3-y4)*(y-y5)/(y3-y5)*(y-y6)/(y3-y6)
def w_33(y,y1,y2,y3,y4,y5,y6):
    y = y_alpha + np.ln(z)
    y1 = y_alpha1 + np.ln(z1)
    y2 = y_alpha2 + np.ln(z2)
    y3 = y_alpha3 + np.ln(z3)
    y4 = y_alpha4 + np.ln(z4)
    y5 = y_alpha5 + np.ln(z5)
    y6 = y_alpha6 + np.ln(z6) 
    return (y-y1)/(y3-y1)*(y-y2)/(y3-y2)*(y-y4)/(y3-y4)*(y-y5)/(y3-y5)*(y-y6)/(y3-y6)
    
def w_4(y,y1,y2,y3,y4,y5,y6):
    return (y-y1)/(y4-y1)*(y-y2)/(y4-y2)*(y-y3)/(y4-y3)*(y-y5)/(y4-y5)*(y-y6)/(y4-y6)
def w_44(y,y1,y2,y3,y4,y5,y6):
    y = y_alpha + np.ln(z)
    y1 = y_alpha1 + np.ln(z1)
    y2 = y_alpha2 + np.ln(z2)
    y3 = y_alpha3 + np.ln(z3)
    y4 = y_alpha4 + np.ln(z4)
    y5 = y_alpha5 + np.ln(z5)
    y6 = y_alpha6 + np.ln(z6) 
    return (y-y1)/(y4-y1)*(y-y2)/(y4-y2)*(y-y3)/(y4-y3)*(y-y5)/(y4-y5)*(y-y6)/(y4-y6)

def w_5(y,y1,y2,y3,y4,y5,y6):
    return (y-y1)/(y5-y1)*(y-y2)/(y5-y2)*(y-y3)/(y5-y3)*(y-y4)/(y5-y4)*(y-y6)/(y5-y6)
def w_55(y,y1,y2,y3,y4,y5,y6):
    y = y_alpha + np.ln(z)
    y1 = y_alpha1 + np.ln(z1)
    y2 = y_alpha2 + np.ln(z2)
    y3 = y_alpha3 + np.ln(z3)
    y4 = y_alpha4 + np.ln(z4)
    y5 = y_alpha5 + np.ln(z5)
    y6 = y_alpha6 + np.ln(z6) 
    return (y-y1)/(y5-y1)*(y-y2)/(y5-y2)*(y-y3)/(y5-y3)*(y-y4)/(y5-y4)*(y-y6)/(y5-y6)

def w_6(y,y1,y2,y3,y4,y5,y6):
    return (y-y1)/(y6-y1)*(y-y2)/(y6-y2)*(y-y3)/(y6-y3)*(y-y4)/(y6-y4)*(y-y5)/(y6-y5)
def w_66(y,y1,y2,y3,y4,y5,y6):
    y = y_alpha + np.ln(z)
    y1 = y_alpha1 + np.ln(z1)
    y2 = y_alpha2 + np.ln(z2)
    y3 = y_alpha3 + np.ln(z3)
    y4 = y_alpha4 + np.ln(z4)
    y5 = y_alpha5 + np.ln(z5)
    y6 = y_alpha6 + np.ln(z6) 
    return (y-y1)/(y6-y1)*(y-y2)/(y6-y2)*(y-y3)/(y6-y3)*(y-y4)/(y6-y4)*(y-y5)/(y6-y5)

w_beta = list()
w_beta.append(w_1)
w_beta.append(w_2)
w_beta.append(w_3)
w_beta.append(w_4)
w_beta.append(w_5)
w_beta.append(w_6)

w_beta1 = list()
w_beta1.append(w_11)
w_beta1.append(w_22)
w_beta1.append(w_33)
w_beta1.append(w_44)
w_beta1.append(w_55)
w_beta1.append(w_66)

#Parameter
C_F = 4/3
C_A = 3
T_F = 1/2
n_f = 3
N_x = 256
N_y = 256
N_t = 100
h = 10
N_time = 1000
a = 1

x = np.arange(N_x) #Bjorken x
y = np.ln(1/x)
z = np.arange(np.exp(-y1),1,0.001) #Integration
z1 = 
z2 =
z3 =
z4 =
z5 =
z6 =
t = np.arange(N_t)*h    # t = ln(Q²)


#Anfangsbedingungen
q_nu[0] =
q_du_p[0] =
q_su_p[0] =
q_du_m[0] =
q_su_m[0] =
q_s[0] =
g[0] =


#Lagrange Interpolation
y1 =
y2 =
y3 =
y4 =
y5 =
y6 =
y_alpha1 = 
y_alpha2 = 
y_alpha3 =
y_alpha4 =
y_alpha5 =
y_alpha6 =

#Implementieren der Runge Kutta Algorithmen,nur 2ter kasten vonnöten
for i in range(N_time):
    Verteilung_1 = rk4(q_nu,q_du_p,q_su_p,q_du_m,q_su_m,t)
    Verteilung = rk4_1(q_s,g,t)
    
    
    
    
plt.ion()
for i in range(N_time):
    if i%10 == 0:
        plt.cla()
        plt.plot(x,q_nu[i])
        plt.draw

plt.xlabel("Bjorken x")
plt.ylabel("Intensität")
plt.show()