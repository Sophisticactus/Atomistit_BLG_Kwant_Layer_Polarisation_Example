#---------------------------------------------------------------------------------------------#
#IMPORT
#---------------------------------------------------------------------------------------------#
import numpy as np
import kwant
import scipy.sparse.linalg as sla
import matplotlib.pyplot as plt

def Circular_Eigenstates(para_dict,number_of_eigenstates=10,sigma=0,plotit=False):
    #----------------------------------------------------------------------------------------#
    #Functions
    #----------------------------------------------------------------------------------------#
    def circle(pos):
        x, y , z= pos
        #Why d and not s_f*c ? 
        return x ** 2 + y ** 2 < R ** 2 and 0<=z<d

    #Onsite Energies (Scatter Region/ Leads)
    def onsite_energy(site):
        '''Tags or Real Space?'''
        (x,y,z) = site.pos

        #On_Site_Values--------------------------------
        e_A1 = (1/2)*(-U + delta_AB)
        e_B1 = (1/2)*(-U + 2*Delta_p - delta_AB)

        e_A2 = (1/2)*(U + 2*Delta_p + delta_AB)
        e_B2 = (1/2)*(U - delta_AB)
        #----------------------------------------------

        #Hard Wall Boundary Conditions (Example)
        #Cavity---------------------------------------
        if (x**2+y**2)<inner_radius**2:
            if site.family == A1:
                return  -mu+e_A1
            elif site.family == B1:
                return  -mu+e_B1
            elif site.family == A2:
                return  -mu+e_A2
            else:
                return  -mu+e_B2
        else:
            if site.family == A1:
                return  e_A1
            elif site.family == B1:
                return  e_B1
            elif site.family == A2:
                return  e_A2
            else:
                return  e_B2
        #--------------------------------------------

    #Visuals for the Plots
    def family_colors(site):
        x,y,z = site.pos
        if (site.family==A1 or site.family==B1):# and z!=c:
            return 'red'
        else:
            return 'blue'
        
    #----------------------------------------------------------------------------------------#
    #Parameters
    #----------------------------------------------------------------------------------------#
    a_0 = para_dict['a_carb']
    a = a_0
    d = 1
    c = para_dict['layer_distance']
    
    mu = para_dict['mu']
    Delta_p = para_dict['Delta_p']
    delta_AB = para_dict['delta_AB']
    U = para_dict['U']
    
    gamma_0 = para_dict['gamma_0']
    gamma_1 = para_dict['gamma_1']
    gamma_3 = para_dict['gamma_3']
    gamma_4 = para_dict['gamma_4']
    
    inner_radius = para_dict['inner_radius']
    outer_radius = para_dict['outer_radius']
    
    R = inner_radius+outer_radius
    
    #---------------------------------------------------------------------------------------------# 
    #Defining The Lattice
    #---------------------------------------------------------------------------------------------#
    
    sin_30, cos_30 = (1 / 2, np.sqrt(3) / 2)
    
    #Primitve lattice vectors:
    av_0 = (a,0,0)
    av_1 = (a*sin_30, a*cos_30, 0)
    av_3 = (0,0,d)
    
    #Basis
    bv_0 = (0, 0, 0)
    bv_1 = (0, a / np.sqrt(3), 0)
    bv_2 = (0, a / np.sqrt(3), c)
    bv_3 = (0, 2*a / np.sqrt(3), c)
    
    #Lattice
    bilayer_graphene_lat = kwant.lattice.general([av_0,av_1,av_3],[bv_0,bv_1,bv_2,bv_3])
    
    #One sublattice for each family of basis sites
    A1, B1, A2, B2 = bilayer_graphene_lat.sublattices
    
    
    #------------------------------------------------------------------------------------#
    #Nummerical Bandstructure / Standard Caclulation
    #------------------------------------------------------------------------------------#
    #Hopping between sites
    hoppings_t0 = (((0, 0, 0), A1, B1), ((0, 1, 0), A1, B1), ((-1, 1, 0), A1, B1),
                   ((0, 0, 0), A2, B2), ((0, 1, 0), A2, B2), ((-1, 1, 0), A2, B2))
    hoppings_t1 = (((0,0, 0), B1, A2),)
    hoppings_t3 = (((-1,1, 0), A1, B2),((0,1, 0), A1, B2),((-1,2, 0), A1, B2))
    hoppings_t4 = (((0,0, 0), A1, A2),((0,1, 0), A1, A2),((-1,1, 0), A1, A2),
                   ((0,0, 0), B1, B2),((0,1, 0), B1, B2),((-1,1, 0), B1, B2))
    
    #---------------------------------------------------------------------------------------------#
    #Building The System //  Eigenvalues
    #---------------------------------------------------------------------------------------------#
    #gamma0 and gamma3 have to be multiplied by (-1)
    sys = kwant.Builder()
    sys[bilayer_graphene_lat.shape(circle, (0,0,0))] = onsite_energy
    sys[[kwant.builder.HoppingKind(*hopping) for hopping in hoppings_t0]] = -gamma_0 
    sys[[kwant.builder.HoppingKind(*hopping) for hopping in hoppings_t1]] = gamma_1
    sys[[kwant.builder.HoppingKind(*hopping) for hopping in hoppings_t3]] = -gamma_3 
    sys[[kwant.builder.HoppingKind(*hopping) for hopping in hoppings_t4]] = gamma_4
    sys.eradicate_dangling()

    if plotit == True:
        kwant.plot(sys, site_size=0.18, site_lw=0.01,
                   hop_lw=0.05,site_color=family_colors,
                   dpi=100,file="Circular_System_Outline.png")
        
    sys = sys.finalized()
    ham_mat = sys.hamiltonian_submatrix(sparse=True,params=dict(k_x=0,k_y=0))
    ev, es = sla.eigsh(ham_mat.tocsc(), k=number_of_eigenstates, sigma=sigma, return_eigenvectors=True,tol=1e-6)
    
    #Position of the plot points
    sites_list = list(sys.sites)
    XP = []
    YP = []
    ZP = []

    for site in sites_list:
        XP.append(site.pos[0])
        YP.append(site.pos[1])
        ZP.append(site.pos[2])
        
        
    #Save
    np.save("Eigenvalues",ev)
    np.save("Eigenstates",es)
    np.save("Site_Positions",np.asarray([XP,YP,ZP]))

#--------------------------------------------------------------------------------------------#
# Calculate 
#--------------------------------------------------------------------------------------------#

para_dict = dict()
para_dict['a_carb'] = 0.246 #nm
para_dict['layer_distance'] = 0.2 #Arbitrary (just for visualization) 
para_dict['mu'] = 100 # meV
para_dict['Delta_p'] = 22 #meV
para_dict['delta_AB'] = 0
para_dict['U'] = 40 #meV
para_dict['gamma_0'] = 3160 #meV
para_dict['gamma_1'] = 381 #meV
para_dict['gamma_3'] = 380 #meV 
para_dict['gamma_4'] = 140 #mEV
para_dict['inner_radius'] = 60 #nm
para_dict['outer_radius'] = 20 #nm

Circular_Eigenstates(para_dict,number_of_eigenstates=10,sigma=0)


#---------------------------------------------------------------------------------------------#
# Plot (you might not want to save the files first, but normally I plot the results somewhere else, here it makes little sense)
#----------------------------------------------------------------------------------------------#
es  = np.load("Eigenstates.npy")       # shape: (n_sites, n_eigenstates)
ev  = np.load("Eigenvalues.npy")       # shape: (n_eigenstates,)
pos = np.load("Site_Positions.npy")    # shape: (3, n_sites)  → [X, Y, Z]
 
X, Y, Z = pos[0], pos[1], pos[2]

for state_index in range(10):
  psi  = es[:, state_index]              
  ldos = np.abs(psi) ** 2
  
  
  #Differ between up and down 
  x_up = []
  x_down = []
  y_up = []
  y_down = []
  ldos_up = []
  ldos_down = []
  
  for i in range(0,len(Z)):
      if Z[i]>0:
          x_up.append(X[i])
          y_up.append(Y[i])
          ldos_up.append(ldos[i])
      else:
          x_down.append(X[i])
          y_down.append(Y[i])
          ldos_down.append(ldos[i])
  
  #Marker Size 
  ms = 0.01
  
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
  
  ax1.scatter(x_up, y_up, c=ldos_up, s = ms)
  ax1.set_title("Layer 1")
  ax1.axis("equal")
  
  ax2.scatter(x_down, y_down, c = ldos_down, s= ms)
  ax2.set_title("Layer 2")
  ax2.axis("equal")
  
  plt.tight_layout()
  plt.savefig("Example_LDOS_plot_nr_"+str(state_index)+".png")
  plt.close()



