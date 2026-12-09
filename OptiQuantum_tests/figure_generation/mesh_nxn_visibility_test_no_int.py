'''Program to test HOM interferometry simulation using Neuroptica layers.
Current layer to test is an MZI mesh with all components in bar state.
'''
import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from pytictoc import TicToc

sys.path.append('../../')
sys.path.append('../')
from neuroptica.layers_new import ClementsLayer, flipped_ReckLayer, DiamondLayer
from metrics import visibility

def main():
    timer = TicToc()

    #Mesh size
    N = 20

    phase_std = 0.002 #Standarrd deviation of phase in radians
    mesh_type = 'Clements'

    #Create Mesh
    if mesh_type == 'Clements':
        network = ClementsLayer(N, phases=[(np.pi, np.pi) for _ in range(int(N*(N-1)/2))], phase_uncert=phase_std, loss_dB=1.1/20)
        depth = N
        height = N-1
    if mesh_type == 'Reck':
        network = flipped_ReckLayer(N, phases=[(np.pi, np.pi) for _ in range(int(N*(N-1)/2))], phase_uncert=phase_std)
        depth = 2*N-3
        height = N-1
    if mesh_type == 'Diamond':
        network = DiamondLayer(N, phases=[(np.pi, np.pi) for _ in range(int((N-1)**2))], phase_uncert=phase_std)
        depth = 2*N-3
        height = depth
    mesh = network.mesh

    timer.tic()

    n_samples = 1000

    mesh_visibs = np.full((depth,height),np.nan)
    visib_samples = np.zeros(n_samples)
    
    #Apply a covariance
    alpha = 1.5
    exps = np.append(np.arange(1,depth/2 + 1),np.arange(depth/2,0,-1))
    alphas = alpha**exps
    for i in range(len(mesh.layers)):
        for mzi in mesh.layers[i]:
            mzi.phase_uncert_theta = alphas[i]*mzi.phase_uncert_theta
            mzi.phase_uncert_phi = alphas[i]*mzi.phase_uncert_phi
    
    for i in range(len(mesh.layers)):
        print(i)
        for mzi in mesh.layers[i]:

            mzi.theta = np.pi/2 #Set MZI under test to 50:50 BS
            mzi.phi = 0
    
            for sample in range(n_samples):
                for layer_cur in mesh.layers:
                    for mzi_cur in layer_cur:
                        mzi_cur.randomize_errors()

                visib_samples[sample] = visibility(mesh, mzi.m, mzi.n, mzi.m, mzi.n)

            mesh_visibs[i,mzi.m] = np.mean(visib_samples)
            #print(visibs[i,j])
            
            mzi.theta = np.pi #Restore bar state to MZI under test
            mzi.phi = np.pi

    cmap='viridis'

    #Plotting code from ONN_Simulation_Class.py
    labels_size = 14
    legend_size = 30
    tick_size = 12
    contour_color = (0.36, 0.54, 0.66)
    contour_color2 = 'black'
    contour_linewidth = 3.5
    tick_fmt = '%.2f'
    # plt.rcParams['font.family'] = 'STIXGeneral'
    # rc('font', weight='bold',**{'family':'serif','serif':['Times New Roman']})
    # rc('text', usetex=True)
    # the above settings has no effect... has to use preamble to change fonts
    rc('text.latex', preamble=r'\usepackage{mathptmx}')

    # Plot Loss + Phase uncert accuracies
    # plt.pcolor(self.loss_dB, self.phase_uncert_theta, self.accuracy_LPU, vmin=100/(self.N+1)*0, vmax=100, cmap=cmap, rasterized=True)
    plt.figure(figsize=(6.95, 5.03)) # compress the graph (around) quarter in size, by cutting top half and compress horizontally
    plt.pcolor(np.arange(0,depth)+1, np.arange(0,height)+1, mesh_visibs.T, cmap=cmap, rasterized=True, vmin=0.9, vmax=1)

    ax = plt.gca()
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax.tick_params(axis='both', which='major', labelsize=tick_size)
    ax.set_aspect('equal')
    ax.invert_yaxis()

    plt.xlabel('Column Number', fontsize=labels_size)
    plt.ylabel('Row Number', fontsize=labels_size)
    cbar = plt.colorbar()
    cbar.ax.tick_params(labelsize=tick_size)
    cbar.set_label('Visibility', fontsize=labels_size)
    # plt.title(f'{self.N}$\\times${self.N} {self.topology}', fontsize=labels_size)
    plt.tight_layout()

    plt.savefig(f'figures_set2/Update June 9/clements_20x20_mesh_visibs_sd_0_0325_loss_1.1dB_1000samples_covar.png')

    #Save Data
    np.savetxt(f'figures_set2/Update June 9/clements_20x20_mesh_visibs_sd_0_0325_loss_1.1dB_1000samples_covar.txt',mesh_visibs)

    timer.toc()
    if np.any(mesh_visibs < 0.9):
        print("A visibility <0.9 exists")

    
if __name__ == '__main__':
    main()
