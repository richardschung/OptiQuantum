import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

sys.path.append('../../')

def main():
    row_num = 3
    col_num = 4
    mesh = np.full((row_num,col_num),np.nan)
    rows = np.arange(0,row_num) + 1
    cols = np.arange(0,col_num) + 1
    n_mzi = 6

    # #Clements indices
    row_inds = [0,2,1,0,2,1]
    col_inds = [0,0,1,2,2,3]
    #Reck indices
    # row_inds = np.array([1,2,1,3,2,1]) - 1
    # col_inds = np.array([1,2,3,3,4,5]) - 1
    #Diamond indices
    # row_inds = np.array([3,2,4,1,3,5,2,4,3]) - 1
    # col_inds = np.array([1,2,2,3,3,3,4,4,5]) - 1

    for n in range(n_mzi):

        visibs = np.loadtxt(f'figures_set1/Update November 19/Clements Mesh/visibiity_vs_phase_sd_Clements_1000samples_MZI_{n+1}.txt')
        # visibs = np.loadtxt(f'figures_set1/visibiity_vs_random_phases_Diamond_1000samples_MZI_{n+1}.txt')

        x = row_inds[n]
        y = col_inds[n]
        mesh[x,y] = visibs[3,3]

    cmap='viridis'

    #Plotting code from ONN_Simulation_Class.py
    labels_size = 14
    legend_size = 14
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
    #plt.figure(figsize=(6.95, 5.03)) # compress the graph (around) quarter in size, by cutting top half and compress horizontally
    plt.pcolormesh(cols, rows, mesh, cmap=cmap, rasterized=True, vmin=0.7, vmax=1)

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

    # plt.show()

    plt.savefig(f'figures_set1/Update May 25/clements_mesh_visibs_std_0_2_rad.png')

    plt.clf()

if __name__ == '__main__':
    main()