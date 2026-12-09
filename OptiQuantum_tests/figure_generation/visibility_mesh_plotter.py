import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

sys.path.append('../../')

def main():
    visibs = np.loadtxt(f'figures_set2/Update June 3/clements_20x20_mesh_visibs_sd_0_0325_loss_1.1dB_1000samples.txt')
    (cols,rows) = np.shape(visibs)

    cmap='viridis'

    #Plotting code from ONN_Simulation_Class.py
    labels_size = 20
    legend_size = 14
    tick_size = 16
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
    plt.pcolor(np.arange(0,cols)+1, np.arange(0,rows)+1, visibs.T, cmap=cmap, rasterized=True, vmin=0.9, vmax=1)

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

    plt.savefig(f'figures_set2/Update June 29/clements_20x20_mesh_visibs_sd_0_0325_loss_1.1dB_1000samples.svg')

    plt.clf()

if __name__ == '__main__':
    main()