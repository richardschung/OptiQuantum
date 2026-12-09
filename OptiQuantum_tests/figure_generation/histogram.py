import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
from pytictoc import TicToc

sys.path.append('../../')
sys.path.append('../')
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import colors
from matplotlib.ticker import PercentFormatter

def main():
    data = np.loadtxt(f'figures_set2/Update June 3/reck_20x20_mesh_visibs_sd_0_0325_loss_1.1dB_1000samples.txt')
    data = data[~np.isnan(data)]
    print("Mean: " + str(np.mean(data)))
    print("Standard deviation: " + str(np.std(data)))
    
    #Plotting code from ONN_Simulation_Class.py
    labels_size = 26
    legend_size = 14
    tick_size = 22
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
    # plt.pcolor(phases, phases, visibs.T, cmap=cmap, rasterized=True, vmin=0, vmax=1)
    plt.hist(data,ec='k', linewidth=1)
    
    ax = plt.gca()
    # ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax.tick_params(axis='both', which='major', labelsize=tick_size)
    ax.set_xlim(0.95,1)
    ax.set_xticks([0.96,0.98,1.0])
    ax.tick_params(axis='x', which='major', length=10)

    plt.xlabel('Visibility', fontsize=labels_size)
    plt.ylabel('Occurences', fontsize=labels_size)
    # cbar = plt.colorbar()
    # cbar.ax.tick_params(labelsize=tick_size)
    # cbar.set_label('Visibility', fontsize=labels_size)
    # plt.title(f'{self.N}$\\times${self.N} {self.topology}', fontsize=labels_size)
    plt.tight_layout()

    # plt.show()

    plt.savefig(f'figures_set2/Update June 29/reck_20x20_histogram.svg')

    plt.clf()

if __name__ == '__main__':
    main()