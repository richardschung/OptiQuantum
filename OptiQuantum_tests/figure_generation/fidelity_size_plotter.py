import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
from pytictoc import TicToc

sys.path.append('../')
sys.path.append('../../')

def main():
    
    fidels = np.loadtxt(f'figures_set2/Update June 9/fidelity_vs_random_phases_Reck_3_sizes.txt')

    phases = [0,0.4,0.8]

    cmap='gist_heat'

    #Plotting code from ONN_Simulation_Class.py
    labels_size = 20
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
    plt.figure(figsize=(7.5, 5)) # compress the graph (around) quarter in size, by cutting top half and compress horizontally
    plt.plot(phases,fidels[0],"rs-",label="N=4")
    plt.plot(phases,fidels[1],"r^-",label="N=8")
    plt.plot(phases,fidels[2],"ro-",label="N=16")
    
    ax = plt.gca()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='both', which='minor', labelsize=16)
    ax.tick_params(axis='both', which='major', labelsize=16)

    plt.xlabel('Standard Deviation of Phase (Radians)', fontsize=labels_size)
    plt.ylabel('Fidelity', fontsize=labels_size)
    ax.legend(loc='lower left',fontsize=labels_size)
    #cbar = plt.colorbar()
    #cbar.ax.tick_params(labelsize=tick_size)
    #cbar.set_label('Fidelity', fontsize=labels_size)
    # plt.title(f'{self.N}$\\times${self.N} {self.topology}', fontsize=labels_size)
    plt.tight_layout()
    plt.show()

    # plt.savefig(f'figures_set2/Update June 29/fidelity_vs_random_phases_Reck_3_sizes.svg')

if __name__ == '__main__':
    main()