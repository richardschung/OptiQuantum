import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
from pytictoc import TicToc

sys.path.append('../../')
from neuroptica.layers_new import flipped_ReckLayer
from neuroptica.component_layers_new import MZIDelayLayer, PhaseShifterLayer
from neuroptica.components_new import MZI_delay

sys.path.append('../')
from modified_strawberry.decompositions_new import triangular_symmetric

def main():
    timer = TicToc()
    timer.tic()

    max_dB = 0.5
    step_size_dB = 0.05
    n_dB = int(max_dB/step_size_dB) + 1
    losses_dB = np.linspace(0,max_dB,n_dB)

    # n_dB = 51
    # effics = np.linspace(0,1,n_dB)
    # losses_dB = -10*np.log10(effics)
    
    #Get original data
    # unnormed_transmittances = np.loadtxt(f'figures_set1/transmittance_1_2_vs_mean_loss_Clements_1000_samples_1Haar_loss_diff_002_new_loss_V2.txt')
    unnormed_transmittances = np.loadtxt(f'figures_set1/transmittance_1_2_vs_mean_loss_Clements_1000samples_1Haar_loss_diff_002_new_loss_V2.txt')
    norms = np.loadtxt(f'figures_set1/transmittance_1_2_no_err_Clements_1Haar_new_loss.txt')
    transmittances = unnormed_transmittances/norms
    print(transmittances)
    
    #Plotting code from ONN_Simulation_Class.py
    labels_size = 16
    legend_size = 20
    tick_size = 14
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
    plt.figure(figsize=(6.95, 3.5)) # compress the graph (around) quarter in size, by cutting top half and compress horizontally
    plt.plot(losses_dB,transmittances.T[0],"s-",label="Inputs 1 and 2")
    plt.plot(losses_dB,transmittances.T[1],".-",label="Inputs 2 and 3")
    plt.plot(losses_dB,transmittances.T[2],"o-",label="Inputs 3 and 4")
    plt.plot(losses_dB,transmittances.T[3],"^-",label="Inputs 4 and 5")
    plt.plot(losses_dB,transmittances.T[4],"v-",label="Inputs 5 and 6")
    plt.plot(losses_dB,transmittances.T[5],"<-",label="Inputs 6 and 7")
    plt.plot(losses_dB,transmittances.T[6],"^-",label="Inputs 7 and 8")
    
    ax = plt.gca()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax.tick_params(axis='both', which='major', labelsize=tick_size)

    plt.xlabel('Mean Loss(dB)', fontsize=labels_size)
    plt.ylabel(r'Transmittance to ' + '\n' + r'Outputs 1 and 2', fontsize=labels_size)
    plt.ylim(0.25-0.03,0.25+0.03)
    plt.xlim(losses_dB[4]-0.01,losses_dB[4]+0.01)
    plt.xticks([0.19,0.2,0.21])
    # ax.legend(fontsize=tick_size)
    #cbar = plt.colorbar()
    #cbar.ax.tick_params(labelsize=tick_size)
    #cbar.set_label('Fidelity', fontsize=labels_size)
    # plt.title(f'{self.N}$\\times${self.N} {self.topology}', fontsize=labels_size)
    plt.tight_layout()
    print()
    print(max(transmittances[4])-min(transmittances[4]))
    print(max(np.max(transmittances,axis=1)-np.min(transmittances,axis=1)))
    print(min(np.max(transmittances,axis=1)-np.min(transmittances,axis=1)))

    timer.toc()
    
    plt.savefig(f'figures_set2/Update July 1/transmittance_inset.svg')
    plt.show()

if __name__ == '__main__':
    main()
