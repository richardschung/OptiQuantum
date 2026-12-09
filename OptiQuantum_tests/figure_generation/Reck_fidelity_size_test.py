'''Program to test HOM interferometry simulation using Neuroptica layers.
Current layer to test is an MZI mesh with all components in bar state.
'''
import numpy as np
import scipy
import matplotlib.pyplot as plt
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
from pytictoc import TicToc

sys.path.append('../')
from convert_decomposition import strawberryfields_to_neuroptica_reck
from metrics import fidelity
sys.path.append('../../')
from OptiQuantum.modified_neuroptica.layers_new import flipped_ReckLayer
from OptiQuantum.modified_neuroptica.component_layers_new import MZIDelayLayer, PhaseShifterLayer
from OptiQuantum.modified_neuroptica.components_new import MZI_delay
from OptiQuantum.modified_strawberry.decompositions_new_only import triangular_symmetric


def main():
    timer = TicToc()

    n_Haars = 1

    n_phases = 9
    phases = np.linspace(0,0.8,n_phases)
    print(phases)

    fidels = np.zeros([3,n_phases,n_Haars])

    timer.tic()

    for exponent in range(2,5):
        N = 2**exponent
        print(N)
        for haar_num in range(n_Haars):
            
            #Load Haar-random matrix
            matrix = np.loadtxt(f'figures_set1/test_Haar_{N}x{N}.txt')

            (tlist, localv, discard) = triangular_symmetric(matrix)
            tlist = np.array(strawberryfields_to_neuroptica_reck(tlist, N))
            localv = np.log(localv)/1j

            sz = np.shape(tlist)
            phase_data = [(tlist[i,2],tlist[i,3]) for i in range(sz[0])]

            network = flipped_ReckLayer(N, phases=phase_data, include_phase_shifter_layer=True,shifter_phases=localv,phase_uncert=np.pi/32)
            mesh = network.mesh

            n_samples = 1000

            fidel_samples = np.zeros(n_samples)

            for layer in mesh.layers:
                for mzi in layer:
                    try:
                        mzi.theta0 = mzi.theta
                        mzi.phi0 = mzi.phi
                    except AttributeError:
                        pass
                    
            for i in range(n_phases):
                for sample in range(n_samples):
                    for layer_cur in mesh.layers:
                        for mzi_cur in layer_cur:
                            try:
                                mzi_cur.theta =  mzi_cur.theta0 + phases[i]
                                mzi_cur.phi = mzi_cur.phi0 + phases[i]
                                mzi_cur.randomize_errors()
                            except AttributeError:
                                pass
                                
                    fidel_samples[sample] = fidelity(mesh, matrix)
                fidels[exponent-2,i,haar_num] = np.mean(fidel_samples)
                #print(fidels[i,j])

    fidels = np.mean(fidels,2)

    cmap='gist_heat'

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
    # plt.figure(figsize=(6.95, 5.03)) # compress the graph (around) quarter in size, by cutting top half and compress horizontally
    plt.plot(phases,fidels[0],"bs-",label="N=4")
    plt.plot(phases,fidels[1],"b^-",label="N=8")
    plt.plot(phases,fidels[2],"bo-",label="N=16")
    
    ax = plt.gca()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='both', which='minor', labelsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)

    plt.xlabel('Standard Deviation of Phase (Radians)', fontsize=labels_size)
    plt.ylabel('Fidelity', fontsize=labels_size)
    ax.legend(loc='lower left')
    #cbar = plt.colorbar()
    #cbar.ax.tick_params(labelsize=tick_size)
    #cbar.set_label('Fidelity', fontsize=labels_size)
    # plt.title(f'{self.N}$\\times${self.N} {self.topology}', fontsize=labels_size)
    plt.tight_layout()
    #plt.show()

    plt.savefig(f'figures_set2/Update July 1/fidelity_vs_mean_phases_Reck_3_sizes_sd_pi_32.png')

    #Save Data
    np.savetxt(f'figures_set2/Update July 1/fidelity_vs_mean_phases_Reck_3_sizes_sd_pi_32.txt',fidels)
    #np.savetxt(f'figures_set1/fidelity_vs_mean_phases_Clements_8x8_Haar.txt',matrix)
    timer.toc()

    
if __name__ == '__main__':
    main()
