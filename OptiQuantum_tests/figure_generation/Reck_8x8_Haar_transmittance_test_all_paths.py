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

sys.path.append('../../')
from neuroptica.layers_new import flipped_ReckLayer
from neuroptica.component_layers_new import MZIDelayLayer, PhaseShifterLayer
from neuroptica.components_new import MZI_delay

sys.path.append('../')
from convert_decomposition import strawberryfields_to_neuroptica_reck
from metrics import fidelity, visibility, transmittance
from modified_strawberry.decompositions_new_only import triangular_symmetric

def main():
    timer = TicToc()

    #Mesh size
    N = 8

    n_Haars = 1

    # max_dB = 0.5
    # step_size_dB = 0.05
    # n_dB = int(max_dB/step_size_dB) + 1
    # losses_dB = np.linspace(0,max_dB,n_dB)

    data = np.genfromtxt('Renema Mesh Fidelity Comparison.csv',delimiter=',',skip_header=2,)
    reck_min = data[:,0:2]
    reck_max = data[:,2:4]
    reck_avg = data[:,4:6]
    
    reck_min = reck_min[~np.isnan(reck_min).any(axis=1)]
    reck_max = reck_max[~np.isnan(reck_max).any(axis=1)]
    reck_avg = reck_avg[~np.isnan(reck_avg).any(axis=1)]
    reck_avg = reck_avg[~np.less(reck_avg,0).any(axis=1)]

    effics_min = reck_min[:,0]
    effics_max = reck_max[:,0]
    effics_avg = reck_avg[:,0]

    n_dB_min = len(effics_min)
    n_dB_max = len(effics_max)
    n_dB_avg = len(effics_avg)

    losses_dB_min = -10*np.log10(effics_min)
    losses_dB_max = -10*np.log10(effics_max)
    losses_dB_avg = -10*np.log10(effics_avg)

    transmittances_min = np.zeros([n_dB_min,N-1])
    transmittances_max = np.zeros([n_dB_max,N-1])
    transmittances_avg = np.zeros([n_dB_avg,N-1])
    
    timer.tic()

    for reck_type in ["min","max","avg, min","avg, max"]:
        if reck_type == "min":
            n_dB = n_dB_min
            losses_dB = losses_dB_min
            transmittances = transmittances_min
            out1 = 0
            out2 = 1
            filename = f'figures_set2/Update June 9/transmittance_7_8_vs_mean_loss_Reck_1000samples_1Haar_loss_diff_002_full_domain_effic_min.txt'
        if reck_type == "max":
            n_dB = n_dB_max
            losses_dB = losses_dB_max
            transmittances = transmittances_max
            out1 = N-2
            out2 = N-1
            filename = f'figures_set2/Update June 9/transmittance_1_2_vs_mean_loss_Reck_1000samples_1Haar_loss_diff_002_full_domain_effic_max.txt'
        if reck_type == "avg, max":
            n_dB = n_dB_avg
            losses_dB = losses_dB_avg
            transmittances = transmittances_avg
            out1 = N-2
            out2 = N-1
            filename = f'figures_set2/Update June 9/transmittance_1_2_vs_mean_loss_Reck_1000samples_1Haar_loss_diff_002_full_domain_effic_avg.txt'
        if reck_type == "avg, min":
            n_dB = n_dB_avg
            losses_dB = losses_dB_avg
            transmittances = transmittances_avg
            out1 = 0
            out2 = 1
            filename = f'figures_set2/Update June 9/transmittance_7_8_vs_mean_loss_Reck_1000samples_1Haar_loss_diff_002_full_domain_effic_avg.txt'
        #Make Haar-random matrix
        #matrix = scipy.stats.ortho_group.rvs(N)

        #Load Haar random matrix
        matrix = np.loadtxt(f'figures_set1/test_Haar_8x8.txt')

        (tlist, localv, discard) = triangular_symmetric(matrix)
        tlist = strawberryfields_to_neuroptica_reck(tlist, N)
        tlist = np.array(tlist)
        localv = np.log(localv)/1j

        sz = np.shape(tlist)
        phase_data = [(tlist[i,2],tlist[i,3]) for i in range(sz[0])]

        network = flipped_ReckLayer(N, phases=phase_data, include_phase_shifter_layer=True,shifter_phases=localv,loss_diff=0.02)
        mesh = network.mesh

        n_samples = 1000

        transmittance_samples = np.zeros([n_samples,N-1])
                
        for i in range(n_dB):
            print(i)
            if losses_dB[i] == -np.inf:
                transmittance_samples[:,N-2-n] = 0
            else:
                for sample in range(n_samples):
                    for layer_cur in mesh.layers:
                        for mzi_cur in layer_cur:
                            if isinstance(mzi_cur,MZI_delay):
                                mzi_cur.loss_dB = losses_dB[i]
                                mzi_cur.randomize_errors()
                                if mzi_cur.loss_dB_cur < 0:
                                    mzi_cur.loss_dB_cur = 0
                                    print("gain detected")
                    for n in reversed(range(N-1)):
                        transmittance_samples[sample,N-2-n] = transmittance(mesh, n, n+1, out1, out2)
            transmittances[i,:] = np.mean(transmittance_samples,0)
            #print(fidels[i,j])
        #Save data
        np.savetxt(filename,transmittances)

    timer.toc()

    
if __name__ == '__main__':
    main()
