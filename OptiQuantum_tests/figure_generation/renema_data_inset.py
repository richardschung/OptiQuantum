import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
sys.path.append('../../')
sys.path.append('../')

def main():
    n_dB = 51
    effics = np.linspace(0,1,n_dB)
    unnormed_worst_transmittances_Reck = np.loadtxt(f'figures_set1/Update April 1/transmittance_1_2_vs_mean_loss_Reck_1000samples_1Haar_loss_diff_002_full_domain.txt')
    norms_worst_Reck = np.loadtxt(f'figures_set1/transmittance_1_2_no_err_Reck_1Haar_new_loss.txt')
    transmittances_worst_Reck = unnormed_worst_transmittances_Reck/norms_worst_Reck
    unnormed_transmittances_Reck = np.loadtxt(f'figures_set1/Update April 1/transmittance_7_8_vs_mean_loss_Reck_1000samples_1Haar_loss_diff_002_full_domain.txt')
    norms_Reck = np.loadtxt(f'figures_set1/transmittance_7_8_no_err_Reck_1Haar_new_loss.txt')
    transmittances_Reck = unnormed_transmittances_Reck/norms_Reck
    unnormed_transmittances_Clem = np.loadtxt(f'figures_set1/Update April 1/transmittance_1_2_vs_mean_loss_Clements_1000_samples_1Haar_loss_diff_002_full_domain.txt')
    norms_Clem = np.loadtxt(f'figures_set1/transmittance_1_2_no_err_Clements_1Haar_new_loss.txt')
    transmittances_Clem = unnormed_transmittances_Clem/norms_Clem

    combined_Reck = np.append(transmittances_Reck,transmittances_worst_Reck,1)

    start = 0.5
    space = 1/(n_dB-1)
    ind_st = int(start/space)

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


    plt.plot(effics[ind_st:],np.mean(transmittances_Clem,-1).T[ind_st:],"bs-",mfc='none',label="Test mean, Clements")
    plt.plot(effics[ind_st:],np.mean(combined_Reck,-1).T[ind_st:],"k^-",mfc='none',label="Test mean, Reck")
    plt.plot(effics[ind_st:],transmittances_Reck.T[6,ind_st:],"gd-",mfc='none',label="Best case, Reck")
    plt.plot(effics[ind_st:],transmittances_worst_Reck.T[0,ind_st:],"rv-",mfc='none', label="Worst case, Reck")

    ax = plt.gca()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax.tick_params(axis='both', which='major', labelsize=tick_size)
    
#    plt.xlabel('Unit Cell Transmission Efficiency)', fontsize=labels_size)
#    plt.ylabel('Transmittance to Outputs 1 and 2', fontsize=labels_size)

    #plt.show()

    plt.savefig(f'figures_set1/Update April 1/transmittance_vs_renema_data_inset.png',transparent=True)

if __name__ == '__main__':
    main()