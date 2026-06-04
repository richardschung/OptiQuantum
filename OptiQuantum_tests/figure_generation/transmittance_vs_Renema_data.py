import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
sys.path.append('../../')
sys.path.append('../')

def main():
    data = np.genfromtxt('Renema Mesh Fidelity Comparison.csv',delimiter=',',skip_header=2,)
    reck_min = data[:,0:2]
    reck_max = data[:,2:4]
    reck_avg = data[:,4:6]
    clem = data[:,6:8]
    
    reck_min = reck_min[~np.isnan(reck_min).any(axis=1)]
    reck_max = reck_max[~np.isnan(reck_max).any(axis=1)]
    reck_avg = reck_avg[~np.isnan(reck_avg).any(axis=1)]
    reck_avg = reck_avg[~np.less(reck_avg,0).any(axis=1)]
    clem = clem[~np.isnan(clem).any(axis=1)]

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
    plt.figure(figsize=(6.95, 5.03)) # compress the graph (around) quarter in size, by cutting top half and compress horizontally
    
    popt_clem, pcov = curve_fit(func,clem[:,0],clem[:,1])
    plt.plot(clem[:,0],clem[:,1],'bs',label="Rectangular Avg. [4]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_clem), 'b--')
    
    popt_reck_avg, pcov = curve_fit(func,reck_avg[:,0],reck_avg[:,1])
    plt.plot(reck_avg[:,0],reck_avg[:,1],'k^',label="Triangular Avg. [4]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_avg), 'k--')

    popt_reck_max, pcov = curve_fit(func,reck_max[:,0],reck_max[:,1])
    plt.plot(reck_max[:,0],reck_max[:,1],'gd',label="Triangular Max. [4]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_max), 'r--')

    popt_reck_min, pcov = curve_fit(func,reck_min[:,0],reck_min[:,1])
    plt.plot(reck_min[:,0],reck_min[:,1],'rv',label="Triangular Min. [4]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_min), 'g--')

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

    plt.plot(effics,np.mean(transmittances_Clem,-1).T,"bs-",mfc='none',label="Test mean, Clements")
    plt.plot(effics,np.mean(combined_Reck,-1).T,"k^-",mfc='none',label="Test mean, Reck")
    plt.plot(effics,transmittances_Reck.T[6],"gd-",mfc='none',label="Best case, Reck")
    plt.plot(effics,transmittances_worst_Reck.T[0],"rv-",mfc='none', label="Worst case, Reck")

    ax = plt.gca()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax.tick_params(axis='both', which='major', labelsize=tick_size)

    plt.xlabel('Unit Cell Transmission Efficiency)', fontsize=labels_size)
    plt.ylabel('Transmittance to Outputs 1 and 2', fontsize=labels_size)
    ax2 = ax.twinx()
    ax2.set_ylabel('Preimage Fidelity', fontsize=labels_size)
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax2.tick_params(axis='both', which='major', labelsize=tick_size)

    ax.legend(ncol=2)

    plt.tight_layout()
    
    #plt.show()

    plt.savefig(f'figures_set1/Update April 1/transmittance_vs_renema_data.png')


def func(x, k, p):
    return (np.expm1(k*x**p)) / (np.expm1(k))

if __name__ == '__main__':
    main()