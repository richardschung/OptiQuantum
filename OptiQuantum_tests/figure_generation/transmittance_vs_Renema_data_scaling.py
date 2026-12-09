import numpy as np
import matplotlib.pyplot as plt
from scipy import io
from scipy.optimize import curve_fit
import sys
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter
sys.path.append('../../')
sys.path.append('../')

def main():
    full_data = io.loadmat('Results_reproduction_single_photon_fidelity.mat')
    # data = np.genfromtxt('Renema Mesh Fidelity Comparison.csv',delimiter=',',skip_header=2,)
    # reck_min = data[:,0:2]
    # reck_max = data[:,2:4]
    # reck_avg = data[:,4:6]
    # clem = data[:,6:8]
    mat_data = full_data['data']
    reck_min = np.mean(mat_data['Fidelity_Reck_min'][0][0],axis=0)
    reck_max = np.mean(mat_data['Fidelity_Reck_max'][0][0],axis=0)
    reck_avg = np.mean(mat_data['Fidelity_Reck'][0][0],axis=0)
    clem = np.mean(mat_data['Fidelity_Clements'][0][0],axis=0)
    etas = mat_data['eta_range'][0][0]

    reck_min = np.squeeze(reck_min[~np.isnan(reck_min).any()])
    reck_max = np.squeeze(reck_max[~np.isnan(reck_max).any()])
    reck_avg = np.squeeze(reck_avg[~np.isnan(reck_avg).any()])
    # reck_avg = np.squeeze(reck_avg[~np.less(reck_avg,0).any()])
    clem = np.squeeze(clem[~np.isnan(clem).any()])
    etas = np.squeeze(etas)
    
    reck_max = reck_max[::2]
    reck_min = reck_min[::2]
    reck_avg = reck_avg[::2]
    clem = clem[::2]
    etas = etas[::2]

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
    
    # popt_clem, pcov = curve_fit(func,clem[:,0],clem[:,1])
    # plt.plot(clem[:,0],clem[:,1],'bs',label="Rectangular Avg. [23]")
    # #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_clem), 'b--')
    
    # popt_reck_avg, pcov = curve_fit(func,reck_avg[:,0],reck_avg[:,1])
    # plt.plot(reck_avg[:,0],reck_avg[:,1],'k^',label="Triangular Avg. [23]")
    # #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_avg), 'k--')

    # popt_reck_max, pcov = curve_fit(func,reck_max[:,0],reck_max[:,1])
    # plt.plot(reck_max[:,0],reck_max[:,1],'gd',label="Triangular Max. [23]")
    # #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_max), 'r--')

    # popt_reck_min, pcov = curve_fit(func,reck_min[:,0],reck_min[:,1])
    # plt.plot(reck_min[:,0],reck_min[:,1],'rv',label="Triangular Min. [23]")
    # #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_min), 'g--')

    # popt_clem, pcov = curve_fit(func,etas,clem)
    plt.plot(etas,clem,'bs',label="Rectangular Avg. [23]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_clem), 'b--')
    
    # popt_reck_avg, pcov = curve_fit(func,etas,reck_avg)
    plt.plot(etas,reck_avg,'k^',label="Triangular Avg. [23]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_avg), 'k--')

    # popt_reck_max, pcov = curve_fit(func,etas,reck_max)
    plt.plot(etas,reck_max,'gd',label="Triangular Max. [23]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_max), 'r--')

    # popt_reck_min, pcov = curve_fit(func,etas,reck_min)
    plt.plot(etas,reck_min,'rv',label="Triangular Min. [23]")
    #plt.plot(np.linspace(0,1,101), func(np.linspace(0,1,101),*popt_reck_min), 'g--')
    ax=plt.gca()
    # ax.legend()
    # plt.show()
    ax_twin = ax.twiny()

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

    plt.plot(effics,np.mean(transmittances_Clem,-1).T,"b-",mfc='none',label="Test mean, Clements")
    plt.plot(effics,np.mean(combined_Reck,-1).T,"k-",mfc='none',label="Test mean, Reck")
    plt.plot(effics,transmittances_Reck.T[6],"g-",mfc='none',label="Best case, Reck")
    plt.plot(effics,transmittances_worst_Reck.T[0],"r-",mfc='none', label="Worst case, Reck")

    # ax = plt.gca()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='both', which='minor', labelsize=tick_size)
    ax.tick_params(axis='both', which='major', labelsize=tick_size)

    plt.xlabel('Unit Cell Transmission Efficiency', fontsize=labels_size)
    plt.ylabel('Transmittance to Outputs 7 and 8', fontsize=labels_size)
    # ax2 = ax.secondary_yaxis("right")
    # ax2.set_ylabel('Preimage Fidelity', fontsize=labels_size)
    # ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    # ax2.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    # ax2.tick_params(axis='both', which='minor', labelsize=tick_size)
    # ax2.tick_params(axis='both', which='major', labelsize=tick_size)
    ax_twin.set_xlim(0.8,1)

    ax.legend(ncol=2)

    plt.tight_layout()
    
    plt.show()

    # plt.savefig(f'figures_set2/Update June 9/transmittance_vs_renema_data_V2.png')

    # plt.show()
    # idx_clem = np.searchsorted(effics,clem[1:-1,0])
    # idx_reck_avg = np.searchsorted(effics,reck_avg[1:-1,0])
    # idx_reck_max = np.searchsorted(effics,reck_max[1:-1,0])
    # idx_reck_min = np.searchsorted(effics,reck_min[1:-1,0])
    # idx_clem = np.clip(idx_clem,1,len(effics)-1)
    # idx_reck_avg = np.clip(idx_reck_avg,1,len(effics)-1)
    # idx_reck_max = np.clip(idx_reck_max,1,len(effics)-1)
    # idx_reck_min = np.clip(idx_reck_min,1,len(effics)-1)
    # left_val_clem = effics[idx_clem - 1]
    # right_val_clem = effics[idx_clem]
    # left_val_reck_avg = effics[idx_reck_avg - 1]
    # right_val_reck_avg = effics[idx_reck_avg]
    # left_val_reck_max = effics[idx_reck_max - 1]
    # right_val_reck_max = effics[idx_reck_max]
    # left_val_reck_min = effics[idx_reck_min - 1]
    # right_val_reck_min = effics[idx_reck_min]
    # indices_clem = np.where(np.abs(clem[1:-1,0]-left_val_clem) < np.abs(clem[1:-1,0]-right_val_clem),idx_clem-1,idx_clem)
    # indices_reck_avg = np.where(np.abs(reck_avg[1:-1,0]-left_val_reck_avg) < np.abs(reck_avg[1:-1,0]-right_val_reck_avg),idx_reck_avg-1,idx_reck_avg)
    # indices_reck_max = np.where(np.abs(reck_max[1:-1,0]-left_val_reck_max) < np.abs(reck_max[1:-1,0]-right_val_reck_max),idx_reck_max-1,idx_reck_max)
    # indices_reck_min = np.where(np.abs(reck_min[1:-1,0]-left_val_reck_min) < np.abs(reck_min[1:-1,0]-right_val_reck_min),idx_reck_min-1,idx_reck_min)

    # # print(len(indices_clem)-len(clem[:,1]))
    # # print(len(indices_reck_avg)-len(reck_avg[:,1]))
    # # print(len(indices_reck_max)-len(reck_max[:,1]))
    # # print(len(indices_reck_min)-len(reck_min[:,1]))
    np.log(clem)
    clem_coeff = (np.log((np.mean(transmittances_Clem,-1).T)))/(np.log(clem))
    reck_avg_coeff = (np.log((np.mean(combined_Reck,-1).T)))/(np.log(reck_avg))
    reck_max_coeff = (np.log((transmittances_Reck.T[6])))/(np.log(reck_max))
    reck_min_coeff = (np.log((transmittances_worst_Reck.T[0])))/(np.log(reck_min))

    plt.plot(effics,clem_coeff)
    plt.plot(effics,reck_avg_coeff)
    plt.plot(effics,reck_min_coeff)
    plt.plot(effics,reck_max_coeff)
    # plt.plot(effics[indices_reck_avg],np.log((np.mean(combined_Reck,-1).T)[indices_reck_avg]))
    print((np.log((np.mean(combined_Reck,-1).T)))[-1])
    print(np.log(reck_avg[-1]))
    # plt.plot(reck_avg[:,0],np.log(reck_avg[:,1]))
    plt.show()

def func(x, k, p):
    return (np.expm1(k*x**p)) / (np.expm1(k))

if __name__ == '__main__':
    main()