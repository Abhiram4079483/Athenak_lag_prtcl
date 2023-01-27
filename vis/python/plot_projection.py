#!/usr/bin/env python

import os, sys
import numpy as np
import h5py
import bin_convert

import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.patheffects as path_effects
from matplotlib import rcParams

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as clrs
import pylab as plot
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1 import make_axes_locatable

import astropy.constants as const

import cmasher as cmr
# Access colormap through CMasher
cmap_dens = cmr.heat_r                   
cmap_eint = cmr.gothic  
cmap_sb_cold = cmr.arctic_r
cmap_sb_hot = cmr.ember

# plt.style.use('dark_background')
#from mpi4py import MPI

# Command line arguments
##########################################################################################################


params = {'legend.fontsize':14,
          'legend.handlelength': 1.0}
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.major.size'] = 9
plt.rcParams['xtick.minor.size'] = 8
plt.rcParams['ytick.major.size'] = 9
plt.rcParams['ytick.minor.size'] = 7
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plot.rcParams.update(params)

plt.rc('text', usetex=True)


# import bin_convert
# bindir = "/scratch/gpfs/rm3395/sn_ti_build/rundir2/data2/bin/"
# binary_fname = bindir+"Ti.hydro_w.00000.bin"
# athdf_fname = binary_fname.replace(".bin", ".athdf")
# xdmf_fname = athdf_fname + ".xdmf"
# filedata = bin_convert.read_binary(binary_fname)
# bin_convert.write_athdf(athdf_fname, filedata)
# bin_convert.write_xdmf_for(xdmf_fname, os.path.basename(athdf_fname), filedata)


#units - from sn_ti.athinput
# length_cgs  = 9.257032742886973e+20 # 0.3 kpc
# length_cgs  = 3.0856775809623245e+21 # kpc
length_cgs  = 1.2342710323849298e+22 # 4 kpc
# length_cgs  = 6.171355162982735e+22 # 20 kpc
# mass_cgs    = 8.1997697938328755e+37  # number density 0.1 cm^-3 when box size is 0.3 kpc
# mass_cgs    = 3.036951775493658e+39  # number density 0.1 cm^-3 when box size is 1 kpc
mass_cgs    = 1.943649136315941e+41  # number density 0.1 cm^-3 when box size is 4 kpc
# mass_cgs    = 2.429561420394926e+43  # number density 0.1 cm^-3 when box size is 20 kpc
time_cgs    = 3.15576e+15            # 100 Myr
vel_cgs=length_cgs/time_cgs
mu          = 0.6000317              # mean molecular weight
gamma       = 1.66666666667   # gamma = C_p/C_v
k_B=const.k_B.cgs.value
m_p=const.m_p.cgs.value



run_label=('test run')
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_n0.32-T1e7-H100.0C/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_n0.02-T3e6-H1.8C/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_single_sn_n0.02_T1e7_nocool/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_single_sn_n0.02_T1e7/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_single_sn_n0.02_T1e7_rk4_nocool/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_single_sn_n0.02_T1e7_rk2_plm/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_single_sn_n0.02_T1e7_rk4_nocool/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_single_sn_n0.02_T1e7_rk4/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build4/rundir/data_test_single_sn_n0.02_T1e7_nocool/bin/")
parentdir=("/scratch/gpfs/rm3395/sn_ti_build4/rundir/data_n0.02_T1e7_H1.8C/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build4/rundir/data_n0.32_T1e7_nocool/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_no_sn_n0.02_T1e7/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test_no_sn_n0.02_T1e7_nocool/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test10_sn_n0.02_T1e7_nocool_momcorr/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test10_sn_n0.02_T1e7_momcorr/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_n0.02-T3e6-H1.8C-nocool/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test2/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build2/rundir/data_test-rk2/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build_della_gpu/rundir/data3/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build_della_gpu/rundir/data4_hc10/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build_della_gpu/rundir/data_n0.002-T3e6/bin/")

# parentdir=("/scratch/gpfs/rm3395/sn_ti_build_della_gpu/rundir/256_n0.02-T1e7/bin/")
# parentdir=("/scratch/gpfs/rm3395/sn_ti_build/256_rundir/data/bin/")
#prefix_part='Turb_hdf5_part_'
prefix='SN_Ti.hydro_w.'
bin_suffix='.bin'
hdf_suffix='.athdf'
xdmf_suffix = '.athdf.xdmf'

splitfilenum=8
markersize=2.

colors=((230, 25, 75) , (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (183, 58, 12), (240, 50, 230), (250, 190, 190), (6, 71, 24))
colors=np.array(colors)/255.

for filenumber in range(0,1001):
    fig,ax=plt.subplots()
    fig.set_size_inches(9.,9.)
    bin_filename=parentdir+prefix+str(filenumber).rjust(5, '0')+bin_suffix
    hdf_filename=parentdir+prefix+str(filenumber).rjust(5, '0')+hdf_suffix
    xdmf_filename=parentdir+prefix+str(filenumber).rjust(5, '0')+xdmf_suffix
    # scan data from hdf5 file or create it if it doesn't exist yet
    if(os.path.exists(hdf_filename)):
        f_hdf5=h5py.File(hdf_filename, 'r')
    elif(os.path.exists(bin_filename)):
        filedata = bin_convert.read_binary(bin_filename)
        bin_convert.write_athdf(hdf_filename, filedata)
        bin_convert.write_athdf(hdf_filename, filedata)
        bin_convert.write_xdmf_for(xdmf_filename, os.path.basename(hdf_filename), filedata)
        f_hdf5=h5py.File(hdf_filename, 'r')
    else:
        print("Neither binary nor hdf5 file exists. Exiting.")
        os._exit(0)
    # All data is stored in uov
    uov=np.array(f_hdf5['uov'])
    dens=uov[0]
    nrho=dens/np.mean(dens)
    velx1=uov[1]
    velx2=uov[2]
    velx3=uov[3]
    eint=uov[4]

    etot=eint+dens*(velx1**2+velx2**2+velx3**2)
    print("etot ", np.sum(etot)/np.size(etot))

    temp = (gamma-1)*eint*mu*m_p*vel_cgs**2/(dens*k_B)

    print(filenumber)
    print("max speed",np.max(np.sqrt(velx1**2+velx2**2+velx3**2)))
    print("max eint",np.max(eint))
    print("tot mass",np.sum(dens)/dens.size)
    f_hdf5.close()

    dens_xproj_dset=np.average(dens, axis=(0,3))
    eint_xproj_dset=np.average(eint, axis=(0,3))
    temp_xproj_dset=np.average(temp, axis=(0,3))
    velx1_xproj_dset=np.average(velx1, axis=(0,3))
    velx2_xproj_dset=np.average(velx2, axis=(0,3))
    velx3_xproj_dset=np.average(velx3, axis=(0,3))

    dens_xslice_dset =dens[3,:,:,15]  
    eint_xslice_dset =eint[3,:,:,15]  
    temp_xslice_dset =temp[3,:,:,15]  
    velx1_xslice_dset=velx1[3,:,:,15] 
    velx2_xslice_dset=velx2[3,:,:,15] 
    velx3_xslice_dset=velx3[3,:,:,15] 

    print("proj density average", np.average(dens_xproj_dset))


    ny=dens_xproj_dset.shape[1]
    nz=dens_xproj_dset.shape[0]
    y=np.linspace(-0.5, 0.5, ny)
    z=np.linspace(-0.5, 0.5, nz)

    yv, zv = np.meshgrid(y , z)

    #First plot projected datasets
    #p1=ax[0].pcolormesh(yv, zv, s_proj_dset, cmap=cmap_dens, vmin=-4.0, vmax=4.0)#+', $t=$'+time_string)
    #log10 density
    # plot_legend = ax.pcolormesh(yv, zv, dens_xproj_dset-np.average(dens_xproj_dset), vmin=-1e-1, vmax=1e-1, cmap=cmr.iceburn)#+', $t=$'+time_string)
    # plot_legend = ax.pcolormesh(yv, zv, dens_xslice_dset-np.average(dens_xslice_dset), vmin=-5e-1, vmax=5e-1, cmap=cmr.iceburn)#+', $t=$'+time_string)
    # print('min logT = ',np.min(np.log10(temp_xslice_dset)),'max logT = ',np.max(np.log10(temp_xslice_dset)))
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(temp_xslice_dset), vmin=6.0, vmax=7.0, cmap=cmr.gothic)#+', $t=$'+time_string)
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(dens_xslice_dset), cmap=cmr.gothic)#+', $t=$'+time_string)
    plot_legend = ax.pcolormesh(yv, zv, np.log10(dens_xproj_dset/np.average(dens_xproj_dset)), cmap=cmr.iceburn)#, vmin=-1e-5, vmax=1e-5)#+', $t=$'+time_string)
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(temp_xslice_dset), cmap=cmr.gothic)#+', $t=$'+time_string)
    yq_step=int(ny/64)
    zq_step=int(nz/64)
    #plot velocities
    # ax.quiver(yv[0:ny:yq_step,0:nz:zq_step],zv[0:ny:yq_step,0:nz:zq_step],velx2_xslice_dset[0:ny:yq_step,0:nz:zq_step],velx3_xslice_dset[0:ny:yq_step,0:nz:zq_step], color='darkcyan')
    ax.quiver(yv[0:ny:yq_step,0:nz:zq_step],zv[0:ny:yq_step,0:nz:zq_step],velx2_xproj_dset[0:ny:yq_step,0:nz:zq_step],velx3_xproj_dset[0:ny:yq_step,0:nz:zq_step], color='darkcyan')
    ax.set_xlim(-0.5,0.5), ax.set_ylim(-0.5,0.5)
    ax.set_aspect('equal')
    # ax.set_title('test run, $t = '+str(filenumber*10)+'~\mathrm{Myr}$',fontsize=18, x=0.5, y=0.9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', boxstyle='round', alpha=0.8), zorder=4, color='black',pad=10.)
    ax.set_title('test run, $n_{\mathrm{cycle}} = $'+str(filenumber),fontsize=18, x=0.5, y=0.9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', boxstyle='round', alpha=0.8), zorder=4, color='black',pad=10.)
    ax.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False,labelbottom=False, labelleft=False)
    cbar=fig.colorbar(plot_legend, ax=ax, pad=0.1, aspect=15., orientation='horizontal', fraction=0.05)
    cbar.ax.tick_params(axis='x', direction='out', labelsize=16)
    # cbar.set_label(r'$\log(T_x(y,z))$', fontsize=16)
    # cbar.set_label(r'$\rho_x(y,z)$', fontsize=16)
    cbar.set_label(r'$\log(\rho_x(y,z))$', fontsize=16)
    ax.set_xlabel('$y$', fontsize=18)
    ax.set_ylabel('$z$', fontsize=18)
        #ax[i,0].set_ylabel('$y$', fontsize=18)

    fig_filename='SN_ti_dens'+str(filenumber).rjust(4, '0')+'_xproj_plot.png'
    # fig.savefig(parentdir+'movie_dir/'+fig_filename, dpi=100, pad_inches=0.09, bbox_inches='tight')
    # fig_filename='SN_ti_'+str(filenumber).rjust(4, '0')+'_xslice_plot.png'
    # fig_filename='SN_ti_dens'+str(filenumber).rjust(4, '0')+'_xslice_plot.png'
    # fig_filename='SN_ti_temp'+str(filenumber).rjust(4, '0')+'_xslice_plot.png'
    fig.savefig(parentdir+'movie_dir/'+fig_filename, dpi=100, pad_inches=0.09, bbox_inches='tight')
    # fig.savefig(parentdir+'movie_dir/'+'dark_'+fig_filename, dpi=350, pad_inches=0.09, bbox_inches='tight')
    fig.clf()
    plt.close('all')
