#!/usr/bin/env python

import os, sys
import numpy as np
import h5py
import bin_convert
import argparse

import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.patheffects as path_effects
from matplotlib import rcParams

import matplotlib as mpl
mpl.use('Agg')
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
kpc = 3.0856775809623245e+21 # in cm
m0    = 3.036951775493658e+39  # number density 0.1 cm^-3 when box size is 1 kpc
time_cgs    = 3.15576e+15            # 100 Myr
# vel_cgs=length_cgs/time_cgs
mu          = 0.6000317              # mean molecular weight
gamma       = 1.66666666667   # gamma = C_p/C_v
k_B=const.k_B.cgs.value
m_p=const.m_p.cgs.value



run_label=('test run')
prefix='SN_Ti.hydro_w.'
bin_suffix='.bin'
hdf_suffix='.athdf'
xdmf_suffix = '.athdf.xdmf'

splitfilenum=8
markersize=2.

colors=((230, 25, 75) , (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (183, 58, 12), (240, 50, 230), (250, 190, 190), (6, 71, 24))
colors=np.array(colors)/255.


parser = argparse.ArgumentParser(description='Tool to convert binary output files into hdf5')
parser.add_argument('-parentdir', dest='parentdir', required=True, type=str, help='input directory name')
parser.add_argument('-fstart', dest='fstart', required=True, type=int, help='starting file number')
parser.add_argument('-fend', dest='fend', required=True, type=int, help='ending file number')
parser.add_argument('-fstep', dest='fstep', required=False, type=int, help='steps between consecutive file numbers')
parser.add_argument('-L0', dest='L0', required=True, type=float, help='size of box in kpc')
parser.add_argument('-n0', dest='n0', required=True, type=float, help='number density in units of 0.01/cc')


args = parser.parse_args()

if (args.parentdir is not None): parentdir=args.parentdir

if (args.fstart is not None): fstart=args.fstart
else: fstart=0

if (args.fend is not None): fend=args.fend
else: fend=1

if (args.fstep is not None): fstep=args.fstep
else: fstep=1

if (args.L0 is not None): 
    length_cgs=args.L0*kpc
    mass_cgs = m0*(args.L0)**3
    vel_cgs=length_cgs/time_cgs

if (args.n0 is not None): 
    n0=args.n0



for filenumber in range(fstart, fend+1, fstep):
    fig,ax=plt.subplots(ncols=3, gridspec_kw = {'wspace':0.05, 'hspace':0.02})
    fig.set_size_inches(18.,9.)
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
    block_loc=np.array(f_hdf5['LogicalLocations'])

    # Reshaping the array - for 256^3, with 256 X 64 X 64 blocks
    # size=np.max(np.shape(uov[0])) # This may not hold for all datasets
    no_var = np.shape(uov)[0]

    # No of cells for block - valid only for uniform grid
    ncells_bx1 = np.shape(uov[0])[3]
    ncells_bx2 = np.shape(uov[0])[2]
    ncells_bx3 = np.shape(uov[0])[1]

    nblocks=np.shape(block_loc)[0]
    nbx1=np.max(block_loc[:,0]+1)
    nbx2=np.max(block_loc[:,1]+1)
    nbx3=np.max(block_loc[:,2]+1)

    size_x1 = ncells_bx1*nbx1
    size_x2 = ncells_bx2*nbx2
    size_x3 = ncells_bx3*nbx3

    uov_reshaped = np.ones(((no_var,size_x3,size_x2,size_x1)))


    for i in range(nblocks):
        i1=block_loc[i,0]
        i2=block_loc[i,1]
        i3=block_loc[i,2]
        # print(i,i1,i2,i3)
        # print(i,i1*ncells_bx1,i2*ncells_bx2,i3*ncells_bx3)
        # print(i,(i1+1)*ncells_bx1,(i2+1)*ncells_bx2,(i3+1)*ncells_bx3)
        uov_reshaped[:,i3*ncells_bx3:(i3+1)*ncells_bx3,i2*ncells_bx2:(i2+1)*ncells_bx2,i1*ncells_bx1:(i1+1)*ncells_bx1] = uov[:,i,:,:,:]

    dens=uov_reshaped[0]
    nrho=dens/np.mean(dens)
    velx1=uov_reshaped[1]
    velx2=uov_reshaped[2]
    velx3=uov_reshaped[3]
    eint=uov_reshaped[4]

    etot=eint+dens*(velx1**2+velx2**2+velx3**2)
    print("etot ", np.sum(etot)/np.size(etot))

    temp = (gamma-1)*eint*mu*m_p*vel_cgs**2/(dens*k_B)

    print(filenumber)
    print("max speed",np.max(np.sqrt(velx1**2+velx2**2+velx3**2)))
    print("max eint",np.max(eint))
    print("tot mass",np.sum(dens)/dens.size)
    print("max and min log_temp", np.max(np.log10(temp)), np.min(np.log10(temp)))
    f_hdf5.close()

    dens_xproj_dset=np.average(dens, axis=(2))
    eint_xproj_dset=np.average(eint, axis=(2))
    temp_xproj_dset=np.average(temp, axis=(2))
    dens_wt_temp_proj=np.average(temp*dens, axis=(2))/dens_xproj_dset
    velx1_xproj_dset=np.average(velx1, axis=(2))
    velx2_xproj_dset=np.average(velx2, axis=(2))
    velx3_xproj_dset=np.average(velx3, axis=(2))

    #Reshaping the dataset


    dens_xslice_dset =dens[:,:, size_x1//2] 
    dens_slice_prof_z = np.outer(np.average(dens_xslice_dset,axis=1), np.ones(dens_xslice_dset.shape[1])) 
    eint_xslice_dset =eint[:,:, size_x1//2]  
    temp_xslice_dset =temp[:,:, size_x1//2]  
    velx1_xslice_dset=velx1[:,:, size_x1//2] 
    velx2_xslice_dset=velx2[:,:, size_x1//2] 
    velx3_xslice_dset=velx3[:,:, size_x1//2] 

    print("proj density average", np.average(dens_xproj_dset))


    ny=dens_xproj_dset.shape[1]
    nz=dens_xproj_dset.shape[0]
    y=np.linspace(-0.5, 0.5, ny)
    z=np.linspace(-0.75, 0.75, nz)

    yv, zv = np.meshgrid(y , z)

    #First plot projected datasets
    #p1=ax[0].pcolormesh(yv, zv, s_proj_dset, cmap=cmap_dens, vmin=-4.0, vmax=4.0)#+', $t=$'+time_string)
    #log10 density
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(dens_xslice_dset), cmap=cmr.heat_r)#, vmin=np.log10(0.187), vmax=np.log10(0.194))#+', $t=$'+time_string)
    # p0 = ax[0].pcolormesh(yv, zv, np.log10(dens_xproj_dset), cmap=cmr.heat_r, vmin=-1.3+np.log10(n0), vmax=0.0+np.log10(n0))#+', $t=$'+time_string)
    p0 = ax[0].pcolormesh(yv, zv, np.log10(dens_xproj_dset), cmap=cmr.heat_r)#+', $t=$'+time_string)
    # p0 = ax[0].pcolormesh(yv, zv, np.log10(dens_xproj_dset), cmap=cmr.heat_r, vmin=-1.0, vmax=0.)#+', $t=$'+time_string)
    #plot projected velocities
    yq_step=ny//64
    zq_step=nz//96
    # ax[0].quiver(yv[0:ny:yq_step,0:nz:zq_step],zv[0:ny:yq_step,0:nz:zq_step],velx2_xproj_dset[0:ny:yq_step,0:nz:zq_step],velx3_xproj_dset[0:ny:yq_step,0:nz:zq_step], color='darkcyan')
    # p1 = ax[1].pcolormesh(yv, zv, np.log10(temp_xproj_dset), cmap=cmr.gothic, vmin=4.0, vmax=9.0)#+', $t=$'+time_string)
    p1 = ax[1].pcolormesh(yv, zv, np.log10(dens_wt_temp_proj), cmap=cmr.gothic, vmin=4.0, vmax=8.0)#+', $t=$'+time_string)
    p2 = ax[2].pcolormesh(yv, zv, np.log10(dens_xslice_dset/dens_slice_prof_z), vmin=-0.5, vmax=0.5, cmap=cmr.iceburn_r)#+', $t=$'+time_string)
    #plot slice velocities
    ax[1].quiver(yv[0:nz:zq_step,0:ny:yq_step],zv[0:nz:zq_step,0:ny:yq_step],velx2_xslice_dset[0:nz:zq_step,0:ny:yq_step],velx3_xslice_dset[0:nz:zq_step,0:ny:yq_step], color='darkcyan')
    # print('min logT = ',np.min(np.log10(temp_xslice_dset)),'max logT = ',np.max(np.log10(temp_xslice_dset)))
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(temp_xslice_dset), vmin=6.0, vmax=7.0, cmap=cmr.gothic)#+', $t=$'+time_string)
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(dens_xslice_dset), cmap=cmr.gothic)#+', $t=$'+time_string)
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(dens_xproj_dset/np.average(dens_xproj_dset)), cmap=cmr.iceburn)#, vmin=-1e-5, vmax=1e-5)#+', $t=$'+time_string)
    # plot_legend = ax.pcolormesh(yv, zv, np.log10(temp_xslice_dset), cmap=cmr.gothic)#+', $t=$'+time_string)
    # ax.quiver(yv[0:ny:yq_step,0:nz:zq_step],zv[0:ny:yq_step,0:nz:zq_step],velx2_xslice_dset[0:ny:yq_step,0:nz:zq_step],velx3_xslice_dset[0:ny:yq_step,0:nz:zq_step], color='darkcyan')
    ax[0].set_xlim(-0.5,0.5), ax[0].set_ylim(-0.75,0.75)
    ax[0].set_aspect('equal')
    ax[0].set_title('test run, $t = '+str(filenumber)+'~\mathrm{Myr}$',fontsize=18, x=0.5, y=0.9, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', boxstyle='round', alpha=0.8), zorder=4, color='black',pad=10.)
    ax[0].tick_params(axis='both', which='both', direction='in', bottom=True, top=True, left=True, right=True,labelbottom=False, labelleft=True)
    cbar0=fig.colorbar(p0, ax=ax[0], pad=0.1, aspect=15., orientation='horizontal', fraction=0.05)
    cbar0.ax.tick_params(axis='x', direction='out', labelsize=16)
    cbar0.set_label(r'$\log(\rho_x(y,z))$', fontsize=16)
    ax[0].set_xlabel('$y$', fontsize=18)
    ax[0].set_ylabel('$z$', fontsize=18)
    cbar1=fig.colorbar(p1, ax=ax[1], pad=0.1, aspect=15., orientation='horizontal', fraction=0.05)
    cbar1.ax.tick_params(axis='x', direction='out', labelsize=16)
    cbar1.set_label(r'$\log(T_x(y,z))$', fontsize=16)
    ax[1].set_xlim(-0.5,0.5), ax[1].set_ylim(-0.75,0.75)
    ax[1].set_xlabel('$y$', fontsize=18)
    ax[1].tick_params(axis='both', which='both', direction='in',  bottom=True, top=True, left=True, right=True,labelbottom=False, labelleft=False)
    ax[1].set_aspect('equal')
    cbar2=fig.colorbar(p2, ax=ax[2], pad=0.1, aspect=15., orientation='horizontal', fraction=0.05)
    cbar2.ax.tick_params(axis='x', direction='out', labelsize=16)
    cbar2.set_label(r'$\log(\rho_{x=0}(y,z))$', fontsize=16)
    ax[2].set_xlim(-0.5,0.5), ax[2].set_ylim(-0.75,0.75)
    ax[2].set_ylabel('$z$', fontsize=18)
    ax[2].tick_params(axis='both', which='both', direction='in', bottom=True, top=True, left=True, right=True,labelbottom=False, labelleft=False, labelright=True)
    ax[2].set_aspect('equal')
        #ax[i,0].set_ylabel('$y$', fontsize=18)

    # fig_filename='SN_ti_dens'+str(filenumber).rjust(4, '0')+'_xproj_plot.png'
    # fig.savefig(parentdir+'movie_dir/'+fig_filename, dpi=100, pad_inches=0.09, bbox_inches='tight')
    # fig_filename='SN_ti_'+str(filenumber).rjust(4, '0')+'_xslice_plot.png'
    # fig_filename='SN_ti_dens'+str(filenumber).rjust(4, '0')+'_xslice_plot.png'
    # fig_filename='SN_ti_temp'+str(filenumber).rjust(4, '0')+'_xslice_plot.png'
    fig_filename='SN_ti_'+str(filenumber).rjust(4, '0')+'_xproj_plot.png'
    fig.savefig(parentdir+'movie_dir/'+fig_filename, dpi=150, pad_inches=0.09, bbox_inches='tight')
    # fig.savefig(parentdir+'movie_dir/'+'dark_'+fig_filename, dpi=350, pad_inches=0.09, bbox_inches='tight')
    fig.clf()
    plt.close('all')
