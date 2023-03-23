#! /usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
import pylab as plot
import argparse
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
parser = argparse.ArgumentParser(description='Tool to plot distribution of SN along x y and z axes')
filename="shell.out00"
parser.add_argument('-parentdir', dest='parentdir', required=False, type=str, help='input directory name')
parser.add_argument('-filename', dest='filename', required=False, type=str, help='file name')
args = parser.parse_args()

if (args.parentdir is not None): parentdir=args.parentdir
else: parentdir = './'
if (args.filename is not None): filename=args.filename

x1_arr=[]
x2_arr=[]
x3_arr=[]
if(os.path.exists(filename)):
    lines = open(filename, 'r').readlines()
    for line in lines:
        if ('xcenter_sn' in line):
            # print(line)
            xcenter_string=line
            time=float(xcenter_string.split(',')[1])
            x1=float(xcenter_string.split(',')[2])
            x2=float(xcenter_string.split(',')[3])
            x3=float(xcenter_string.split(',')[4])
            # print(x1, x2, x3)
            x1_arr.append(x1)
            x2_arr.append(x2)
            x3_arr.append(x3)
    x1_arr=np.array(x1_arr)
    x2_arr=np.array(x2_arr)
    x3_arr=np.array(x3_arr)

    n_bins=20

    fig, ax = plt.subplots(1, 3, sharey=True, tight_layout=True)
    ax[0].hist(x1_arr, bins=n_bins)
    ax[1].hist(x2_arr, bins=n_bins)
    ax[2].hist(x3_arr, bins=n_bins)

    ax[0].set_xlabel('$x$')
    ax[1].set_xlabel('$y$')
    ax[2].set_xlabel('$z$')

    fig.savefig('SN_distribution.png')


# Now bin these and plot them - use numpy hist