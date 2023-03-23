#!/usr/bin/env python

import os, sys
import numpy as np
import h5py
import bin_convert
import argparse

prefix='SN_Ti.hydro_w.'
bin_suffix='.bin'
hdf_suffix='.athdf'
xdmf_suffix = '.athdf.xdmf'



parentdir=("")

parser = argparse.ArgumentParser(description='Tool to convert binary output files into hdf5')
parser.add_argument('-parentdir', dest='parentdir', required=True, type=str, help='input directory name')
parser.add_argument('-fstart', dest='fstart', required=True, type=int, help='starting file number')
parser.add_argument('-fend', dest='fend', required=True, type=int, help='ending file number')

args = parser.parse_args()

if (args.parentdir is not None): parentdir=args.parentdir

if (args.fstart is not None): fstart=args.fstart
else: fstart=0

if (args.fend is not None): fend=args.fend
else: fend=1


for filenumber in range(fstart,fend):
    print("filenumber = ",filenumber)
    bin_filename=parentdir+prefix+str(filenumber).rjust(5, '0')+bin_suffix
    hdf_filename=parentdir+prefix+str(filenumber).rjust(5, '0')+hdf_suffix
    xdmf_filename=parentdir+prefix+str(filenumber).rjust(5, '0')+xdmf_suffix
    # scan data from hdf5 file or create it if it doesn't exist yet
    if(os.path.exists(hdf_filename)):
        continue
    elif(os.path.exists(bin_filename)):
        filedata = bin_convert.read_binary(bin_filename)
        bin_convert.write_athdf(hdf_filename, filedata)
        bin_convert.write_athdf(hdf_filename, filedata)
        bin_convert.write_xdmf_for(xdmf_filename, os.path.basename(hdf_filename), filedata)
    else:
        print("Neither binary nor hdf5 file exists. Exiting.")
        os._exit(0)