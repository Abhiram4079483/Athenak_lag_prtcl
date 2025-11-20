import numpy as np
import vtk
import sys
import os

ifname = sys.argv[1]
ofname = ifname.replace('.vtk', '') + '.prtclrst'

if __name__ == "__main__":

    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(ifname)
    reader.ReadAllVectorsOn()
    reader.ReadAllScalarsOn()
    reader.Update()

    data = reader.GetOutput()
    gid = np.array(data.GetPointData().GetArray('gid'), dtype=np.float64)
    tag = np.array(data.GetPointData().GetArray('ptag'), dtype=np.float64)
    X, Y, Z = np.array(data.GetPoints().GetData(), dtype=np.float64).T
    
    # PLASTMOVE field: set to 0 for all particles (active) from VTK
    # If VTK has a 'plastmove' field, use it; otherwise default to 0
    if data.GetPointData().HasArray('plastmove'):
        plastmove = np.array(data.GetPointData().GetArray('plastmove'), dtype=np.float64)
    else:
        plastmove = np.zeros(len(gid), dtype=np.float64)

    header = np.array([42, len(gid)], dtype=np.int64)

    print("header data is:", header)
    print("first five values should be...")
    print(gid[:5])
    print(tag[:5])
    print(plastmove[:5])
    print(X[:5])
    print(Y[:5])
    print(Z[:5])

    with open(ofname, 'wb') as f:
        #f.write(header.to_bytes(4, byteorder='little'))
        header.tofile(f)
        gid.tofile(f)
        tag.tofile(f)
        plastmove.tofile(f)  # New field: PLASTMOVE status
        X.tofile(f)
        Y.tofile(f)
        Z.tofile(f)


