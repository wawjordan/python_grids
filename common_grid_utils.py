import numpy as np
# from pathlib import Path
from copy import deepcopy

def SENSEI_BC_write( N, idx_list, bc_id_list, additional_inputs, filename ):
  N_bcs = len(bc_id_list)
  # intfmt = ' %-5d';{i:5d}
  # fltfmt = ' %-.16g';{i:.18e}
  with open(filename,'w', encoding="utf-8") as f:
    f.write("1\n")
    f.write("1\n")
    for n in N:
      f.write( f" {n:<5d}")
    f.write("\n")
    f.write("A\n")
    f.write(f"{N_bcs:<5d}\n")
    for n in range(N_bcs):
      f.write(f"bc{n+1:d}  ")
      for idx in idx_list[n]:
        f.write(f" {idx:<5d}")
      f.write(f" {bc_id_list[n]:<5d}")
      for input in additional_inputs[n]:
        f.write(f" {input:<.18e}")
      f.write("\n")

def grid_subset_2D(GRID,small_ind):
  GRID2 = deepcopy(GRID)
  GRID2['x'] = GRID2['x'][np.ix_(*small_ind)]
  GRID2['y'] = GRID2['y'][np.ix_(*small_ind)]
  GRID2['imax'] = len(small_ind[0])
  GRID2['jmax'] = len(small_ind[1])
  return GRID2

def p2d_out(GRID,filename):
  np.ravel(GRID['x'],order='F')
  with open(filename, "w", encoding="utf-8") as f:
    f.write(f"{GRID['imax']} {GRID['jmax']}\n")
    np.savetxt(f, np.ravel(GRID['x'],order='F'), delimiter='\n' )
    np.savetxt(f, np.ravel(GRID['y'],order='F'), delimiter='\n' )