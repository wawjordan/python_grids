#!/bin/sh
# module load Miniconda3/24.7.1-0
# source activate pydafiV3
python_grids_location='/home/wajordan/python_grids'
folder='/home/wajordan/ringleb_grids'
imax=4097
jmax=1025
levels='np.arange(0,6)'
xk_min=-1.0
xk_max=0.0
xq_min=2.0
skip1=1
skip2=1
prefix='ring'
grid_type='kq'
write_grids='True'
write_bcs='True'
write_config='True'
plot_grid='False'

my_python_command=\
"import sys; sys.path.append('$python_grids_location'); \
import numpy as np; \
from ringleb import ringleb, ringleb_grid_family_output; \
ring = ringleb( \
xk_min=$xk_min, \
xk_max=$xk_max, \
xq_min=$xq_min); \
ringleb_grid_family_output( \
ring, \
$imax, \
$jmax, \
levels=$levels, \
folder='$folder', \
prefix='$prefix', \
grid_type='$grid_type', \
skip1=$skip1, \
skip2=$skip2, \
write_grids=$write_grids, \
write_bcs=$write_bcs, \
write_config=$write_config, \
plot_grid=$plot_grid )"

echo "$my_python_command"
python3 -c "$my_python_command"
# conda deactivate