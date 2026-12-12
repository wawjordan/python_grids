#!/bin/sh
# module load Miniconda3/24.7.1-0
# source activate pydafiV3
python_grids_location='/home/wajordan/python_grids'
folder='/home/wajordan/parabola_grids'
N=1025
levels='np.arange(0,6)'
radii='1./(2.**np.arange(4,-5,step=-1))'
debug_plot='False'

my_python_command=\
"import sys; sys.path.append('$python_grids_location'); \
import numpy as np; \
from parabola import parabola_param_grids; \
parabola_param_grids( \
$N, \
$levels, \
$radii, \
folder='$folder', \
debug_plot=False )"

echo "$my_python_command"
python3 -c "$my_python_command"
# conda deactivate