import numpy as np
from pathlib import Path
from copy import deepcopy
from scipy.optimize import root_scalar
class ringleb:
  q_min:      float = 68.0
  q_max:      float
  k_min:      float = 0.6
  k_max:      float = 1.25
  xk_min:     float = -1.0
  xk_max:     float = 0.0
  xq_min:     float = 1.0
  rho0:       float = 1.0
  p0:         float = 100000.0
  a0:         float
  gamma:      float = 1.4
  gm1x2:      float = 0.2
  rho_ref:    float = 1.0
  a_ref:      float = 340.0
  l_ref:      float = 1.0
  l_ref_grid: float = 1.0
  vmag_ref:   float = 75.0

  def __init__( this, 
                vmag_ref=75.0,
                q_min=68,
                k_min=0.6,
                k_max=1.25,
                xk_min=None,
                xk_max=None,
                xq_min=None,
                rho0=1.0,
                p0=100000.0,
                gamma=1.4,
                rho_ref=1.0,
                a_ref=340.0,
                l_ref=1.0,
                l_ref_grid=1.0 ):
    this.l_ref = l_ref
    this.l_ref_grid = l_ref_grid
    # L = this.l_ref / this.l_ref_grid
    this.rho_ref    = rho_ref
    this.a_ref      = a_ref
    this.vmag_ref   = vmag_ref
    this.gamma      = gamma
    this.gm1x2      = (this.gamma - 1.)/2.
    this.q_min      = q_min / this.a_ref
    # non-dimensional maximum possible velocity (limiting line)
    this.q_max      = 4.0/(this.gamma+1.)

    this.k_min      = k_min
    this.k_max      = k_max
    
    this.rho0       = rho0 / this.rho_ref
    this.p0         = p0 / (this.rho_ref * this.a_ref**2)
    this.a0         = np.sqrt(this.gamma * this.p0 / this.rho0)
    
    if xk_min is not None:
      this.xk_min = xk_min
      this.k_min  = this.q_theta_from_x_y(this.xk_min,0.)[0].item()
    else:
      this.xk_min = this.x_y_from_phi_psi(0.0,1./this.k_min)[0].item()

    if xk_max is not None:
      this.xk_max = xk_max
      this.k_max  = this.q_theta_from_x_y(this.xk_max,0.)[0].item()
    else:
      this.xk_max = this.x_y_from_phi_psi(0.0,1./this.k_max)[0].item()

    if this.k_min >= this.k_max:
      raise ValueError("k_min must be less than k_max")

    if this.xk_min >= this.xk_max:
      raise ValueError("xk_min must be less than xk_max")

    if xq_min is not None:
      this.xq_min = xq_min
      if this.xq_min > this.xk_max:
        this.q_min = this.q_theta_from_x_psi(this.xq_min,1./this.k_max)[0].item()
      else:
        raise ValueError("xq_min must be greater than xk_max")
    else:
      if this.q_min < this.k_min:
        this.xq_min = this.x_y_from_q_psi(this.q_min,1./this.k_max)[0].item()
      else:
        raise ValueError("q_min must be less than k_min")

  def density(this,x,y):
    return this.primitive_vars_x_y(x,y)[0]
  def x_velocity(this,x,y):
    return this.primitive_vars_x_y(x,y)[2]
    return u
  def y_velocity(this,x,y):
    return this.primitive_vars_x_y(x,y)[3]
  def pressure(this,x,y):
    return this.primitive_vars_x_y(x,y)[1]
  
  def c_value(this,q):
    c = np.sqrt( 1.0 - this.gm1x2 * q**2 )
    return c
  
  def J_value(this,q):
    c = this.c_value(q)
    J = 1./c + 1./(3.*c**3) + 1./(5.*c**5) - 0.5*np.log((1.+c)/(1.-c))
    return J

  def rho_value(this,q):
    c = this.c_value(q)
    rho = c**(1./this.gm1x2)
    return rho

  def pressure_value(this,q):
    c = this.c_value(q)
    p = c**(this.gamma/this.gm1x2)
    return p

  def mach_number2(this,q):
    M = q**2 / (1. - this.gm1x2 * q**2)
    return M

  def ds_dtheta_psi(this,psi,theta):
    st  = np.sin(theta)
    ct  = np.cos(theta)
    q   = st / psi
    M2  = this.mach_number2(q)
    rho = this.rho_value(q)
    return psi**2 * (1. - M2 * ct**2) / (rho * st**3)

  def pressure_force(this,psi,q0,q1):
    from scipy.integrate import quad
    if abs(abs(psi*q0)-1.)<np.finfo(np.float64).eps:
      t0 = np.sign(psi*q0)*np.pi/2.
    else:
      t0 = np.arcsin(psi*q0)
    if abs(abs(psi*q1)-1.)<np.finfo(np.float64).eps:
      t1 = np.sign(psi*q1)*np.pi/2.
    else:
      t1 = np.arcsin(psi*q1)
    pds = lambda theta: this.pressure_value(np.sin(theta)/psi) * this.ds_dtheta_psi(psi,theta)
    f_x = lambda theta: pds(theta) * np.cos(theta+np.pi/2.)
    f_y = lambda theta: pds(theta) * np.sin(theta+np.pi/2.)
    Fx  = - this.p0 * quad(f_x,t0,t1,epsabs=1.e-15,epsrel=1.e-16)[0]
    Fy  = - this.p0 * quad(f_y,t0,t1,epsabs=1.e-15,epsrel=1.e-16)[0]
    return Fx, Fy

  def sensei_force_coefficients(this,vmag_ref=None,grid_type='kq'):
    psi_inner = 1./this.k_max
    psi_outer = 1./this.k_min
    q0_inner  = this.q_min
    if grid_type.lower()=='kq':
      q0_outer = this.q_min
    elif grid_type.lower()=='ps':
      theta = np.arcsin(q0_inner*psi_inner)
      phi = np.cos(theta)/(q0_inner*this.rho_value(q0_inner))
      x, y = this.x_y_from_phi_psi(phi,psi_inner)
      q0_outer, _ = this.q_theta_from_x_y(x,y)
    else:
      raise ValueError(f"unrecognized grid_type: {grid_type}\nOptions are 'kq' or 'ps'")

    q1_inner = this.k_max
    q1_outer = this.k_min
    Fx_inner, Fy_inner = this.pressure_force(psi_inner,q0_inner,q1_inner)
    Fx_outer, Fy_outer = this.pressure_force(psi_outer,q0_outer,q1_outer)
    Fx_outer = -Fx_outer
    Fy_outer = -Fy_outer
    Fx = Fx_inner + Fx_outer
    Fy = Fy_inner + Fy_outer

    if vmag_ref is None: vmag_ref = this.vmag_ref
    scale1 = this.rho_ref * this.a_ref**2 * (this.l_ref / this.l_ref_grid)**2
    scale2 = 0.5 * this.rho_ref * vmag_ref**2 * this.l_ref
    scale  = scale1 / scale2
    Cx = Fx * scale
    Cy = Fy * scale
    Axial_jmin  = Fx_inner * scale
    Axial_jmax  = Fx_outer * scale
    Normal_jmin = Fy_inner * scale
    Normal_jmax = Fy_outer * scale
    return {'Cx':Cx,
            'Cy':Cy,
            'Axial_jmin':Axial_jmin,
            'Axial_jmax':Axial_jmax,
            'Normal_jmin':Normal_jmin,
            'Normal_jmax':Normal_jmax,
    }

  def psi_from_x_q(this,x,q):
    rho = this.rho_value(q)
    J   = this.J_value(q)
    psi = np.sqrt( 0.5 / (q**2) - rho * (x - 0.5*J) )
    return psi

  def phi_from_q_theta(this,q,theta):
    rho = this.rho_value(q)
    phi = np.cos(theta)/(q*rho)
    return phi

  def q_theta_from_x_y(this,x,y):
    def obj_fun(this,x,y,q):
      J   = this.J_value(q)
      rho = this.rho_value(q)
      f = q-np.sqrt(1./(2.*rho*np.sqrt((x-0.5*J)**2 + y**2)))
      return f
    def q_theta_from_x_y_scalar(this,x,y):
      a = 1.e-6
      b = this.q_max
      return root_scalar( lambda q: obj_fun(this,x,y,q), bracket=[a,b],
                                                         xtol=1e-15,
                                                         rtol=1e-14,
                                                         maxiter=200 ).root
    vec_wrapper = np.vectorize(q_theta_from_x_y_scalar, otypes=[float])
    q = vec_wrapper(this,np.asarray(x),np.asarray(y))
    psi = this.psi_from_x_q(np.asarray(x),q)
    arg = np.asarray(psi * q)
    arg[arg<-1.] = -1.
    arg[arg> 1.] =  1.
    theta = np.arcsin(arg)
    return q, theta

  def q_theta_from_x_psi(this,x,psi):
    def obj_fun(this,x,psi,q):
      J   = this.J_value(q)
      rho = this.rho_value(q)
      y = psi/(rho*q) * np.sqrt( max(1. - (q*psi)**2,0.0) )
      rho = this.rho_value(q)
      f = q-np.sqrt(1./(2.*rho*np.sqrt((x-0.5*J)**2 + y**2)))
      return f
    def q_theta_from_x_psi_scalar(this,x,psi):
      x0 = psi
      return root_scalar( lambda q: obj_fun(this,x,psi,q), x0=x0,
                                                           xtol=1e-15,
                                                           rtol=1e-14,
                                                           maxiter=200 ).root
    vec_wrapper = np.vectorize(q_theta_from_x_psi_scalar, otypes=[float])
    q = vec_wrapper(this,np.asarray(x),np.asarray(psi))
    arg = np.asarray(psi * q)
    arg[arg<-1.] = -1.
    arg[arg> 1.] =  1.
    theta = np.arcsin(arg)
    return q, theta

  def x_y_from_q_psi(this,q,psi):
    rho = this.rho_value(q)
    J   = this.J_value(q)
    x = 1./rho * (0.5 / (q**2) - psi**2) + 0.5*J
    y = psi/(rho*q) * np.sqrt( np.maximum(1. - (q*psi)**2,0.0) )
    return x, y

  def x_y_from_phi_psi(this,phi,psi):
    def obj_fun(this,phi,psi,q):
      return q**2 * (phi**2 *( 1 - this.gm1x2 * q**2)**5 + psi**2) - 1.
    def x_y_from_phi_psi_scalar(this,phi,psi):
      a = 1.e-6
      b = this.q_max
      return root_scalar( lambda q: obj_fun(this,phi,psi,q), bracket=[a,b],
                                                             xtol=1e-15,
                                                             rtol=1e-14,
                                                             maxiter=200 ).root
    vec_wrapper = np.vectorize(x_y_from_phi_psi_scalar, otypes=[float])
    q = vec_wrapper(this,np.asarray(phi),np.asarray(psi))
    x, y = this.x_y_from_q_psi(q,psi)
    return x, y
    


  def primitive_vars_q_theta(this,q,theta):
    rho = this.rho_value(q) * this.rho0
    p   = this.pressure_value(q) * this.p0
    u   = -q * np.cos(theta) * this.a0
    v   = -q * np.sin(theta) * this.a0
    return rho, p, u, v

  def primitive_vars_x_y(this,x,y):
    q, theta = this.q_theta_from_x_y(x,y)
    rho, p, u, v = this.primitive_vars_q_theta(q,theta)
    return rho, p, u, v

  def make_grid_phi_psi(this,N_i,N_j):
    grid = {}
    grid['imax'] = N_i
    grid['jmax'] = N_j
    psi = 1. / np.linspace( this.k_max, this.k_min, N_j )
    theta0 = np.arcsin( psi[0] * this.q_min )
    phi_max = this.phi_from_q_theta( this.q_min, theta0 )
    phi_min = 0.0
    phi = np.linspace( phi_min, phi_max, N_i )
    PHI, PSI = np.meshgrid(phi, psi, indexing='ij')
    grid['x'], grid['y'] = this.x_y_from_phi_psi( PHI, PSI )
    grid['y'][0,:]  = 0.0
    grid['x'][0,0]  = this.xk_max
    grid['x'][0,-1] = this.xk_min
    grid['x'][-1,0] = this.xq_min
    return grid

  def make_grid_k_q(this,N_i,N_j):
    grid = {}
    grid['imax'] = N_i
    grid['jmax'] = N_j
    psi_0 = 1. / np.linspace( this.k_max, this.k_min, N_j )
    Q   = np.zeros((N_i,N_j))
    # PSI0 = np.zeros((N_i,N_j))
    PSI = np.tile(psi_0,(N_i,1))
    # for i in range(N_i):
    #   PSI0[i,:] = psi_0
    for j in range(N_j):
      theta_min = np.arcsin( psi_0[j] * this.q_min )
      theta_max = np.pi/2.
      theta = np.linspace( theta_max, theta_min, N_i )
      Q[:,j] = np.sin(theta) / psi_0[j]
    grid['x'], grid['y'] = this.x_y_from_q_psi( Q, PSI )
    grid['y'][0,:]  = 0.0
    grid['x'][0,0]  = this.xk_max
    grid['x'][0,-1] = this.xk_min
    grid['x'][-1,0] = this.xq_min
    return grid
  
  def write_info(this,folder,file_name="mms.info",vmag_ref=None,grid_type='kq'):
    def _fmt(v): # formats values for printing
      if v is True:  return 'T' # boolean .true.
      if v is False: return 'F' # boolean .false.
      if isinstance(v, (list, tuple)): # comma-separated list
          return ','.join(_fmt(x) for x in v)
      if isinstance(v, str) and not (v and v[0] in "'\""):
          return f'"{v}"' # add appropriate quotes to strings
      return str(v)
    result = this.sensei_force_coefficients(vmag_ref=vmag_ref,grid_type=grid_type)
    ring   = this.__dict__
    filename = Path(Path(folder) / file_name).resolve()
    with open(filename, "w", encoding="utf-8") as f:
      f.write('ringleb_flow\n')
      for k, v in ring.items():
        f.write(f"{k}={_fmt(v)}\n")
      f.write("\n")
      f.write(f"grid_type={grid_type}\n")
      f.write("\n")
      for k, v in result.items():
        f.write(f"{k}={v:<.18e}\n")

  def write_ringleb_mms_config( this, folder, file_name="mms.config" ):
    filename = Path(Path(folder) / file_name).resolve()
    n_config = 1
    n_lines  = 1
    n_inputs = 5
    input_list = []
    input_list.append([this.rho0 * this.rho_ref,
                      this.p0 * this.rho_ref * this.a_ref**2,
                      this.q_min,
                      this.k_min,
                      this.k_max,
                      ]
                      )
    with open(filename, "w", encoding="utf-8") as f:
      f.write("ringleb_flow\n")
      f.write(f"{n_config} {n_lines} {n_inputs}\n")
      for i, inputs in enumerate(input_list):
        f.write(f"{i+1:d}\n")
        for input in inputs:
          f.write(f"{input:<.18e} ")
        f.write("\n")



def ringleb_grid_family_output( ring,
                                imax,
                                jmax,
                                levels,
                                grid_type='kq',
                                folder=None,
                                skip1=1,
                                skip2=1, 
                                prefix='ring',
                                write_grids=True,
                                write_bcs=True,
                                write_config=True,
                                write_info=True, 
                                plot_grid=False ):
  import matplotlib.pyplot as plt
  if folder is not None:
    out_folder = ( Path(folder) / 'grids' ).resolve()
  else:
    if write_grids or write_bcs or write_config or write_info:
      raise ValueError("specify a folder to write to")

  if write_config:
    if not out_folder.is_dir():
      out_folder.mkdir(parents=True, exist_ok=True)
    ring.write_ringleb_mms_config( out_folder )

  if write_info:
    if not out_folder.is_dir():
      out_folder.mkdir(parents=True, exist_ok=True)
    ring.write_info( out_folder )
  
  
  if not (write_grids or write_bcs or plot_grid): return
    
  if grid_type.lower()=='kq':
    GRID = ring.make_grid_k_q( imax, jmax )
  elif grid_type.lower()=='ps':
    GRID = ring.make_grid_phi_psi( imax, jmax )
  else:
    raise ValueError(f"unrecognized grid_type: {grid_type}\nOptions are 'kq' or 'ps'")

  Nfine = [imax,jmax]
  GRID = grid_subset_2D( GRID, [ np.arange(0,Nfine[0],skip1),
                                 np.arange(0,Nfine[1],skip2) ] )
  Nfine = [GRID['imax'],GRID['jmax']]
  if plot_grid:
    s1 = levels[-1]
    s2 = levels[-1]
    off = 0 # use this to double check handedness
    x = GRID['x'][0:Nfine[0]-off:2**s1, 0::2**s2]
    y = GRID['y'][0:Nfine[0]-off:2**s1, 0::2**s2]
    ax = plt.gca()
    ax.plot( x, y, color='k' )
    ax.plot( np.transpose(x), np.transpose(y), color='k' )
    plt.show(block=False)
    plt.axis('equal')
    dumb = 1

  bc_id_list  = [201,201,-200,-200]

  n_levels = len(levels)
  if write_grids or write_bcs:
    for j in range(n_levels):
      s = 2**levels[j]
      print(f"writing level {j+1:d} of {n_levels:d}")
      GRID2 = grid_subset_2D( GRID, [ np.arange(0,Nfine[0],s),
                                      np.arange(0,Nfine[1],s) ] )
      jobfmt     = "_" + prefix + f"{GRID2['imax']:04d}x{GRID2['jmax']:04d}"
      foldername = Path(out_folder / jobfmt )
      foldername.mkdir(parents=True, exist_ok=True)
      filename = (Path(foldername) / (prefix + '.grd')).resolve()
      if write_grids:
        p2d_out(GRID2,filename)
      Ni = [ 1, int((GRID['imax'] - 1)/s + 1) ]
      Nj = [ 1, int((GRID['jmax'] - 1)/s + 1) ]
      N  = [ GRID2['imax'], GRID2['jmax'] ]
      idx_list = []
      idx_list.append([ Ni[0], Ni[1],  Nj[0], Nj[0] ])
      idx_list.append([ Ni[0], Ni[1],  Nj[1], Nj[1] ])
      idx_list.append([ Ni[0], Ni[0],  Nj[0], Nj[1] ])
      idx_list.append([ Ni[1], Ni[1],  Nj[0], Nj[1] ])
      additional_inputs = []
      additional_inputs.append([])
      additional_inputs.append([])
      additional_inputs.append([])
      additional_inputs.append([])
      filename = ( Path(foldername) / (prefix + '.bc')).resolve()
      if write_bcs:
        SENSEI_BC_write( N, idx_list, bc_id_list, additional_inputs, filename)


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

if __name__ == "__main__":
  ring = ringleb( xk_min=-1.0,
                  xk_max=0.0,
                  xq_min=2.0,
                  a_ref=374.165738677,
                  vmag_ref=75.0,
                  )
  
  levels = np.arange(0,6)
  imax   = 4097
  jmax   = 1025
  folder='/home/wajordan/ringleb_grids1'
  # ring.write_ringleb_mms_config( folder )
  # ring.write_info( folder )
  ringleb_grid_family_output( ring, imax, jmax, levels,
                              folder=folder, 
                              skip1=1,
                              skip2=1,
                              prefix='ring',
                              grid_type='kq',
                              write_grids=True,
                              write_bcs=True,
                              write_config=True,
                              write_info=True,
                              plot_grid=False   )