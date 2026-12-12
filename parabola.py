import numpy as np
from pathlib import Path
from copy import deepcopy
from scipy.optimize import root_scalar
from scipy.integrate import quad
class parabola_flow:
  r_LE:       float = 1.0
  eta_0:      float = 1.0
  rho_inf:    float = 1.0
  v_inf:      float = 1.0
  p_inf:      float = 100000.0
  rho0:       float = 1.0
  p0:         float
  h0:         float
  gamma:      float = 1.4
  rho_ref:    float = 1.0
  a_ref:      float = 340.0
  l_ref:      float = 1.0
  l_ref_grid: float = 1.0

  def __init__( this, 
                r_LE=1.0,
                rho_inf=1.0,
                v_inf=1.0,
                p_inf=100000.0,
                gamma=1.4,
                rho_ref=1.0,
                a_ref=340.0,
                l_ref=1.0,
                l_ref_grid=1.0,):
    this.l_ref = l_ref
    this.l_ref_grid = l_ref_grid
    L = this.l_ref / this.l_ref_grid
    this.r_LE       = r_LE  * L
    this.eta_0      = np.sqrt( this.r_LE )
    this.rho_ref    = rho_ref
    this.a_ref      = a_ref
    this.gamma      = gamma
    gxgm1 = this.gamma/(this.gamma-1.)
    this.v_inf      = v_inf / this.a_ref
    this.rho_inf    = rho_inf / this.rho_ref
    this.p_inf      = p_inf / (this.rho_ref * this.a_ref**2)
    m_inf = this.v_inf / np.sqrt(this.gamma*this.p_inf/this.rho_inf)
    base = 1. + 0.5*(this.gamma - 1.) * m_inf**2
    this.rho0 = this.rho_inf * base**( 1./(this.gamma-1.) )
    this.p0   = this.p_inf * base**gxgm1
    this.h0   = gxgm1 * this.p0 / this.rho0

  def z_from_zeta( this, zeta: complex ):
    return 0.5*( zeta**2 + this.r_LE )

  def dz_from_zeta( this, zeta: complex ):
    return zeta

  def zeta_from_z( this, z ):
    s = np.sign(np.imag(z))
    z2 = np.real(z) + 1.j * abs(np.imag(z))
    zeta1 = np.sqrt( 2*z2 - this.r_LE )
    return s * np.real(zeta1) + 1.j * np.imag(zeta1)

  def dzeta_dz( this, z ):
    return 1. / np.sqrt( 2. * z - this.r_LE )

  def r_from_theta( this, theta ):
    return this.r_LE / (1.-np.cos(theta) )

  def x_from_theta( this, theta ):
    return this.r_from_theta( theta ) * np.cos(theta) + 0.5*this.r_LE

  def y_from_theta( this, theta ):
    return this.r_from_theta( theta ) * np.sin(theta)

  def theta_from_x( this, x ):
    a = (x/this.r_LE) - 0.5;
    return np.acos( a / (1. + a) )

  def y_from_x( this, x ):
    return np.sqrt( 2. * this.r_LE * x )

  def x_from_y( this, y ):
    return y**2 / (2. * this.r_LE)

  def r_from_x( this, x ):
    y = this.y_from_x(x)
    return np.sqrt( x**2 + y**2 )

  def surface_coords_theta( this, theta ):
    r = this.r_from_theta(theta);
    x = r * np.cos(theta) + 0.5*this.r_LE
    y = r * np.sin(theta)
    return x, y

  def cmplx_normal( this, y ):
    r2 = this.r_LE**2
    nr = -np.sqrt( r2 / (r2 + y**2) )
    ni =  np.sign(y) * np.sqrt( y**2 / (r2 + y**2) )
    return nr + 1.j *ni

  def diff_arc_length_y( this, y ):
      return np.sqrt( 1. + (y / this.r_LE)**2 )
          
  def arc_length( this, x):
    xi = np.sqrt(2.*x)
    return 0.5*( xi * np.sqrt( xi**2 + this.eta_0**2 ) + this.eta_0**2 * np.arcsinh(xi / this.eta_0 ) )

  def arc_length_segment( this, x0, x1 ):
    return this.arc_length(x1) - this.arc_length(x0)

  def arc_length_param_x(this,x_max,N,F):
    # options = optimset('TolFun',1e-15,'TolX',1e-17);
    x  = np.zeros(N)
    t  = np.linspace(0.,1.,num=N)
    x[0]  = 0.
    x[N-1] = x_max
    L_total = this.arc_length( x_max )
    dL = (F(1.)-F(0.)) / L_total
    for i in np.arange(1,N-1):
      ftmp = lambda xsi: F(t[i])-F(t[i-1]) - dL * this.arc_length_segment(x[i-1],xsi)
      x[i] = root_scalar( ftmp, bracket=[0,x_max], xtol=1e-15, rtol=1e-14, maxiter=200 ).root
    return x

  def complex_velocity( this, zeta ):
    return this.v_inf * ( 1. - 1.j * this.eta_0 / zeta )

  def x_velocity( this, x, y ):
    return np.real( this.complex_velocity( this.zeta_from_z(x + 1.j*y) ) )

  def y_velocity( this, x, y ):
      return -np.imag( this.complex_velocity( this.zeta_from_z(x + 1.j*y) ) )

  def pressure( this, x, y ):
    w = this.complex_velocity( this.zeta_from_z(x + 1.j*y) )
    return this.p_inf + 0.5 * this.rho_inf * (this.v_inf**2 - np.abs(w)**2 )

  def pressure_h( this, x, y ):
    w = this.complex_velocity( this.zeta_from_z(x + 1.j*y) )
    return this.p0 * ( 1. - np.abs(w)**2 / (2.*this.h0) )**( this.gamma/(this.gamma-1.) )
  
  def surface_tangent_velocity( this, x ):
    return this.v_inf * np.sqrt( 2.*x / ( 2.*x + this.r_LE) )

  def surface_tangent_velocity_diffx( this, x ):
    num = this.r_LE / ( 2.*x + this.r_LE )**2
    den = np.sqrt( 2.*x / ( 2.*x + this.r_LE ) )
    return this.v_inf * num / den

  def surface_pressure_x( this, x ):
    ut = this.surface_tangent_velocity( x )
    return this.p_inf + 0.5 * this.rho_inf * ( this.v_inf**2 - ut**2 )

  def surface_pressure_theta( this, theta ):
    return this.surface_pressure_x( this.x_from_theta( theta ) )

  def density( this, x, _ ):
    return this.rho_inf * np.ones_like( x )

  def density_h( this, x, y ):
    w  = this.complex_velocity( this.zeta_from_z(x + 1.j*y) ) 
    return this.rho0 * ( 1. - np.abs(w)**2 / (2.*this.h0) )**( 1. / (this.gamma-1.) )

  def sensei_force_coefficients( this, xmax, half=False, constant_density=True ):
    """constant density solution: surface integral of pressure force resolved in y-direction (quadrant 1)"""
    def half_axial_force( this, x ):
        """constant density solution: surface integral of pressure force resolved in x-direction (quadrant 1)"""
        # dFx = lambda y: ( this.pressure( this.x_from_y(y), y )
        #                 * this.diff_arc_length_y(y)
        #                 * np.real( this.cmplx_normal(y) ) )
        # return quad( dFx, 0., this.y_from_x(x), epsabs=1.e-15, epsrel=1.e-16 )[0]
        qinf = 0.5 * this.rho_inf * this.v_inf**2
        pinf = this.p_inf
        yxr = this.y_from_x(x) / this.r_LE
        r   = this.r_LE
        return ( pinf + qinf ) * r * yxr - qinf * r * ( yxr - np.arctan(yxr) )
    
    def half_normal_force( this, x ):
      """constant density solution: surface integral of pressure force resolved in y-direction (quadrant 1)"""
      dFy = lambda y: ( this.pressure( this.x_from_y(y), y )
                      * this.diff_arc_length_y(y)
                      * np.imag( this.cmplx_normal(y) ) )
      return quad( dFy, 0., this.y_from_x(x), epsabs=1.e-15, epsrel=1.e-16 )[0]

    def half_axial_force_h( this, x ):
      """constant stagnation enthalpy solution: surface integral of pressure force resolved in x-direction (quadrant 1)"""
      dFx = lambda y: ( this.pressure_h( this.x_from_y(y), y )
                      * this.diff_arc_length_y(y)
                      * np.real( this.cmplx_normal(y) ) )
      return quad( dFx, 0., this.y_from_x(x), epsabs=1.e-15, epsrel=1.e-16 )[0]
    
    def half_normal_force_h( this, x ):
      """constant stagnation enthalpy solution: surface integral of pressure force resolved in y-direction (quadrant 1)"""
      dFy = lambda y: ( this.pressure_h( this.x_from_y(y), y )
                      * this.diff_arc_length_y(y)
                      * np.imag( this.cmplx_normal(y) ) )
      return quad( dFy, 0., this.y_from_x(x), epsabs=1.e-15, epsrel=1.e-16 )[0]


    if constant_density:
      Fx = half_axial_force( this, xmax )
      Fy = half_normal_force( this, xmax )
    else:
      Fx = half_axial_force_h( this, xmax )
      Fy = half_normal_force_h( this, xmax )

    if half:
      Fx = 2.*Fx
      Fy = 0.

    scale1 = this.rho_ref * this.a_ref**2 * (this.l_ref / this.l_ref_grid)**2
    # scale2 = 0.5 * this.rho_ref * this.v_inf**2 * this.l_ref
    vmag = this.v_inf * this.a_ref
    scale2 = 0.5 * this.rho_ref * vmag**2 * this.l_ref
    
    scale  = scale1 / scale2
    Cx = Fx * scale
    Cy = Fy * scale
    Axial_jmin  = Cx
    Normal_jmin = Cy
    return {'Cx':Cx,
            'Cy':Cy,
            'Axial_jmin':Axial_jmin,
            'Normal_jmin':Normal_jmin,
    }


  @staticmethod
  def geomspace( N, xmin, xmax, dx0 ):
    S = xmax - xmin            
    if S / (N-2) > dx0:
      r0 = 1.01
    else:
      r0 = 0.99
                
    fun = lambda r: S/dx0 - np.sum(r**(np.arange(N-1)))
    r = root_scalar( fun,x0=r0, xtol=1e-15, rtol=1e-14, maxiter=200 ).root
    x = np.zeros(N)
    x[0] = xmin;
    for i in range(1,N-1):
      x[i] = x[i-1] + (r**(i-1) * dx0 )
    x[N-1] = xmax
    dx1 = x[N-1]-x[N-2]
    return x, r, dx1

  def parabolic_grid_unit_aspect( this, N ):
    grid = {}
    grid['imax'] = N
    grid['jmax'] = N
    grid['x']    = np.zeros((N,N))
    grid['y']    = np.zeros((N,N))

    # calculate half, then mirror
    N2 = int((N-1)/2) + 1

    # xi1 = 0.5 * this.eta_0 * np.sqrt( m )
    xi1 = 0.5 / this.eta_0
    
    # generate xi-spacing
    xi = np.linspace(0.,xi1,num=N2)
    eta = np.linspace(this.eta_0,this.eta_0+2.*xi1,num=N)

    # generate stretched Cartesian mesh in computational space
    XI,ETA = np.meshgrid( xi, eta, indexing='ij' )
    ZETA = XI + 1.j * ETA

    # convert to physical space
    Z = this.z_from_zeta(ZETA)
    X = np.real(Z)
    Y = np.imag(Z)

    # mirror to the negative y-plane
    grid['x'][N2-1:,:] = X
    grid['x'][N2-2::-1,:] =  X[1:N2+1,:]
    grid['y'][N2-1:,:] = Y
    grid['y'][N2-2::-1,:] = -Y[1:N2+1,:]

    # force the centerline to be 0
    grid['x'][N2-1,0] = 0.
    grid['y'][N2-1,:] = 0.

    return grid
  
  def parabolic_grid_dist( this, n_theta, n_r, bd1, bd2, AR ):
    grid = {}
    grid['imax'] = n_theta
    grid['jmax'] = n_r
    grid['x']    = np.zeros((n_theta,n_r))
    grid['y']    = np.zeros((n_theta,n_r))

    # calculate half, then mirror
    N2 = int((n_theta-1)/2) + 1

    # origin
    z0 = 0. + 0.j

    # point on body at x-distance = bd2
    z1 = bd2 + 1.j*this.y_from_x( bd2 )
    xi0 = np.real(this.zeta_from_z(z0))
    xi1 = np.real(this.zeta_from_z(z1))

    # generate xi-spacing
    xi = np.linspace(xi0,xi1,num=N2)

    # get eta0 for the body surface
    eta0   = np.abs( this.zeta_from_z( z0 ) )

    # calculate the x-position for the first increment
    x01 = np.real( this.z_from_zeta(xi[1]+1.j*eta0))

    # calculate the arc length for the segment
    s0 = this.arc_length(x01)

    # set the spacing accordingly
    h = s0/AR

    # set the initial wall-normal spacing (in eta)
    deta_0 = np.abs( this.zeta_from_z( z0 - h) - this.zeta_from_z( z0 ) )

    # get the farfield position along the x-axis
    eta_1  = np.abs( this.zeta_from_z( z0 - bd1) )

    # use a geometric distribution to fill the space
    eta,_,_ = p.geomspace( n_r, eta0, eta_1, deta_0 )

    # generate stretched Cartesian mesh in computational space
    XI,ETA = np.meshgrid( xi, eta, indexing='ij' )
    ZETA = XI + 1.j * ETA

    # convert to physical space
    Z = this.z_from_zeta(ZETA)
    X = np.real(Z)
    Y = np.imag(Z)

    # mirror to the negative y-plane
    grid['x'][N2-1:,:] = X
    grid['x'][N2-2::-1,:] =  X[1:N2+1,:]
    grid['y'][N2-1:,:] = Y
    grid['y'][N2-2::-1,:] = -Y[1:N2+1,:]

    # force the centerline to be 0
    grid['x'][N2-1,0] = 0.
    grid['y'][N2-1,:] = 0.

    return grid

  def parabolic_grid_reference( this, N ):
    grid = {}
    grid['imax'] = N
    grid['jmax'] = N
    grid['x']    = np.zeros((N,N))
    grid['y']    = np.zeros((N,N))

    # calculate half, then mirror
    N2 = int((N-1)/2) + 1

    # generate xi-spacing
    xi0  = 0.
    xi1  = 7. * this.eta_0

    # generate eta-spacing
    eta1 = 15. * this.eta_0

    xi  = np.linspace(xi0, xi1, num=N2)
    eta = np.linspace(this.eta_0,eta1,num=N)

    # generate stretched Cartesian mesh in computational space
    XI,ETA = np.meshgrid( xi, eta, indexing='ij' )
    ZETA = XI + 1.j * ETA

    # convert to physical space
    Z = this.z_from_zeta(ZETA)
    X = np.real(Z)
    Y = np.imag(Z)

    # mirror to the negative y-plane
    grid['x'][N2-1:,:] = X
    grid['x'][N2-2::-1,:] =  X[1:N2+1,:]
    grid['y'][N2-1:,:] = Y
    grid['y'][N2-2::-1,:] = -Y[1:N2+1,:]

    # force the centerline to be 0
    grid['x'][N2-1,0] = 0.
    grid['y'][N2-1,:] = 0.
    
    return grid

  def write_info( this,
                  folder,
                  file_name="mms.info",
                  constant_density=True,
                  half=False,
                  grid_type='unit'):
    def _fmt(v): # formats values for printing
      if v is True:  return 'T' # boolean .true.
      if v is False: return 'F' # boolean .false.
      if isinstance(v, (list, tuple)): # comma-separated list
          return ','.join(_fmt(x) for x in v)
      if isinstance(v, str) and not (v and v[0] in "'\""):
          return f'"{v}"' # add appropriate quotes to strings
      return str(v)

    if grid_type.lower()=='unit':
      xi  = 0.5 / this.eta_0
      eta = this.eta_0
      xmax   = np.real( this.z_from_zeta( xi + 1.j*eta ) )
    elif grid_type.lower()=='ref':
      xi  = 7. * this.eta_0
      eta = this.eta_0
      xmax   = np.real( this.z_from_zeta( xi + 1.j*eta ) )
    else:
      raise ValueError(f"unrecognized grid_type: {grid_type.lower()}\nOptions are 'unit' or 'ref'")

    result = this.sensei_force_coefficients(xmax,
                                            constant_density=constant_density,
                                            half=half)
    p = this.__dict__
    filename = Path(Path(folder) / file_name).resolve()
    with open(filename, "w", encoding="utf-8") as f:
      f.write('parabola_flow\n')
      for k, v in p.items():
        f.write(f"{k}={_fmt(v)}\n")
      f.write("\n")
      f.write(f"grid_type={grid_type}\n")
      f.write("\n")
      for k, v in result.items():
        f.write(f"{k}={v:<.18e}\n")

  def write_mms_config( this, folder, constant_density=True, file_name="mms.config" ):
    filename = Path(Path(folder) / file_name).resolve()
    n_config = 1
    n_lines  = 1
    n_inputs = 5
    input_list = []
    if constant_density:
      input_list.append([this.rho_inf * this.rho_ref,
                        this.p_inf * this.rho_ref * this.a_ref**2,
                        this.v_inf * this.a_ref,
                        this.r_LE * this.l_ref / this.l_ref_grid,
                        1.,
                        ]
                        )
    else:
      input_list.append([this.rho0 * this.rho_ref,
                        this.p0 * this.rho_ref * this.a_ref**2,
                        this.v_inf * this.a_ref,
                        this.r_LE * this.l_ref / this.l_ref_grid,
                        -1.
                        ]
                        )
    with open(filename, "w", encoding="utf-8") as f:
      f.write("parabola_flow\n")
      f.write(f"{n_config} {n_lines} {n_inputs}\n")
      for i, inputs in enumerate(input_list):
        f.write(f"{i+1:d}\n")
        for input in inputs:
          f.write(f"{input:<.18e} ")
        f.write("\n")


def parabola_param_grids( N_fine,
                          levels,
                          radii,
                          folder,
                          debug_plot=False):
  import matplotlib.pyplot as plt
  import itertools
  if debug_plot:
    colors = ["#1171BE","#DD5400","#EDB120","#8516D1","#3BAA32","#2FBEEF","#D1048B"]
    cyc    = itertools.cycle(colors)
    ax = plt.gca()
    for i, r in enumerate(radii):
      p = parabola_flow(r_LE=r,
                        rho_inf = 1.0,
                        p_inf   = 100000.0,
                        v_inf   = 75.0,
                        a_ref   = 374.165738677,
                        rho_ref = 1.0,
                        )
      grid = p.parabolic_grid_unit_aspect(N_fine)
      x = grid['x']
      y = grid['y']
      color = next(cyc)
      ax.plot( x, y, color=color )
      ax.plot( np.transpose(x), np.transpose(y), color=color )
    return ax

  for i, r in enumerate(radii):
    p = parabola_flow(r_LE=r,
                      rho_inf = 1.0,
                      p_inf   = 100000.0,
                      v_inf   = 75.0,
                      a_ref   = 374.165738677,
                      rho_ref = 1.0,
                      )
    grid_folder = f"grid_{i:02d}"
    parabola_grid_family_output( p,
                                N_fine,
                                levels,
                                grid_type='unit',
                                constant_density=True,
                                folder=folder,
                                grid_folder=grid_folder,
                                skip1=1,
                                skip2=1, 
                                prefix='parab',
                                write_grids=True,
                                write_bcs=True,
                                write_config=False,
                                write_info=False, 
                                plot_grid=False )
    out_folder = ( Path(folder) / grid_folder ).resolve()
    p.write_info( out_folder,
                  file_name='mms_1.info',
                  constant_density=True,
                  grid_type='unit' )
    p.write_info( out_folder,
                  file_name='mms_2.info',
                  constant_density=False,
                  grid_type='unit' )


def parabola_grid_family_output(p,
                                N,
                                levels,
                                grid_type='unit',
                                constant_density=True,
                                folder=None,
                                grid_folder='grids',
                                skip1=1,
                                skip2=1, 
                                prefix='parab',
                                write_grids=True,
                                write_bcs=True,
                                write_config=True,
                                write_info=True, 
                                plot_grid=False ):
  from common_grid_utils import SENSEI_BC_write, grid_subset_2D, p2d_out
  import matplotlib.pyplot as plt
  if folder is not None:
    out_folder = ( Path(folder) / grid_folder ).resolve()
  else:
    if write_grids or write_bcs or write_config or write_info:
      raise ValueError("specify a folder to write to")

  if write_config:
    if not out_folder.is_dir():
      out_folder.mkdir(parents=True, exist_ok=True)
    p.write_mms_config( out_folder, constant_density=constant_density )

  if write_info:
    if not out_folder.is_dir():
      out_folder.mkdir(parents=True, exist_ok=True)
    p.write_info( out_folder,
                  constant_density=constant_density,
                  grid_type=grid_type )

  if not (write_grids or write_bcs or plot_grid): return
    
  if grid_type.lower()=='unit':
    GRID = p.parabolic_grid_unit_aspect( N )
  elif grid_type.lower()=='ref':
    GRID = p.parabolic_grid_reference( N )
  else:
    raise ValueError(f"unrecognized grid_type: {grid_type.lower()}\nOptions are 'unit' or 'ref'")

  Nfine = [N,N]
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

  bc_id_list  = [201,-200,-200,-200]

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

if __name__ == "__main__":
  import matplotlib.pyplot as plt
  # radii = 1./np.arange(16,1,step=-1)
  radii = 1./(2.**np.arange(4,-5,step=-1))
  
  N_fine = 1025
  levels = [0,1,2,3,4,5]
  folder = 'grids'
  # ax = parabola_param_grids(radii,
  #                           N_fine,
  #                           levels,
  #                           folder,
  #                           debug_plot=True)
  # plt.axis('equal')
  # def format_coord(x, y):
  #   return f'x={x:1.4f}, y={y:1.4f}'
  # ax.format_coord = format_coord
  # plt.show(block=False)
  # dumb = 1
  ax = parabola_param_grids(N_fine,
                            levels,
                            radii,
                            folder,
                            debug_plot=False)

# if __name__ == "__main__":
#   import matplotlib.pyplot as plt
#   # import matplotlib.ticker as ticker
#   # import matplotlib.patches as patches
#   p = parabola_flow(r_LE    = 1./16.,
#                     rho_inf = 1.0,
#                     p_inf   = 100000.0,
#                     v_inf   = 75.0,
#                     a_ref   = 374.165738677,
#                     )
#   # grid = p.parabolic_grid(65,65,0.3*p.r_LE,0.01*p.r_LE,1)
#   # grid = p.parabolic_grid_reference(9)
#   grid = p.parabolic_grid_unit_aspect(65)
#   x = grid['x']
#   y = grid['y']
#   ax = plt.gca()
#   ax.plot( x, y, color='r' )
#   ax.plot( np.transpose(x), np.transpose(y), color='r' )


#   p = parabola_flow(r_LE    = 1./4. )
#   grid = p.parabolic_grid_unit_aspect(65)
#   x = grid['x']
#   y = grid['y']
#   ax = plt.gca()
#   ax.plot( x, y, color='g' )
#   ax.plot( np.transpose(x), np.transpose(y), color='g' )

#   p = parabola_flow(r_LE    = 1. )
#   grid = p.parabolic_grid_unit_aspect(65)
#   x = grid['x']
#   y = grid['y']
#   ax = plt.gca()
#   ax.plot( x, y, color='b' )
#   ax.plot( np.transpose(x), np.transpose(y), color='b' )

#   p = parabola_flow(r_LE    = 4. )
#   grid = p.parabolic_grid_unit_aspect(65)
#   x = grid['x']
#   y = grid['y']
#   ax = plt.gca()
#   ax.plot( x, y, color='k' )
#   ax.plot( np.transpose(x), np.transpose(y), color='k' )

#   plt.axis('equal')
#   # ax.set_aspect('equal', adjustable='box')
  
#   def format_coord(x, y):
#     return f'x={x:1.4f}, y={y:1.4f}'

#   ax.format_coord = format_coord
#   # plt.xlim(-4, 2.25)
#   # plt.ylim(-5,5)
#   plt.show(block=False)
  
#   levels = 1