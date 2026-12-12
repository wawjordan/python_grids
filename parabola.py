import numpy as np
from pathlib import Path
from copy import deepcopy
from scipy.optimize import root_scalar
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
  vmag_ref:   float = 75.0

  def __init__( this, 
                r_LE=1.0,
                rho_inf=1.0,
                v_inf=1.0,
                p_inf=100000.0,
                rho0=1.0,
                p0=100000.0,
                gamma=1.4,
                rho_ref=1.0,
                a_ref=340.0,
                l_ref=1.0,
                l_ref_grid=1.0,
                vmag_ref=75.0, ):
    this.l_ref = l_ref
    this.l_ref_grid = l_ref_grid
    L = this.l_ref / this.l_ref_grid
    this.r_LE       = r_LE  * L
    this.eta_0      = np.sqrt( this.r_LE )
    this.rho_ref    = rho_ref
    this.a_ref      = a_ref
    this.vmag_ref   = vmag_ref
    this.gamma      = gamma
    gxgm1 = this.gamma/(this.gamma-1.)
    this.v_inf      = v_inf / this.a_ref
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
  def parabolic_grid( this, n_theta, n_r, bd1, bd2, AR ):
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


    eta = np.linspace(this.eta_0,this.eta_0+2.*xi1,num=n_r)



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
    xi1  = 7.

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


if __name__ == "__main__":
  import matplotlib.pyplot as plt
  # import matplotlib.ticker as ticker
  # import matplotlib.patches as patches
  p = parabola_flow(r_LE    = 1./16.,
                    rho_inf = 1.0,
                    p_inf   = 100000.0,
                    v_inf   = 75.0,
                    a_ref   = 374.165738677,
                    vmag_ref= 68.0,
                    )
  # grid = p.parabolic_grid(65,65,0.3*p.r_LE,0.01*p.r_LE,1)
  # grid = p.parabolic_grid_reference(9)
  grid = p.parabolic_grid_unit_aspect(65)
  x = grid['x']
  y = grid['y']
  ax = plt.gca()
  ax.plot( x, y, color='r' )
  ax.plot( np.transpose(x), np.transpose(y), color='r' )


  p = parabola_flow(r_LE    = 1./4. )
  grid = p.parabolic_grid_unit_aspect(65)
  x = grid['x']
  y = grid['y']
  ax = plt.gca()
  ax.plot( x, y, color='g' )
  ax.plot( np.transpose(x), np.transpose(y), color='g' )

  p = parabola_flow(r_LE    = 1. )
  grid = p.parabolic_grid_unit_aspect(65)
  x = grid['x']
  y = grid['y']
  ax = plt.gca()
  ax.plot( x, y, color='b' )
  ax.plot( np.transpose(x), np.transpose(y), color='b' )

  p = parabola_flow(r_LE    = 4. )
  grid = p.parabolic_grid_unit_aspect(65)
  x = grid['x']
  y = grid['y']
  ax = plt.gca()
  ax.plot( x, y, color='k' )
  ax.plot( np.transpose(x), np.transpose(y), color='k' )

  plt.axis('equal')
  # ax.set_aspect('equal', adjustable='box')
  
  def format_coord(x, y):
    return f'x={x:1.4f}, y={y:1.4f}'

  ax.format_coord = format_coord
  # plt.xlim(-4, 2.25)
  # plt.ylim(-5,5)
  plt.show(block=False)
  
  levels = 1