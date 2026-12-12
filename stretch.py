import numpy as np
from scipy.optimize import root_scalar
PI   = np.pi
PI26 = PI**2/6.
STOL = 0.001

class vinokur_stretch:
  N:     int
  d0:    float
  d1:    float
  s0:    float
  s1:    float
  delta: float
  def __init__( this,
                N=11,
                d0=None,
                d1=None,
                s0=None,
                s1=None,
                refine=False,
                ):
    this.N = N
    if (d0 is not None) and (d1 is not None):
      # 2-sided, set both:
      this.d0 = d0
      this.d1 = d1
      this.s0, this.s1 = vinokur_stretch.set_spacing_both(N,d0,d1,refine=refine)
      delta, branch = this.vin_two_side_delta(this.s0,this.s1,refine=refine)
      this.eval   = lambda t: vinokur_stretch.f_two_side(t,this.s0,this.s1,delta,branch)
      this.deval  = lambda t: vinokur_stretch.df_two_side(t,this.s0,this.s1,delta,branch)
      this.ddeval = lambda t: vinokur_stretch.ddf_two_side(t,this.s0,this.s1,delta,branch)
    elif (d0 is not None) and (s1 is not None):
      # 2-sided, set first:
      this.d0 = d0
      this.s0, this.s1 = vinokur_stretch.set_spacing_two(N,d0,s1,refine=refine)
      delta, branch = this.vin_two_side_delta(this.s0,this.s1,refine=refine)
      this.eval   = lambda t: vinokur_stretch.f_two_side(t,this.s0,this.s1,delta,branch)
      this.deval  = lambda t: vinokur_stretch.df_two_side(t,this.s0,this.s1,delta,branch)
      this.ddeval = lambda t: vinokur_stretch.ddf_two_side(t,this.s0,this.s1,delta,branch)
      this.d1 = this.eval(1.) - this.eval(1. - 1./(N-1))
    elif (d0 is not None):
      # 1-sided, set first:
      this.d0 = d0
      this.s0 = vinokur_stretch.set_spacing_one(N,d0,refine=refine)
      delta, branch = this.vin_one_side_delta(this.s0,refine=refine)
      this.eval   = lambda t: vinokur_stretch.f_one_side(t,this.s0,delta,branch)
      this.deval  = lambda t: vinokur_stretch.df_one_side(t,this.s0,delta,branch)
      this.ddeval = lambda t: vinokur_stretch.ddf_one_side(t,this.s0,delta,branch)
      this.s1 = this.deval(1.)
      this.d1 = this.eval(1.) - this.eval(1. - 1./(N-1))


  @staticmethod
  def set_spacing_one(N,d0,refine=False):
    def obj_fun(N,s,d0,refine=False):
      delta, branch = vinokur_stretch.vin_one_side_delta(s,refine=refine)
      t = 1./(N-1)
      return vinokur_stretch.f_one_side(t,s,delta,branch) - d0
    fun = lambda s: obj_fun(N,s,d0,refine=refine)
    return root_scalar( fun,
                        x0=d0*(N-1), 
                        rtol=1e-14,
                        xtol=1e-15,
                        maxiter=200 ).root

  @staticmethod
  def set_spacing_two(N,d0,s1,refine=False):
    def obj_fun(N,s,s1,d0,refine=False):
      delta, branch = vinokur_stretch.vin_two_side_delta(s,s1,refine=refine)
      t = 1./(N-1)
      return vinokur_stretch.f_two_side(t,s,s1,delta,branch) - d0
    fun = lambda s: obj_fun(N,s,s1,d0,refine=refine)
    return root_scalar( fun,
                        x0=d0*(N-1), 
                        rtol=1e-14,
                        xtol=1e-15,
                        maxiter=200 ).root

  @staticmethod
  def set_spacing_both(N,d0,d1,refine=False):
    from scipy.optimize import Bounds, minimize
    def obj_fun(N,s,d0,d1,refine=False):
      t = 1./(N-1)
      delta, branch = vinokur_stretch.vin_two_side_delta(1./s[0],1./s[1],refine=refine)
      d0_ = vinokur_stretch.f_two_side(t,1./s[0],1./s[1],delta,branch)
      d1_ = 1.-vinokur_stretch.f_two_side(1.-t,1./s[0],1./s[1],delta,branch)
      return (d0-d0_)**2 + (d1-d1_)**2
    fun = lambda s: obj_fun(N,s,d0,d1,refine=refine)
    x0 = np.array([d0,d1])*(N-1)
    bounds = Bounds([1e-6, 1e-6], [1e6,1e6])
    res = minimize( fun,
                    x0,
                    bounds=bounds,
                    options={'maxiter': 500, 'ftol': 1.e-16, 'gtol':1e-16}
                  )
    s0, s1 = res.x
    return 1./s0, 1./s1




  @staticmethod
  def f_one_side(t,s0,delta,branch):
    if branch==0:
      return t* (1.-0.5*(1./s0-1.)*(1.-t)*(2.-t))
    elif branch==1:
      return 1. + ( np.tanh(delta*(t-1.))/np.tanh(delta) )
    else:
      return 1. + ( np.tan(delta*(t-1.))/np.tan(delta) )

  @staticmethod
  def df_one_side(t,s0,delta,branch):
    if branch==0:
      return 1. - (t*(1.5*t - 3.) + 1.)*(1./s0-1.)
    elif branch==1:
      return (delta / np.tanh(delta)) * (1. - np.tanh(delta*(t-1.))**2)
    else:
      return (delta / np.tan(delta)) * (1. + np.tan(delta*(t-1.))**2)

  @staticmethod
  def ddf_one_side(t,s0,delta,branch):
    if branch==0:
      return -(3.*t-3.)*(1./s0-1.)
    elif branch==1:
      return ( ( 2.*delta**2*np.tanh(delta*(t-1.)) 
                 * (np.tanh(delta*(t-1.))**2 - 1.) ) / np.tanh(delta) )
    else:
      return ( ( 2.*delta**2*np.tan(delta*(t-1.))
                 * (np.tan(delta*(t-1.))**2 + 1.) ) / np.tan(delta) )

  @staticmethod
  def f_two_side(t,s0,s1,delta,branch):
    A   = np.sqrt((s0)/(s1))
    if branch == 0:
      B = np.sqrt((1./s0)*(1./s1))
      u = t * (1. + 2. * (B-1) * (t-0.5) * (1.-t))
    elif branch == 1:
      u = 0.5*( 1. + np.tanh(delta*(t-0.5)) / np.tanh(0.5*delta) )
    elif branch == 2:
      u = 0.5*( 1. + np.tan(delta*(t-0.5)) / np.tan(0.5*delta) )
    return u / ( A + (1.-A)*u )

  @staticmethod
  def df_two_side(t,s0,s1,delta,branch):
    A   = np.sqrt((1./s0)/(1./s1))
    if branch == 0:
      B = np.sqrt((1./s0)*(1./s1))
      u  = t * (1. + 2. * (B-1) * (t-0.5) * (1.-t))
      du = 6.*(B-1.) * t * (1.-t) - B + 2.
    elif branch == 1:
      u  = 0.5*( 1. + np.tanh(delta*(t-0.5)) / np.tanh(0.5*delta) )
      du = 0.5*( (delta*( 1. - np.tanh(delta*(t-0.5) )**2 ) ) / np.tanh(0.5*delta) )
    elif branch == 2:
      u  = 0.5*( 1. + np.tan(delta*(t-0.5)) / np.tan(0.5*delta) )
      du = 0.5*( (delta*( 1. + np.tan(delta*(t-0.5) )**2 ) ) / np.tan(0.5*delta) )
    dxi_du = 1. / (A - u*(A - 1.)) + (u*(A - 1.)) / (A - u*(A - 1.))**2
    return dxi_du * du

  @staticmethod
  def ddf_two_side(t,s0,s1,delta,branch):
    A   = np.sqrt((1./s0)/(1./s1))
    if branch == 0:
      B = np.sqrt((1./s0)*(1./s1))
      u   = t * (1. + 2. * (B-1) * (t-0.5) * (1.-t))
      du  = 6.*(B-1.) * t * (1.-t) - B + 2.
      ddu = 6. * (B-1.) * (1.-2.*t)
    elif branch == 1:
      u   = 0.5*( 1. + np.tanh(delta*(t-0.5)) / np.tanh(0.5*delta) )
      du  = 0.5*( (delta*( 1. - np.tanh(delta*(t-0.5) )**2 ) ) / np.tanh(0.5*delta) )
      ddu = ( delta**2 * np.tanh(delta*(t-0.5)) * (np.tanh(delta*(t-0.5))**2-1.) ) / np.tanh(0.5*delta)
    elif branch == 2:
      u   = 0.5*( 1. + np.tan(delta*(t-0.5)) / np.tan(0.5*delta) )
      du  = 0.5*( (delta*( 1. + np.tan(delta*(t-0.5) )**2 ) ) / np.tan(0.5*delta) )
      ddu = ( delta**2 * np.tan(delta*(t-0.5)) * (np.tan(delta*(t-0.5))**2+1.)) / np.tan(0.5*delta)
    dxi_du   = 1. / (A - u*(A - 1.)) + (u*(A - 1.)) / (A - u*(A - 1.))**2
    d2xi_du2 = (2.*(A-1.)) / (A - u*(A - 1.))**2 + (2.*u*(A - 1.)**2) / (A - u*(A - 1.))**3
    return du**2 * d2xi_du2 + ddu * dxi_du
    

  @staticmethod
  def vin_sine( y ):
    # Approximately solves the function y = sin(x)/x for x
    if y < 0.26938972:
      return ( PI * (1. + y*(-1. + 
                          y*( 1. +
                          y*(-(1 + PI26) + 
                          y*(6.794732 + 
                          y*(11.726095*y - 13.205501)
                          ))))) )
    else:
      y1 = 1. - y
      return ( np.sqrt(6.*y1)* (1. + 
                          y1 * (0.15 + 
                          y1 * (0.057321429 + 
                          y1 * (0.048774238 + 
                          y1 * (0.075845134*y1 - 0.053337753
                          ))))) )
  @staticmethod
  def vin_sinh( y ):
    if y < 2.7829681:
      y1 = y - 1
      return ( np.sqrt(6.*y1)* ( 1. + 
                          y1 * (-0.15 +
                          y1 * ( 0.057321429 + 
                          y1 * (-0.024907295 + 
                          y1 * (-0.0010794123*y1 + 0.0077424461
                          ))))) )
    else:
      v = np.log(y)
      w = 1./y - 0.028527431
      return ( v + ( 1. + 1./v ) * np.log(2.*v)
                - 0.02041793 + w * ( 0.24902722 + 
                                w * ( 1.9496443 +
                                w * ( 8.56795911*w - 2.6294547
                                ))) )
  @staticmethod
  def vin_side_delta(s,refine=False):
    if abs(s-1.) < STOL:
      branch = 0
      delta  = 0.
    elif s > 1:
      branch = 1
      delta  = vinokur_stretch.vin_sinh( s )
    else:
      branch = 2
      delta  = vinokur_stretch.vin_sine( s )
    if refine: delta = vinokur_stretch.vin_side_delta_refine(s,delta,branch)
    return delta, branch

  @staticmethod
  def vin_side_delta_refine(s,delta,branch):
    if branch==0:
      return 0.
    elif branch==1:
      return root_scalar( lambda z: np.sinh(z)/z - s,
                          x0=delta, 
                          rtol=1e-14,
                          xtol=1e-15,
                          maxiter=200 ).root
    elif branch==2:
      return root_scalar( lambda z: np.sin(z)/z - s,
                          x0=delta, 
                          xtol=1e-15,
                          rtol=1e-14,
                          maxiter=200 ).root

  @staticmethod
  def vin_one_side_delta(s0,refine=False):
    delta, branch = vinokur_stretch.vin_side_delta(s0,refine=refine)
    delta = 0.5*delta
    return delta, branch

  @staticmethod
  def vin_two_side_delta(s0,s1,refine=False):
    B = np.sqrt(s0*s1)
    delta, branch = vinokur_stretch.vin_side_delta(B,refine=refine)
    return delta, branch

if __name__ == "__main__":
  import matplotlib.pyplot as plt
  v = vinokur_stretch(N=11,d0=0.02,d1=0.2,refine=True)
  # v = vinokur_stretch(N=11,d0=0.01,refine=False)

  x = np.linspace(0.,1.,num=11)
  y = v.eval(x)

  ax = plt.gca()
  ax.plot( x, y, color='k' )
  plt.axis('equal')
  
  def format_coord(x, y):
    return f'x={x:1.4f}, y={y:1.4f}'


  ax.format_coord = format_coord
  plt.show(block=False)
  v.deval(0.)
  t = 0