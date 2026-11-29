"""Opt-in quantile-grid evaluation; no change to registered estimators."""
import math
from dataclasses import dataclass
import numpy as np
from .distributions import BoundedDistribution
from .scaling import QuantileGridLaw


def tail_resolved_probabilities():
    """Construct a probability grid refined near both tails.

    Returns
    -------
    ndarray
        Unique ordered probabilities spanning [0, 1].
    """
    tail=np.geomspace(1e-12,.01,101)
    return np.unique(np.r_[np.linspace(0,1,2001),tail,1-tail])


def source_resolved_probabilities(laws):
    """Resolve continuous tails at mixture cutoffs and empirical quantile steps.

    Parameters
    ----------
    laws : sequence of fitted laws
        Source laws whose atoms and quantile knots define the grid.

    Returns
    -------
    ndarray
        Ordered source-resolved probabilities.
    """
    pieces=[tail_resolved_probabilities()]
    tail=np.geomspace(1e-12,.01,101)
    for law in laws:
        saved=law.to_dict() if hasattr(law,'to_dict') else {}
        r=saved.get('record',{})
        if r.get('kind')=='empirical':
            cuts=np.arange(1,len(r['samples']))/len(r['samples'])
            pieces.extend([cuts,np.nextafter(cuts,0.),np.nextafter(cuts,1.)])
        else:
            z,o=r.get('zero_mass',0.),r.get('one_mass',0.);w=1-z-o
            cuts=np.array([z,1-o]);inside=cuts[(cuts>0)&(cuts<1)]
            pieces.extend([cuts,np.nextafter(inside,0.),np.nextafter(inside,1.),z+w*tail,z+w*(1-tail)])
            if r.get('kind')=='kde':
                cdf=np.asarray(r['cdf']);knots=z+w*cdf
                plateau=knots[:-1][np.diff(cdf)==0]
                plateau=np.unique(plateau[(plateau>0)&(plateau<1)])
                pieces.extend([knots,np.nextafter(plateau,0.),np.nextafter(plateau,1.)])
    return np.unique(np.clip(np.concatenate(pieces),0,1))


def grid_quantiles(law,probabilities):
    """Use stable Ola inversion and CDF-consistent empirical step inversion.

    The Ola continuous CDF is monotone. Sixty-four bounded iterations resolve
    the scalar to float64 precision without thousands of scalar root calls.
    Tail probabilities themselves remain limited by CDF floating-point accuracy.
    All other laws retain their native inverse CDF.

    Parameters
    ----------
    law : fitted law
        Frozen distribution with cdf and ppf methods.
    probabilities : array_like
        Finite quantile probabilities in [0, 1].

    Returns
    -------
    ndarray
        Quantile values with the requested probability shape.

    Raises
    ------
    ValueError
        Probabilities must be finite on [0,1].
    """
    q=np.asarray(probabilities,float)
    if not np.isfinite(q).all() or np.any((q<0)|(q>1)):
        raise ValueError('Probabilities must be finite on [0,1]')
    saved=law.to_dict() if hasattr(law,'to_dict') else {}
    r=saved.get('record',{})
    if r.get('kind')=='empirical':
        samples=np.asarray(r['samples'])
        indices=np.searchsorted(np.arange(1,len(samples)+1)/len(samples),q,side='left')
        return samples[np.minimum(indices,len(samples)-1)]
    if saved.get('family')!='ola' or r.get('kind')!='extended_parametric':
        return law.ppf(q)
    z,o=r['zero_mass'],r['one_mass']
    p=np.clip((q-z)/(1-z-o),0,1)
    continuous=BoundedDistribution('ola',tuple(r['fit']['model']['parameters']))
    lo=np.zeros_like(p);hi=np.ones_like(p)
    for _ in range(64):
        mid=(lo+hi)/2
        above=continuous.cdf(mid)>=p
        hi=np.where(above,mid,hi);lo=np.where(above,lo,mid)
    result=np.where(p==0,0.,np.where(p==1,1.,hi))
    return np.where(q<=z,0.,np.where(q>=1-o,1.,result))


def _add_partial(partials,x):
    # Error-free partial summation retains small active densities when much
    # larger interval densities enter and leave the sweep.
    i=0
    for y in partials:
        if abs(x)<abs(y):x,y=y,x
        hi=x+y;lo=y-(hi-x)
        if lo:partials[i]=lo;i+=1
        x=hi
    partials[i:]=[x]


def _prefix(values):
    partials=[];out=[]
    for v in values:
        _add_partial(partials,float(v));out.append(math.fsum(partials))
    return np.array(out)


@dataclass
class RearrangedGridLaw:
    """CDF of clip(phi(U),0,1) for piecewise-linear phi and uniform U.

    This weights each probability interval by its actual width. Sorting values
    at unequally spaced probabilities is not a valid rearrangement.

    Parameters
    ----------
    knots : ndarray
        Increasing error-space knots of the rearranged transport law.
    right_cdf : ndarray
        Right-continuous cumulative probabilities at knots.
    density : ndarray
        Piecewise constant densities between adjacent error-space knots.
    atom_mass : ndarray
        Discrete probability mass at each knot.

    Returns
    -------
    RearrangedGridLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    knots: np.ndarray
    right_cdf: np.ndarray
    density: np.ndarray
    atom_mass: np.ndarray
    support=(0.,1.)
    n_params=None

    @classmethod
    def build(cls,values,probabilities):
        """Construct a mass-preserving distribution from piecewise-linear transport.

        Parameters
        ----------
        values : array_like
            Finite transport quantile values paired with probabilities; may be unordered or outside [0, 1] before rearrangement.
        probabilities : array_like
            Finite quantile probabilities in [0, 1].

        Returns
        -------
        RearrangedGridLaw or QuantileGridLaw
            Clipped transport with interval weights and atoms preserved.

        Raises
        ------
        ValueError
            Finite matched knots and increasing probabilities spanning [0,1] required.
        ArithmeticError
            Negative active density. Transport failed mass conservation.
        """
        v=np.asarray(values,float);p=np.asarray(probabilities,float)
        if v.shape!=p.shape or v.ndim!=1 or len(v)<2 or not np.isfinite(v).all() or not np.isfinite(p).all() or p[0]!=0 or p[-1]!=1 or np.any(np.diff(p)<=0):
            raise ValueError('Finite matched knots and increasing probabilities spanning [0,1] required')
        if np.all(np.diff(v)>=0) and v.min()>=0 and v.max()<=1:
            return QuantileGridLaw(v,p)
        w=np.diff(p);lo=np.minimum(v[:-1],v[1:]);hi=np.maximum(v[:-1],v[1:]);width=hi-lo
        flat=width==0
        z=np.zeros_like(w);o=np.zeros_like(w)
        z[~flat]=w[~flat]*np.clip(-lo[~flat]/width[~flat],0,1)
        o[~flat]=w[~flat]*np.clip((hi[~flat]-1)/width[~flat],0,1)
        mass=np.maximum(0,w-z-o);a=np.clip(lo,0,1);b=np.clip(hi,0,1)
        continuous=(~flat)&(b>a)&(mass>0)
        atoms_x=np.r_[np.clip(v[:-1][flat],0,1),0.,1.]
        atoms_w=np.r_[w[flat],math.fsum(z),math.fsum(o)]
        active_atoms=atoms_w>0
        atoms_x,atoms_w=atoms_x[active_atoms],atoms_w[active_atoms]
        slopes=mass[continuous]/(b[continuous]-a[continuous])
        event_x=np.r_[a[continuous],b[continuous]]
        event_s=np.r_[slopes,-slopes]
        knots=np.unique(np.r_[event_x,atoms_x])
        event_i=np.searchsorted(knots,event_x);order=np.argsort(event_i,kind='stable')
        density=np.zeros(len(knots));partials=[];cursor=0
        for i in range(len(knots)):
            while cursor<len(order) and event_i[order[cursor]]==i:
                _add_partial(partials,float(event_s[order[cursor]]));cursor+=1
            density[i]=math.fsum(partials)
        if np.min(density)<0:raise ArithmeticError('Negative active density')
        atom_mass=np.zeros(len(knots))
        ai=np.searchsorted(knots,atoms_x)
        for i in np.unique(ai):atom_mass[i]=math.fsum(atoms_w[ai==i])
        area=np.r_[0.,density[:-1]*np.diff(knots)]
        right=_prefix(area+atom_mass)
        if abs(right[-1]-1)>1e-10:raise ArithmeticError('Transport failed mass conservation')
        right=np.clip(right,0,1);right[-1]=1.
        return cls(knots,right,density,atom_mass)

    def cdf(self,values):
        """Evaluate the cumulative distribution function.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Cumulative probabilities with the input shape; left limits are supported only where declared.
        """
        x=np.asarray(values,float);idx=np.searchsorted(self.knots,x,side='right')-1
        k=np.clip(idx,0,len(self.knots)-1)
        result=self.right_cdf[k]+self.density[k]*(np.clip(x,self.knots[0],self.knots[-1])-self.knots[k])
        result=np.where(idx<0,0.,np.where(x>=self.knots[-1],1.,result))
        return np.where(np.isnan(x),np.nan,np.clip(result,0,1))

    def ppf(self,probabilities):
        """Evaluate the generalized inverse cumulative distribution.

        Parameters
        ----------
        probabilities : array_like
            Finite quantile probabilities in [0, 1].

        Returns
        -------
        ndarray
            Bounded quantiles with the input probability shape.

        Raises
        ------
        ValueError
            Invalid probabilities.
        """
        p=np.asarray(probabilities,float)
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid probabilities')
        k=np.clip(np.searchsorted(self.right_cdf,p,side='left'),0,len(self.knots)-1)
        left_cdf=self.right_cdf[k]-self.atom_mass[k]
        slope=self.density[np.maximum(k-1,0)]
        distance=np.divide(left_cdf-p,slope,out=np.zeros_like(p),where=(p<left_cdf)&(slope>0)&(k>0))
        result=self.knots[k]-distance
        return np.where(p==0,self.knots[0],np.where(p==1,self.knots[-1],np.clip(result,0,1)))

    def logpdf(self,values):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Log densities; unsupported empirical/grid laws raise a capability error.

        Raises
        ------
        NotImplementedError
            Transport is evaluated through its CDF and quantiles.
        """
        raise NotImplementedError('Transport is evaluated through its CDF and quantiles')


def source_quantile_pair(left,right):
    """Construct numerical knots using exactly two source laws, no held data.

    Parameters
    ----------
    left : fitted law
        Lower-strength source law exposing cdf and ppf.
    right : fitted law
        Upper-strength source law for quantile transport.

    Returns
    -------
    tuple
        Probabilities, left-law quantiles and right-law quantiles.
    """
    p=source_resolved_probabilities([left,right])
    return p,grid_quantiles(left,p),grid_quantiles(right,p)


def transport_from_pair(left,right,fraction,*,prepared=None):
    """Exact ECDF rank transport when possible; otherwise weighted grid transport.

    Parameters
    ----------
    left : fitted law
        Lower-strength source law exposing cdf and ppf.
    right : fitted law
        Upper-strength source law for quantile transport.
    fraction : float
        Finite interpolation coefficient; values outside [0, 1] extrapolate.
    prepared : tuple or None
        Optional precomputed probability grid and two source quantile arrays.

    Returns
    -------
    FittedLaw-like object
        Empirical or weighted-grid law supporting cdf and ppf.

    Raises
    ------
    ValueError
        Finite transport coefficient required.
    """
    if not np.isfinite(fraction):raise ValueError('Finite transport coefficient required')
    a=left.to_dict().get('record',{}) if hasattr(left,'to_dict') else {}
    b=right.to_dict().get('record',{}) if hasattr(right,'to_dict') else {}
    if a.get('kind')==b.get('kind')=='empirical' and len(a['samples'])==len(b['samples']):
        from .api import NoiseModel
        from .registry import RegisteredLaw
        values=np.sort(np.clip((1-fraction)*np.asarray(a['samples'])+fraction*np.asarray(b['samples']),0,1))
        return RegisteredLaw(NoiseModel('empirical',{'kind':'empirical','samples':values.tolist(),'n':len(values),
            'requested_family':'empirical','status':'exact_empirical_quantile_transport'}))
    p,qa,qb=source_quantile_pair(left,right) if prepared is None else prepared
    return RearrangedGridLaw.build((1-fraction)*qa+fraction*qb,p)
