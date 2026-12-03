"""Validate physical declarations and hold operator settings to their units."""

from dataclasses import dataclass
from math import isfinite
import re

import numpy as np


class InputError(ValueError):
    """Input does not contain sufficient calibrated evidence."""


class IntegrityError(RuntimeError):
    """Stored physical evidence differs from its recorded identity."""


class Unavailable(LookupError):
    """The requested record does not exist in this local library."""


def real(value,topic,minimum,maximum):
    if type(value) not in (int,float) or not isfinite(value) or not minimum<=value<=maximum:
        raise InputError(f'{topic} must be between {minimum:g} and {maximum:g}.')
    return float(value)


def integral(value,topic,minimum,maximum):
    if type(value) is not int or not minimum<=value<=maximum:
        raise InputError(f'{topic} must be an integer between {minimum} and {maximum}.')
    return value


def checked(value,topic):
    if type(value) is not bool:
        raise InputError(f'{topic} must be true or false.')
    return value


def text(value,topic,maximum=130):
    if not isinstance(value,str) or not str.strip(value) or len(value)>maximum or any(ord(bit)<32 for bit in value):
        raise InputError(f'{topic} must have 1 to {maximum} visible characters.')
    return value.strip()


def key(value,topic='Identity'):
    value=text(value,topic,72)
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9._-]{0,71}',value):
        raise InputError(f'{topic} needs a letter followed only by letters, digits, dots, underscores or hyphens.')
    return value


def mapping(value,topic):
    if not isinstance(value,dict):
        raise InputError(f'{topic} must be an object.')
    return value


def rows(value,topic,minimum,maximum):
    if not isinstance(value,(tuple,list)) or not minimum<=len(value)<=maximum:
        raise InputError(f'{topic} must contain between {minimum} and {maximum} items.')
    return value


def choose(value,topic,allowed):
    if value not in allowed:
        raise InputError(f'{topic} must be one of {", ".join(map(str,allowed))}.')
    return value


def unique(values,topic):
    if len(set(values))!=len(values):
        raise InputError(f'{topic} includes duplicates.')
    return values


def limits(value,topic,floor,ceiling):
    a,b=rows(value,topic,2,2)
    a=real(a,topic+' start',floor,ceiling)
    b=real(b,topic+' stop',floor,ceiling)
    if a>=b:
        raise InputError(f'{topic} must have an increasing pair of endpoints.')
    return a,b


def quantiles(values,points=(5,50,95)):
    vector=np.asarray(values)
    vector=vector[np.isfinite(vector)]
    return np.percentile(vector,points).tolist() if vector.size else [None]*len(points)


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def complex_pair(values):
    current=np.asarray(values)
    return current.real.tolist(),current.imag.tolist()


def finite_stats(vector):
    values=np.asarray(vector)
    valid=np.isfinite(values)
    entry=values[valid]
    return {'finite':int(valid.sum()),'minimum':float(entry.min()) if entry.size else None,
            'maximum':float(entry.max()) if entry.size else None,
            'p05_p50_p95':quantiles(entry),'rms':float(np.sqrt(np.mean(entry**2))) if entry.size else None}


@dataclass(frozen=True)
class Rectangle:
    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def read(cls,value,limits_xy,*,default=None):
        (a,b),(c,d)=limits_xy
        base=[a,c,b,d] if value is None and default is None else default if value is None else value
        left,top,right,bottom=rows(base,'Physical rectangle [x0,y0,x1,y1]',4,4)
        left,right=limits([left,right],'Physical x interval in mm',a,b)
        top,bottom=limits([top,bottom],'Physical y interval in mm',c,d)
        return cls(left,top,right,bottom)

    def contains(self,positions):
        xy=np.asarray(positions)
        return ((xy[...,0]>=self.left)&(xy[...,0]<=self.right)&
                (xy[...,1]>=self.top)&(xy[...,1]<=self.bottom))

    def public(self):
        return [self.left,self.top,self.right,self.bottom]


@dataclass(frozen=True)
class Disk:
    x: float
    y: float
    radius: float

    @classmethod
    def read(cls,value,limits_xy,max_radius):
        candidate=rows(value,'Physical disk [x,y,radius]',3,3)
        (a,b),(c,d)=limits_xy
        return cls(real(candidate[0],'Disk centre x',a,b),real(candidate[1],'Disk centre y',c,d),
                   real(candidate[2],'Disk radius in mm',.04,max_radius))

    def contains(self,positions):
        return (positions[...,0]-self.x)**2+(positions[...,1]-self.y)**2<=self.radius**2

    def public(self):
        return [self.x,self.y,self.radius]
