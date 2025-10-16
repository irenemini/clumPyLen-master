from numba import config, jit, prange
config.NUMBA_THREADING_LAYER_PRIORITY="omp tbb workqueue"
config.THREADING_LAYER = 'threadsafe'
from scipy.special import gammaln
from pyLensLib.gensrc import gensrc
import numpy as np
from math import lgamma
import os

os.environ['OMP_DISPLAY_ENV'] = 'FALSE'

'''
Optimized version of the sersic class using numba. The following functions are numba optimized:
'''
@jit(nopython=True)
def beta(z, w):
    return np.exp(lgamma(z) + lgamma(w) - lgamma(z + w))

# @jit(nopython=True, parallel=True)
# def evalbrightness(px, y1, y2, ys1, ys2, pa, q, sie, re, bn, n):
#     inv_n = 1.0 / n
#     x = np.cos(pa) * (y1 - ys1) + np.sin(pa) * (y2 - ys2)
#     y = -np.sin(pa) * (y1 - ys1) + np.cos(pa) * (y2 - ys2)
#     r = np.hypot(x / q, y)
#     brightness = sie * np.exp(-bn * (np.power(r / re, inv_n) - 1.0)) * px * px
#     return brightness

@jit(nopython=True, parallel=True)
def evalbrightness(px, y1, y2, ys1, ys2, pa, q, sie, re, bn, n):
    inv_n = 1.0 / n
    cos_pa = np.cos(pa)
    sin_pa = np.sin(pa)
    brightness = np.empty_like(y1)
    for i in prange(y1.shape[0]):
        for j in prange(y1.shape[1]):
            x = cos_pa * (y1[i, j] - ys1) + sin_pa * (y2[i, j] - ys2)
            y = -sin_pa * (y1[i, j] - ys1) + cos_pa * (y2[i, j] - ys2)
            r = np.hypot(x / q, y)
            brightness[i, j] = sie * np.exp(-bn * (np.power(r / re, inv_n) - 1.0)) * px * px
    return brightness

'''
The sersic class is defined as follows:
'''

class sersic(gensrc):

    def __init__(self, size=100.0, Npix=100, gl=None, sizex=None, sizey=None,
                 pcx=None, pcy=None, mask=None, save_unlensed=False, size_unlensed=100,
                 y1_unlensed=0.0, y2_unlensed=0.0, npix_unlensed=100, save_unlensed_recenter=False, rmaxf=100,
                 **kwargs):
        ''''
        Set up the sersic source:
        :param size: size of the image in arcsec
        :param Npix: number of pixels
        :param gl: instance of the lens class
        :param sizex: size in x
        :param sizey: size in y
        :param pcx: pixel coordinates in x
        :param pcy: pixel coordinates in y
        :param mask: mask
        :param save_unlensed: save unlensed image
        :param size_unlensed: size of the unlensed image
        :param y1_unlensed: y1 position of the unlensed image
        :param y2_unlensed: y2 position of the unlensed image
        :param npix_unlensed: number of pixels in the unlensed image
        :param save_unlensed_recenter: recenter the unlensed image
        :param rmaxf: maximum radius [not used in this implementation of the sersic class. Only left to guarantee compatibility with the sersic class in sersic.py]
        :param kwargs: keyword arguments
        '''
        super().__init__()
        if ('n' in kwargs):
            self.n = kwargs['n']
        else:
            self.n = 4

        if ('re' in kwargs):
            self.re = kwargs['re']
        else:
            self.re = 5.0

        if ('q' in kwargs):
            self.q = kwargs['q']
        else:
            self.q = 1.0

        if ('pa' in kwargs):
            self.pa = kwargs['pa']
        else:
            self.pa = 0.0

        if ('ys1' in kwargs):
            self.ys1 = kwargs['ys1']
        else:
            self.ys1 = 0.0

        if ('ys2' in kwargs):
            self.ys2 = kwargs['ys2']
        else:
            self.ys2 = 0.0

        if ('c' in kwargs):
            self.c = kwargs['c']
        else:
            self.c = 0.0

        if ('flux' in kwargs):
            self.flux = kwargs['flux']
        else:
            self.flux = 100.0

        if ('zs' in kwargs):
            self.zs = kwargs['zs']
        else:
            self.zs = 1.0


        if gl != None:
            if self.zs != gl.zs:
                if self.zs > gl.zl:
                    ds = gl.co.angular_diameter_distance(self.zs).value
                    dls = gl.co.angular_diameter_distance_z1z2(gl.zl,self.zs).value
                    self.rescf=dls/ds*gl.ds/gl.dls
                else:
                    self.rescf = 0.0
            else:
                self.rescf=1.0
        else:
            self.rescf=1.0

        self.df = gl
        self.bn = 1.992 * self.n - 0.3271

        self.mask = mask
        self.save_unlensed = save_unlensed

        # define the pixel coordinates
        if pcx is not None or pcy is not None:
            self.Nx = len(pcx)
            self.Ny = len(pcy)
            self.sizex = np.max(pcx)-np.min(pcx)
            self.sizey = np.max(pcy)-np.min(pcy)
            if np.round((pcx[1]-pcx[0]),6) != np.round((pcy[1]-pcy[0]),6):
                raise Exception('Pixels of pcx and pcy must have the same dimension')

        elif sizex is not None or sizey is not None:
            self.N = Npix
            pcx = np.linspace(sizex[0], sizex[1], self.N)
            pcy = np.linspace(sizey[0], sizey[1], self.N)
            self.pcx = pcx
            self.pcy = pcy
            self.Nx = len(pcx)
            self.Ny = len(pcx)
            self.sizex = np.max(pcx)-np.min(pcx)
            self.sizey = np.max(pcy)-np.min(pcy)

        else:
            self.size = size
            self.N = Npix
            pcx = np.linspace(-self.size / 2.0, self.size / 2.0, self.N)
            pcy = np.linspace(-self.size / 2.0, self.size / 2.0, self.N)
            self.Nx = Npix
            self.Ny = Npix
            self.sizex = float(size)
            self.sizey = float(size)


        self.x1, self.x2 = np.meshgrid(pcx, pcy)

        if mask is not None:
            image_mask = np.full(self.x1.shape,np.nan)
            self.x1, self.x2 = self.x1[self.mask], self.x2[self.mask]

        if self.df != None:
            y1, y2 = self.ray_trace()
        else:
            y1, y2 = self.x1, self.x2

        self.y1 = y1
        self.y2 = y2

        self.image = self.brightness(y1, y2, rmaxf)
        
        if (save_unlensed):
            if save_unlensed_recenter:
                self.y1_unl = y1_unlensed
                self.y2_unl = y2_unlensed
                self.size_unl = size_unlensed
                self.npix_unl = npix_unlensed
                x1_ = np.linspace(self.y1_unl - self.size_unl/2., self.y1_unl + self.size_unl/2., self.npix_unl)
                x2_ = np.linspace(self.y2_unl - self.size_unl/2., self.y2_unl + self.size_unl/2., self.npix_unl)

                self.x1_, self.x2_ = np.meshgrid(x1_, x2_)
                self.image_unlensed = self.brightness(self.x1_, self.x2_, rmaxf=rmaxf)
            else:
                self.image_unlensed = self.brightness(self.x1, self.x2, rmaxf=rmaxf)

        if self.mask is not None:
            image_mask[self.mask] = self.image
            self.image = image_mask

    def brightness(self, y1, y2, rmaxf):
        ''''
        Evaluate the brightness of the source
        :param y1: y1 position
        '''
        px = self.sizex / (self.Nx - 1)
        brightness = evalbrightness(px,y1,y2,self.ys1,self.ys2,self.pa,self.q,self.sie(),self.re,self.bn,self.n)
        return brightness

    def sie(self):
        ''''
        Evaluate the surface brightness at the effective radius
        '''
        return self.flux/(2.0*np.pi*self.re**2*np.exp(self.bn)*self.n*
                          self.bn**(-2.0*self.n)*np.exp(gammaln(2.0*self.n))*self.q)*self.rfun()
    def rfun(self):
        ''''
        Evaluate the r function
        '''
        return np.pi*(self.c+2.0)/4.0/beta(1./(self.c+2.0),1.+1./(self.c+2.0))


