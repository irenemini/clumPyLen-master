import numpy as np
from scipy.ndimage import gaussian_filter

class spiral:
    """
    Add a spiral structure to an exponential disc. The class implements
    the model of Metcalf et al. (2019), Eq. 2
    """
    def __init__(self, se, A, Na, Phid, alpha, phi, z0=0.05):
        """
        Initialize an instance of a spiral structure to be added to
        the Sersic model se
        :param se: input Sersic model (should be an exponential disc, seen face-on)
        :param A: amplitude
        :param Na: number of spiral arms
        :param Phid: disc phase
        :param alpha: looping parameter
        :param phi: inclination angle (0=face-on, pi/2=edge-on)
        :param z0: Gaussian smoothing scale in arcsec
        """
        self.se = se
        self.A = A
        self.Na = Na
        self.Phid = Phid
        self.alpha = alpha
        self.phi = phi
        self.z0 = z0
        # some checks on se
        if self.se.n != 1.0:
            print('WARNING: the disc should have an exponential behaviour')
        if self.se.q != 1.0:
            print('WARNING: The sersic model is not circular! Setting q=1')
            print('Use parameter phi to change the projected galaxy ellipticity')
            self.se.q = 1.0

    def phir(self, r):
        """
        Modified phase at distance r
        :param r:
        :return: modified phase
        """
        return self.alpha * np.log(2 * r / self.se.re) + self.Phid

    def spiral_modifier(self, r, theta):
        """
        Multiplicative factor to add a spiral structure to the disc
        :param r: distance from center
        :param theta: polar angle
        :return: disc modifier
        """
        return 1.0 + self.A * np.cos(self.Na * theta + self.phir(r))

    def brightness_lens(self):
        """
        Add spiral structure to the smooth disc
        :return: image including spiral structure (conserving flux)
        """
        px = self.se.sizex / (self.se.Nx - 1)
        x = np.cos(self.se.pa) * (self.se.y1 - self.se.ys1) + np.sin(self.se.pa) * (self.se.y2 - self.se.ys2)
        y = (-np.sin(self.se.pa) * (self.se.y1 - self.se.ys1) + np.cos(self.se.pa) *
             (self.se.y2 - self.se.ys2)) / (np.cos(self.phi) + 1.e-2)
        r = np.sqrt(x ** 2 + y ** 2)
        theta = np.arctan2(y, x)

        s = self.spiral_modifier(r, theta)
        s = (s - np.min(s)) / (np.max(s) - np.min(s))

        se_image = self.se.sie() * np.exp(-self.se.bn * ((r / self.se.re) ** (1.0 / self.se.n) - 1.0)) * px * px

        norm = se_image.sum()

        brightness = se_image * s
        brightness = brightness / np.sum(brightness) * norm
        
        brightness_convolved = gaussian_filter(brightness, self.z0 / px)

        return brightness_convolved
        
    def brightness_unlens(self):
        """
        Add spiral structure to the smooth disc
        :return: image including spiral structure (conserving flux)
        """
        px = self.se.size_unl / (self.se.npix_unl - 1)
        x = np.cos(self.se.pa) * (self.se.x1_ - self.se.ys1) + np.sin(self.se.pa) * (self.se.x2_ - self.se.ys2)
        y = (-np.sin(self.se.pa) * (self.se.x1_ - self.se.ys1) + np.cos(self.se.pa) * (self.se.x2_ - self.se.ys2)) / (np.cos(self.phi) + 1.e-2)
        r = np.sqrt(x ** 2 + y ** 2)
        theta = np.arctan2(y, x)

        s = self.spiral_modifier(r, theta)
        s = (s - np.min(s)) / (np.max(s) - np.min(s))

        se_image = self.se.sie() * np.exp(-self.se.bn * ((r / self.se.re) ** (1.0 / self.se.n) - 1.0)) * px * px

        norm = se_image.sum()

        brightness = se_image * s
        brightness = brightness / np.sum(brightness) * norm
        
        brightness_convolved = gaussian_filter(brightness, self.z0 / px)

        return brightness_convolved
