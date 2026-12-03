import numpy as np
from astropy.convolution import convolve_fft
from scipy.signal import fftconvolve
from scipy.ndimage import zoom, map_coordinates


class observation:
    """
    Simulate observational effects on astronomical images, including photon noise, background noise, and PSF convolution.
    """

    def __init__(self, size=100, Npix=100, zp=24.0, texp=2000, bkg=None, bkg_counts_in=False, mlim=None, rap=None, sn=None, shape=None):
        """
        Initialize the observational configuration.

        Args:
            size (float): Image size in arcsec.
            Npix (int): Number of pixels along each image axis.
            zp (float): Photometric zero point.
            texp (float): Exposure time in seconds.
            bkg (float, optional): Background surface brightness in mag/arcsec^2 or count rate per pixel.
            bkg_counts_in (bool): If True, bkg is expressed in counts/s/pixel.
            mlim (float, optional): Limiting magnitude.
            rap (float, optional): Aperture radius in arcsec.
            sn (float, optional): Target signal-to-noise ratio.
        """

        self.initialized = True
        self.zp = zp
        self.texp = texp
        self.bkg = bkg
        self.noise_init = False
        self.size = size
        self.npix = Npix
        self.pixel = self.size / (self.npix-1)
        self.shape = (Npix, Npix) if shape is None else tuple(shape)
        if bkg is not None:
            if bkg_counts_in:
                self.bkg_counts = self.bkg
            else:
                self.bkg_counts = self.mag2counts(self.bkg) * (self.pixel) ** 2
        elif rap is not None and sn is not None and mlim is not None:
            # in this case, the background level is computed based on the desired signal-to-noise ratio for a point source of mag mlim in a circular aperture of radius rap.
            self.bkg_counts = self.computeBackground(mlim=mlim,rap=rap,sn=sn)
        else:
            self.bkg_counts = 0.0

    def mag2counts(self, mag_in):
        """
        Convert magnitude to count rate using the photometric zero point.
        """
        return 10 ** (-0.4 * (mag_in - self.zp))

    def counts2mag(self, cnt):
        """
        Convert positive count rates to magnitudes using the photometric zero point.
        """
        return -2.5 * np.log10(cnt) + self.zp

    def makeNoise(self, image, gaussian = False):
        """
        Generate a zero-mean noise realization from an input image, including source and background photon noise.

        Args:
            image (ndarray): Input image in counts/s/pixel.
            gaussian (bool): If True, use the Gaussian approximation of Poisson noise.

        Returns:
            ndarray: Noise map in counts/s/pixel.
        """
        if image.shape != self.shape:
            raise ValueError(
                "Image dimensions do not match the observation setup."
            )

        if gaussian:
            sigma = np.sqrt(np.abs(image + self.bkg_counts)*self.texp)
            nx, ny = np.shape(image)
            return np.random.randn(nx,ny) * sigma / self.texp
        else:
            return (np.random.poisson((image + self.bkg_counts) * self.texp, image.shape) / self.texp) \
               - (image + self.bkg_counts)

    def convolve_psf(self, image, psf_image, psf_scale):
        """
        Resample a PSF onto the observation grid and convolve it
        with the input image using FFT convolution.

        Args:
            image (ndarray): Input image.
            psf_image (ndarray): Input PSF image.
            psf_scale (float): Original PSF pixel scale in arcsec/pixel.

        Returns:
            ndarray: PSF-convolved image.
        """

        ny, nx = self.shape

        theta_x = np.linspace(-(nx - 1) * self.pixel / 2, (nx - 1) * self.pixel / 2, nx)

        theta_y = np.linspace(-(ny - 1) * self.pixel / 2, (ny - 1) * self.pixel / 2, ny)

        x, y = np.meshgrid(theta_x, theta_y)
        size_psf = psf_image.shape[0] * psf_scale
        x1pix = (x + size_psf / 2.0) / psf_scale
        x2pix = (y + size_psf / 2.0) / psf_scale
        resc_psf_image = map_coordinates(psf_image, [x2pix, x1pix], order=1, prefilter=True, mode='constant', cval=0.0)
        conv_image = convolve_fft(image, resc_psf_image, normalize_kernel=True, allow_huge=True)
        return conv_image
        
    def convolve_psf2(self, image, psf_image, psf_scale):
        """
        Resample the PSF to the observation pixel scale and convolve it with the input image using scipy.signal.fftconvolve.

        Args:
            image (ndarray): Input image.
            psf_image (ndarray): Input PSF image.
            psf_scale (float): Original PSF pixel scale in arcsec/pixel.

        Returns:
            ndarray: PSF-convolved image.
        """
        scale_factor = psf_scale / self.pixel
        resc_psf_image = zoom(psf_image, scale_factor)
        
        psf_sum = resc_psf_image.sum()

        if not np.isfinite(psf_sum) or psf_sum <= 0:
            raise ValueError("Invalid PSF normalization.")

        resc_psf_image /= psf_sum

        conv_image = fftconvolve(image, resc_psf_image, mode='same')
        return conv_image

    def computeBackground(self, mlim, rap, sn):
        """
        Compute background counts to obtain a SN=sn in apertures of radius rap for magnitude mlim
        :param mlim: magnitude
        :param rap: aperture radius
        :param sn: signal-to-noise
        :return: counts/pixel/s from background
        """
        counts_source = self.mag2counts(mlim)
        area_ap = np.pi*rap**2 # area of the aperture in sq. arcsec
        npix_ap = area_ap/self.pixel**2 # number of pixels in the aperture

        counts_backg = (counts_source**2*self.texp/sn**2-counts_source) / npix_ap
        return counts_backg
