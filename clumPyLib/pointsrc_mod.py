from pyLensLib.gensrc import gensrc
import numpy as np
from scipy.ndimage import map_coordinates


class pointsrc(gensrc):

    def __init__(self, size=100.0, sizex=None, sizey=None, Npix=100, gl=None,
                 save_unlensed=False, use_lenstronomy=False,  refine=False, positions_only=False, **kwargs):
        super().__init__()
        if ('ys1' in kwargs):
            self.ys1 = kwargs['ys1']
        else:
            self.ys1 = 0.0

        if ('ys2' in kwargs):
            self.ys2 = kwargs['ys2']
        else:
            self.ys2 = 0.0

        if ('flux' in kwargs):
            self.flux = kwargs['flux']
        else:
            self.flux = 100.0

        if ('zs' in kwargs):
            self.zs = kwargs['zs']
        else:
            self.zs = 1.0
        
        self.refine = refine
        self.positions_only = positions_only

        self.rescf = 1.0
        if gl != None:
            if self.zs != gl.zs:
                if self.zs > gl.zl:
                    ds = gl.co.angular_diameter_distance(self.zs).value
                    dls = gl.co.angular_diameter_distance_z1z2(gl.zl,self.zs).value
                    self.rescf=dls/ds*gl.ds/gl.dls
                else:
                    self.rescf = 0.0

        self.N = Npix
        self.df = gl
        self.sizex = sizex
        self.sizey = sizey

        # define the pixel coordinates
        
        self.size = float(size)
        self.center_frame = [0., 0.]
        self.pixel = self.size / (self.N-1)

        if not self.positions_only:
            pcx = np.linspace(-self.size / 2.0, self.size / 2.0, self.N)
            pcy = np.linspace(-self.size / 2.0, self.size / 2.0, self.N)
            self.x1, self.x2 = np.meshgrid(pcx, pcy)
            
        if self.positions_only:
            if self.df is None:
                raise ValueError("positions_only requires a lens model")

            if self.sizex is not None or self.sizey is not None:
                raise ValueError("positions_only does not support patch masks")

            self.xi1, self.xi2, self.mui, self.mui_tg = self.find_images()
            return

        if self.df == None: # NO LENS
            self.image = self.brightness(self.ys1,self.ys2)
            if(save_unlensed):
                self.image_unlensed = self.image
        else:               # LENS
            if(save_unlensed):
                self.image_unlensed = self.brightness(self.ys1,self.ys2)
            self.image = np.zeros((self.N, self.N))
            if use_lenstronomy:
                self.xi1, self.xi2, self.mui = self.find_images_lenstronomy()
            else:
                self.xi1, self.xi2, self.mui, self.mui_tg = self.find_images()

            for i in range(len(self.xi1)):
                image_tmp = self.brightness(self.xi1[i],self.xi2[i], self.mui[i])
                self.image=self.image+image_tmp.copy()


    def brightness(self,ys1,ys2,mu=1.0):
        # convert image positions with respect to the deflector center into 
        # image positions with respect to the image center
        #print (self.center_frame)
        ys1 = ys1 - self.center_frame[0]
        ys2 = ys2 - self.center_frame[1]

        pix = self.pixel   # LB: this is already defined above as self.pixel...

        px = int(np.rint(ys1/pix + (self.N-1)/2.))
        py = int(np.rint(ys2/pix + (self.N-1)/2.))
        brightness=np.zeros((self.N,self.N))
        if ((px >= 0) & (px<self.N) & (py >= 0) & (py < self.N)):
            brightness[py,px]=self.flux*abs(mu)
        return (brightness)

    '''
    Find the images of a source at (ys1,ys2) by mapping triangles on the lens plane into
    triangles in the source plane. Then search for the triangles which contain the source. 
    The image position is then computed by weighing with the distance from the vertices of the 
    triangle on the lens plane
    '''

    def find_images(self):
        import time
        t_start = time.perf_counter()
        # map the source position in pixels onto the deflector grid
        #y1s = (self.ys1 + self.df.size / 2.0) / self.df.grid_pixel
        #y2s = (self.ys2 + self.df.size / 2.0) / self.df.grid_pixel
        y1s = self.ys1/self.df.pixel_scale + (len(self.df.thetax)-1) / 2.0
        y2s = self.ys2/self.df.pixel_scale + (len(self.df.thetay)-1) / 2.0


        cache = getattr(self.df, "_pointsrc_ray_cache", None)

        if cache is None or cache["rescf"] != self.rescf:

            y1 = self.df.theta1 - self.df.a1*self.rescf
            y2 = self.df.theta2 - self.df.a2*self.rescf

            xray = y1 / self.df.pixel_scale + (len(self.df.thetax)-1) / 2.0
            yray = y2 / self.df.pixel_scale + (len(self.df.thetay)-1) / 2.0

            xray1 = np.roll(xray, 1, axis=1)
            xray2 = np.roll(xray1, 1, axis=0)
            xray3 = np.roll(xray2, -1, axis=1)

            yray1 = np.roll(yray, 1, axis=1)
            yray2 = np.roll(yray1, 1, axis=0)
            yray3 = np.roll(yray2, -1, axis=1)

            cache = {
                "rescf": self.rescf,
                "maps": (xray, yray, xray1, xray2, xray3,
                         yray1, yray2, yray3)
            }

            self.df._pointsrc_ray_cache = cache

        xray, yray, xray1, xray2, xray3, yray1, yray2, yray3 = cache["maps"]
        
        patch_mask = None

        if self.sizex is not None and self.sizey is not None:

            # Use the lens-plane grid, in arcseconds
            x_grid = self.df.theta1
            y_grid = self.df.theta2

            patch_mask = (
                (x_grid >= self.sizex[0]) & (x_grid < self.sizex[1]) &
                (y_grid >= self.sizey[0]) & (y_grid < self.sizey[1])
            )

        """
        For each pixel on the LENS plane, build two triangles. By means of 
        ray-tracing these are mapped onto the source plane into other two 
        triangles. Compute the distances of the vertices of the triangles on 
        the SOURCE plane from the source and check using cross-products if the
        source is inside one of the two triangles.
        """
        # l1=((yray1-yray2)*(ys1-xray2)+(xray2-xray1)*(ys2-yray2))/((yray1-yray2)*(xray-xray2)+(xray2-xray1)*(yray-yray2))

        x1 = y1s - xray
        y1_ = y2s - yray

        x2 = y1s - xray1
        y2_ = y2s - yray1

        x3 = y1s - xray2
        y3 = y2s - yray2

        x4 = y1s - xray3
        y4 = y2s - yray3

        prod12 = x1 * y2_ - x2 * y1_
        prod23 = x2 * y3 - x3 * y2_
        prod31 = x3 * y1_ - x1 * y3
        prod13 = -prod31
        prod34 = x3 * y4 - x4 * y3
        prod41 = x4 * y1_ - x1 * y4
        
        mask1 = (np.sign(prod12) == np.sign(prod23)) & (np.sign(prod23) == np.sign(prod31))
        mask2 = (np.sign(prod13) == np.sign(prod34)) & (np.sign(prod34) == np.sign(prod41))
        
        # Store both triangle types independently
        image = np.zeros_like(xray, dtype=np.uint8)
        image[mask1] |= 1
        image[mask2] |= 2
        
        if patch_mask is not None:
            image = image * patch_mask.astype(np.uint8)

        xi_all, yi_all = [], []

        for typ in [1, 2]:
            y_idx, x_idx = np.where((image & typ) != 0)
            # Filter out invalid or edge pixels
            valid = (x_idx > 0) & (y_idx > 0)
            x = x_idx[valid]
            y = y_idx[valid]

            if x.size == 0:
                continue

            if typ == 1:
                dx = np.array([x1[y, x], x2[y, x], x3[y, x]])
                dy = np.array([y1_[y, x], y2_[y, x], y3[y, x]])
            else:
                dx = np.array([x1[y, x], x3[y, x], x4[y, x]])
                dy = np.array([y1_[y, x], y3[y, x], y4[y, x]])

            # Compute weights based on distances
            w = 1. / np.sqrt(dx ** 2 + dy ** 2 + 1e-12)

            # Refine image positions using weighted triangle vertex average
            xi_ref, yi_ref = self.refineImagePositions(x, y, w, typ)
            #xi_all.append(xi_ref-1)
            #yi_all.append(yi_ref-1)
            xi_all.append(xi_ref)
            yi_all.append(yi_ref)

        if not xi_all:
            return np.array([]), np.array([]), np.array([]), np.array([])

        # Concatenate image positions
        xi = np.concatenate(xi_all)
        yi = np.concatenate(yi_all)

        # Newton-Raphson refinement (in pixel coordinates)
        #print("Before Newton:")
        #for i in range(len(xi)):
        #    print(f"({xi[i]:.5f}, {yi[i]:.5f})")


        # Refine one representative per cluster

        if self.refine:
            xi, yi = self.refineImages_Hybrid(xi, yi)


        #print("After Newton:")
        #for i in range(len(xi)):
        #    print(f"({xi[i]:.5f}, {yi[i]:.5f})")

        # Compute magnification at final positions
        mui = self.mu_image(xi, yi)
        mui_tg = self.mu_tang(xi, yi)
        
        xi = (xi - (len(self.df.thetax)-1) / 2.0) * self.df.pixel_scale
        yi = (yi - (len(self.df.thetay)-1) / 2.0) * self.df.pixel_scale
        return (xi, yi, mui, mui_tg)

    def refineImagePositions(self, x, y, w, typ):
        """Image positions are computed as weighted means of the positions
        of the triangle vertices. The weights are the distances between the
        vertices mapped onto the source plane, and the source position."""

        if typ == 1:
            # Triangle 1: vertices 1, 2, 3
            xp = np.array([x, x - 1, x - 1])
            yp = np.array([y, y, y - 1])
        else:
            # Triangle 2: vertices 1, 3, 4
            xp = np.array([x, x - 1, x])
            yp = np.array([y, y - 1, y - 1])
            
        denom = np.sum(1. / w, axis=0)
        xi = np.sum(xp / w, axis=0) / denom
        yi = np.sum(yp / w, axis=0) / denom
    
        return xi, yi
        
    def find_images_lenstronomy(self):
        """
        Find image positions using the lenstronomy package.

        Returns:
            tuple: Arrays of image x positions, y positions, and magnifications.
        """
        from lenstronomy.LensModel.lens_model import LensModel
        from lenstronomy.Util import util
        from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
        import lenstronomy.Util.simulation_util as sim_util
        from lenstronomy.Data.imaging_data import ImageData

        if self.df == None:
            return (self.ys1, self.ys2, 1.0)

        # define a lenstronomy LensModel using the deflector deflection angles
        numPix = self.df.thetax.shape[0]
        deltaPix = self.df.pixel_scale
        x_grid_interp, y_grid_interp = util.make_grid(numPix, deltaPix)

        lens_model_interp = LensModel(lens_model_list=['INTERPOL'])
        x_axes, y_axes = util.get_axes(x_grid_interp, y_grid_interp)
        kwargs_interp = [{'grid_interp_x': x_axes, 'grid_interp_y': y_axes,
                          'f_': self.df.pot,
                          'f_x': self.df.a1,
                          'f_y': self.df.a2}
                         ]
        # set up a grid for the solver
        solver = LensEquationSolver(lens_model_interp)
        kwargs_data = sim_util.data_configure_simple(
            numPix,
            deltaPix,
            center_ra=0.0,
            center_dec=0.0,
            inverse=False,
        )
        pixel_grid = ImageData(**kwargs_data)
        kwargs_solver = {}

        # solve the lens equation to find the image positions
        xi, yi = solver.image_position_from_source(
            self.ys1,
            self.ys2,
            kwargs_interp,
            search_window=np.max(pixel_grid.width),
            min_distance=pixel_grid.pixel_width,
            solver='lenstronomy',
            **kwargs_solver,
        )

        # find the magnification of the images
        mui = lens_model_interp.magnification(xi, yi, kwargs_interp)
        return xi, yi, mui

    def mu_image(self,xi1,xi2):
        kappa = self.df.ka * self.rescf
        gamma1 = self.df.g1 * self.rescf
        gamma2 = self.df.g2 * self.rescf

        detA = (1.0 - kappa)**2 - gamma1**2 - gamma2**2

        mu = map_coordinates(
            detA, [xi2, xi1], order=1, prefilter=True
        )

        return 1.0 / mu

    def mu_tang(self,xi1,xi2):
        kappa = self.df.ka * self.rescf
        gamma1 = self.df.g1 * self.rescf
        gamma2 = self.df.g2 * self.rescf

        lambda_t = 1.0 - kappa - np.sqrt(gamma1**2 + gamma2**2)

        mu_t = map_coordinates(
            lambda_t, [xi2, xi1], order=1, prefilter=True
        )

        return 1.0 / mu_t
        
    def refineImages_Hybrid(self, xi, yi, n_iter=500, tol=1e-2):
        """
        Refine image positions using Newton-Raphson for positive magnification and residual minimization for saddle-point images.

        Args:
            xi, yi (array): Initial image positions.
            n_iter (int): Maximum number of iterations.
            tol (float): Tolerance for convergence.

        Returns:
            tuple: Refined x and y positions.
        """
        """
        Refine image positions using:
        - Newton-Raphson for images with positive magnification
        - Residual minimization for saddle-point (negative magnification) images
        """
        from scipy.optimize import minimize

        y1s_pix = self.ys1 / self.df.pixel_scale + (len(self.df.thetax) - 1) / 2.0
        y2s_pix = self.ys2 / self.df.pixel_scale + (len(self.df.thetay) - 1) / 2.0

        xi_refined = []
        yi_refined = []

        mu = self.mu_image(xi, yi)

        for i in range(len(xi)):
            x0, y0 = xi[i], yi[i]
            mu_i = mu[i]

            if mu_i > 0.0 and abs(mu_i) > 1e-3:
                # ✅ Newton-Raphson for positive magnification
                xi_i, yi_i = x0, y0
                step_factor = 0.1
                for _ in range(n_iter):
                    coords = np.array([[yi_i], [xi_i]])
                    alpha1 = map_coordinates(self.df.a1 / self.df.pixel_scale, coords, order=1, mode='nearest')[0]
                    alpha2 = map_coordinates(self.df.a2 / self.df.pixel_scale, coords, order=1, mode='nearest')[0]

                    f1 = xi_i - alpha1 - y1s_pix
                    f2 = yi_i - alpha2 - y2s_pix

                    eps = 1e-3
                    #eps = 0.5 * self.df.pixel_scale
                    d_alpha1_dx = (map_coordinates(self.df.a1 / self.df.pixel_scale, [[yi_i], [xi_i + eps]], order=1)[
                                       0] -
                                   map_coordinates(self.df.a1 / self.df.pixel_scale, [[yi_i], [xi_i - eps]], order=1)[
                                       0]) / (2 * eps)
                    d_alpha1_dy = (map_coordinates(self.df.a1 / self.df.pixel_scale, [[yi_i + eps], [xi_i]], order=1)[
                                       0] -
                                   map_coordinates(self.df.a1 / self.df.pixel_scale, [[yi_i - eps], [xi_i]], order=1)[
                                       0]) / (2 * eps)
                    d_alpha2_dx = (map_coordinates(self.df.a2 / self.df.pixel_scale, [[yi_i], [xi_i + eps]], order=1)[
                                       0] -
                                   map_coordinates(self.df.a2 / self.df.pixel_scale, [[yi_i], [xi_i - eps]], order=1)[
                                       0]) / (2 * eps)
                    d_alpha2_dy = (map_coordinates(self.df.a2 / self.df.pixel_scale, [[yi_i + eps], [xi_i]], order=1)[
                                       0] -
                                   map_coordinates(self.df.a2 / self.df.pixel_scale, [[yi_i - eps], [xi_i]], order=1)[
                                       0]) / (2 * eps)

                    detJ = (1 - d_alpha1_dx) * (1 - d_alpha2_dy) - d_alpha1_dy * d_alpha2_dx
                    if abs(detJ) < 1e-12:
                        break

                    dxi = ((1 - d_alpha2_dy) * f1 + d_alpha1_dy * f2) / detJ
                    dyi = (d_alpha2_dx * f1 + (1 - d_alpha1_dx) * f2) / detJ

                    xi_i -= step_factor * dxi
                    yi_i -= step_factor * dyi

                    if np.sqrt(dxi ** 2 + dyi ** 2) < tol:
                        break
                if _ == n_iter -1:
                    print(f'Warning: maximum number of iterations reached: {_} {np.sqrt(dxi ** 2 + dyi ** 2)}')


                    def residual(pos):
                        tx, ty = pos
                        alpha1 = \
                        map_coordinates(self.df.a1 / self.df.pixel_scale, [[ty], [tx]], order=1, mode='nearest')[0]
                        alpha2 = \
                        map_coordinates(self.df.a2 / self.df.pixel_scale, [[ty], [tx]], order=1, mode='nearest')[0]
                        r1 = tx - alpha1 - y1s_pix
                        r2 = ty - alpha2 - y2s_pix
                        return r1 ** 2 + r2 ** 2

                    res = minimize(
                        residual,
                        x0=[x0, y0],
                        method='L-BFGS-B',
                        bounds=[(0, self.df.a1.shape[1] - 1), (0, self.df.a1.shape[0] - 1)],
                        options={'ftol': tol}
                    )
                    xi_refined.append(res.x[0])
                    yi_refined.append(res.x[1])
                    print(f'Residuals: ({f1:.5f}, {f2:.5f}) pixels... switching to residual minim... found ({res.x[0]},{res.x[1]}) with residual: {res.fun}.')

                    #print(f'Residuals: ({f1:.5f}, {f2:.5f}) pixels, reverting to initial guess ({x0},{y0}).')
                    #xi_refined.append(x0)
                    #yi_refined.append(y0)
                else:
                    xi_refined.append(xi_i)
                    yi_refined.append(yi_i)

            else:
                # ❗ Fallback: residual minimization for saddle-point or near-critical images
                def residual(pos):
                    tx, ty = pos
                    alpha1 = map_coordinates(self.df.a1 / self.df.pixel_scale, [[ty], [tx]], order=1, mode='nearest')[0]
                    alpha2 = map_coordinates(self.df.a2 / self.df.pixel_scale, [[ty], [tx]], order=1, mode='nearest')[0]
                    r1 = tx - alpha1 - y1s_pix
                    r2 = ty - alpha2 - y2s_pix
                    return r1 ** 2 + r2 ** 2

                res = minimize(
                    residual,
                    x0=[x0, y0],
                    method='L-BFGS-B',
                    bounds=[(0, self.df.a1.shape[1] - 1), (0, self.df.a1.shape[0] - 1)],
                    options={'ftol': tol}
                )
                xi_refined.append(res.x[0])
                yi_refined.append(res.x[1])
                #print ('Saddle-point or near-critical image refined:', res.x[0], res.x[1], 'with residual:', res.fun)

        return np.array(xi_refined), np.array(yi_refined)

