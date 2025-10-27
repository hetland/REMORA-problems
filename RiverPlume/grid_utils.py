import numpy as np
import netCDF4
from datetime import datetime, timedelta

class CGrid(object):
    """Curvilinear Arakawa C-Grid

    The basis for the CGrid class are two arrays defining the verticies of the
    grid in Cartesian (for geographic coordinates, see CGrid_geo). An optional
    mask may be defined on the cell centers. Other Arakawa C-grid properties,
    such as the locations of the cell centers (rho-points), cell edges (u and
    v velocity points), cell widths (dx and dy) and other metrics (angle,
    dmde, and dndx) are all calculated internally from the vertex points.

    Input vertex arrays may be either type np.array or np.ma.MaskedArray. If
    masked arrays are used, the mask will be a combination of the specified
    mask (if given) and the masked locations.

    EXAMPLES:
    --------

    >>> x, y = mgrid[0.0:7.0, 0.0:8.0]
    >>> x = np.ma.masked_where( (x<3) & (y<3), x)
    >>> y = np.ma.MaskedArray(y, x.mask)
    >>> grd = octant.grid.CGrid(x, y)
    >>> print(grd.x_rho)
    [[-- -- -- 0.5 0.5 0.5 0.5]
     [-- -- -- 1.5 1.5 1.5 1.5]
     [-- -- -- 2.5 2.5 2.5 2.5]
     [3.5 3.5 3.5 3.5 3.5 3.5 3.5]
     [4.5 4.5 4.5 4.5 4.5 4.5 4.5]
     [5.5 5.5 5.5 5.5 5.5 5.5 5.5]]
    >>> print(grd.mask)
    [[ 0.  0.  0.  1.  1.  1.  1.]
     [ 0.  0.  0.  1.  1.  1.  1.]
     [ 0.  0.  0.  1.  1.  1.  1.]
     [ 1.  1.  1.  1.  1.  1.  1.]
     [ 1.  1.  1.  1.  1.  1.  1.]
     [ 1.  1.  1.  1.  1.  1.  1.]]

    """

    def __init__(self, x, y):

        assert np.ndim(x)==2 and np.ndim(y)==2 and np.shape(x)==np.shape(y), \
            'x and y must be 2D arrays of the same size.'

        if np.any(np.isnan(x)) or np.any(np.isnan(y)):
            x = np.ma.masked_where( (np.isnan(x)) | (np.isnan(y)) , x)
            y = np.ma.masked_where( (np.isnan(x)) | (np.isnan(y)) , y)

        self.x_vert = x
        self.y_vert = y

        mask_shape = tuple([n-1 for n in self.x_vert.shape])
        self.mask_rho = np.ones(mask_shape, dtype='d')

        # If maskedarray is given for verticies, modify the mask such that
        # non-existant grid points are masked.  A cell requires all four
        # verticies to be defined as a water point.
        if isinstance(self.x_vert, np.ma.MaskedArray):
            mask = (self.x_vert.mask[:-1,:-1] | self.x_vert.mask[1:,:-1] | \
                    self.x_vert.mask[:-1,1:] | self.x_vert.mask[1:,1:])
            self.mask_rho = np.asarray(~(~np.bool_(self.mask_rho) | mask), dtype='d')

        if isinstance(self.y_vert, np.ma.MaskedArray):
            mask = (self.y_vert.mask[:-1,:-1] | self.y_vert.mask[1:,:-1] | \
                    self.y_vert.mask[:-1,1:] | self.y_vert.mask[1:,1:])
            self.mask_rho = np.asarray(~(~np.bool_(self.mask_rho) | mask), dtype='d')

        self._calculate_subgrids()
        self._calculate_metrics()

    def _calculate_subgrids(self):
        'Calculate rho, u, v, and psi grids from vertices grid'
        self.x_rho = 0.25*(self.x_vert[1:,1:]+self.x_vert[1:,:-1]+ \
                           self.x_vert[:-1,1:]+self.x_vert[:-1,:-1])
        self.y_rho = 0.25*(self.y_vert[1:,1:]+self.y_vert[1:,:-1]+ \
                           self.y_vert[:-1,1:]+self.y_vert[:-1,:-1])
        self.x_u = 0.5*(self.x_vert[:-1,1:-1] + self.x_vert[1:,1:-1])
        self.y_u = 0.5*(self.y_vert[:-1,1:-1] + self.y_vert[1:,1:-1])
        self.x_v = 0.5*(self.x_vert[1:-1,:-1] + self.x_vert[1:-1,1:])
        self.y_v = 0.5*(self.y_vert[1:-1,:-1] + self.y_vert[1:-1,1:])
        self.x_psi = self.x_vert[1:-1,1:-1]
        self.y_psi = self.y_vert[1:-1,1:-1]

    def _calculate_metrics(self):
        'Calculate pm, pn, dndx, dmde, and angle from x_vert and y_vert'
        x_temp = 0.5*(self.x_vert[1:,:]+self.x_vert[:-1,:])
        y_temp = 0.5*(self.y_vert[1:,:]+self.y_vert[:-1,:])
        self.dx = np.sqrt(np.diff(x_temp, axis=1)**2 + np.diff(y_temp, axis=1)**2)
        x_temp = 0.5*(self.x_vert[:,1:]+self.x_vert[:,:-1])
        y_temp = 0.5*(self.y_vert[:,1:]+self.y_vert[:,:-1])
        self.dy = np.sqrt(np.diff(x_temp, axis=0)**2 + np.diff(y_temp, axis=0)**2)

        self.pm = 1.0/self.dx
        self.pn = 1.0/self.dy

        if isinstance(self.dy, np.ma.MaskedArray):
            self.dndx = np.ma.zeros(self.x_rho.shape, dtype='d')
        else:
            self.dndx = np.zeros(self.x_rho.shape, dtype='d')

        if isinstance(self.dx, np.ma.MaskedArray):
            self.dmde = np.ma.zeros(self.x_rho.shape, dtype='d')
        else:
            self.dmde = np.zeros(self.x_rho.shape, dtype='d')

        self.dndx[1:-1,1:-1] = 0.5*(self.dy[1:-1,2:] - self.dy[1:-1,:-2])
        self.dmde[1:-1,1:-1] = 0.5*(self.dx[2:,1:-1] - self.dx[:-2,1:-1])

        if isinstance(self.x_vert, np.ma.MaskedArray) or \
           isinstance(self.y_vert, np.ma.MaskedArray):
            self.angle = np.ma.zeros(self.x_vert.shape, dtype='d')
        else:
            self.angle = np.zeros(self.x_vert.shape, dtype='d')

        # angles are defined using the y-average of the verticies, equivalent
        # to the u-points with extra columns on the edges

        angle = np.arctan2( np.diff(0.5*( self.y_vert[1:,:]
                                         +self.y_vert[:-1,:] )),
                            np.diff(0.5*( self.x_vert[1:,:]
                                         +self.x_vert[:-1,:] )) )

        # unwrap in each dimension to ensure no discontinuities.
        self.angle = np.unwrap(np.unwrap(angle, axis=0), axis=1)
        self.angle_rho = self.angle

    def calculate_orthogonality(self):
        '''
        Calculate orthogonality error in radians
        '''
        z = self.x_vert + 1j*self.y_vert
        du = np.diff(z, axis=1); du = (du/abs(du))[:-1,:]
        dv = np.diff(z, axis=0); dv = (dv/abs(dv))[:,:-1]
        ang1 = np.arccos(du.real*dv.real + du.imag*dv.imag)
        du = np.diff(z, axis=1); du = (du/abs(du))[1:,:]
        dv = np.diff(z, axis=0); dv = (dv/abs(dv))[:,:-1]
        ang2 = np.arccos(du.real*dv.real + du.imag*dv.imag)
        du = np.diff(z, axis=1); du = (du/abs(du))[:-1,:]
        dv = np.diff(z, axis=0); dv = (dv/abs(dv))[:,1:]
        ang3 = np.arccos(du.real*dv.real + du.imag*dv.imag)
        du = np.diff(z, axis=1); du = (du/abs(du))[1:,:]
        dv = np.diff(z, axis=0); dv = (dv/abs(dv))[:,1:]
        ang4 = np.arccos(du.real*dv.real + du.imag*dv.imag)
        ang = np.mean([abs(ang1), abs(ang2), abs(ang3), abs(ang4)], axis=0)
        ang = (ang-np.pi/2.0)
        return ang

    def mask_polygon(self, polyverts, mask_value=0.0):
        """
        Mask Cartesian points contained within the polygon defined by polyverts

        A cell is masked if the cell center (x_rho, y_rho) is within the
        polygon. Other sub-masks (mask_u, mask_v, and mask_psi) are updated
        automatically.

        mask_value [=0.0] may be specified to alter the value of the mask set
        within the polygon.  E.g., mask_value=1 for water points.
        """

        polyverts = np.asarray(polyverts)
        assert polyverts.ndim == 2, \
            'polyverts must be a 2D array, or a similar sequence'
        assert polyverts.shape[1] == 2, \
            'polyverts must be two columns of points'
        assert polyverts.shape[0] > 2, \
            'polyverts must contain at least 3 points'

        mask = self.mask_rho
        inside = points_inside_poly(
            np.vstack( (self.x_rho.flat, self.y_rho.flat) ).T,
            polyverts)
        if np.any(inside):
            self.mask_rho.flat[inside] = mask_value

    def _get_mask_u(self):
        return self.mask_rho[:,1:]*self.mask_rho[:,:-1]

    def _get_mask_v(self):
        return self.mask_rho[1:,:]*self.mask_rho[:-1,:]

    def _get_mask_psi(self):
        return self.mask_rho[1:,1:]*self.mask_rho[:-1,1:]* \
               self.mask_rho[1:,:-1]*self.mask_rho[:-1,:-1]

    def _set_mask_rho(self, mask_rho):
        self.mask_rho = mask_rho

    x = property(lambda self: self.x_vert, None, None, 'Return x_vert')
    y = property(lambda self: self.y_vert, None, None, 'Return x_vert')
    mask = property(lambda self: self.mask_rho, _set_mask_rho, None, 'Return mask_rho')
    mask_u   = property(_get_mask_u, None, None, 'Return mask_u')
    mask_v   = property(_get_mask_v, None, None, 'Return mask_v')
    mask_psi = property(_get_mask_psi, None, None, 'Return mask_psi')


class CGrid_geo(CGrid):
    """Curvilinear Arakawa C-grid defined in geographic coordinates

    For a geographic grid, a projection may be specified, or The default
    projection for will be defined by the matplotlib.toolkits.Basemap
    projection:

    proj = Basemap(projection='merc', resolution=None, lat_ts=0.0)

    For a geographic grid, the cell widths are determined by the great
    circle distances. Angles, however, are defined using the projected
    coordinates, so a projection that conserves angles must be used. This
    means typically either Mercator (projection='merc') or Lambert
    Conformal Conic (projection='lcc').


    """
    def _calculate_metrics(self):

        # calculate metrics based on x and y grid
        super(CGrid_geo, self)._calculate_metrics()

        # optionally calculate dx and dy based on great circle distances
        # for more accurate cell sizes.
        if self.use_gcdist:
            geod = pyproj.Geod(ellps=self.ellipse)
            az1, az2, dx = geod.inv(self.lon[:,1:],  self.lat[:,1:], \
                                    self.lon[:,:-1], self.lat[:,:-1])
            self.dx = 0.5*(dx[1:,:]+dx[:-1,:])
            self.pm = 1.0/self.dx
            az1, ax2, dy = geod.inv(self.lon[1:,:],  self.lat[1:,:], \
                                   self.lon[:-1,:], self.lat[:-1,:])
            self.dy = 0.5*(dy[:,1:]+dy[:,:-1])
            self.pn = 1.0/self.dy


    def __init__(self, lon, lat, proj, use_gcdist=True, ellipse='WGS84'):
        x, y = proj(lon, lat)
        self.lon_vert = lon
        self.lat_vert = lat
        self.proj = proj

        self.use_gcdist = use_gcdist
        self.ellipse = ellipse

        super(CGrid_geo, self).__init__(x, y)

        self.lon_rho, self.lat_rho = self.proj(self.x_rho, self.y_rho,
                                               inverse=True)
        self.lon_u, self.lat_u = self.proj(self.x_u, self.y_u, inverse=True)
        self.lon_v, self.lat_v = self.proj(self.x_v, self.y_v, inverse=True)
        self.lon_psi, self.lat_psi = self.proj(self.x_psi, self.y_psi,
                                               inverse=True)

        self.f = 2.0 * 7.29e-5 * np.sin(self.lat_rho * np.pi / 180.0)

    def mask_polygon_geo(lonlat_verts, mask_value=0.0):
        lon, lat = zip(*lonlat_verts)
        x, y = proj(lon, lat, inverse=True)
        self.mask_polygon(zip(x, y), mask_value)

    lon = property(lambda self: self.lon_vert, None, None, 'Shorthand for lon_vert')
    lat = property(lambda self: self.lat_vert, None, None, 'Shorthand for lat_vert')


def rho_to_vert(xr, yr, pm, pn, ang):
    Mp, Lp = xr.shape
    x = np.empty((Mp+1, Lp+1), dtype='d')
    y = np.empty((Mp+1, Lp+1), dtype='d')
    x[1:-1, 1:-1] = 0.25*(xr[1:,1:]+xr[1:,:-1]+xr[:-1,1:]+xr[:-1,:-1])
    y[1:-1, 1:-1] = 0.25*(yr[1:,1:]+yr[1:,:-1]+yr[:-1,1:]+yr[:-1,:-1])

    # east side
    theta = 0.5*(ang[:-1,-1]+ang[1:,-1])
    dx = 0.5*(1.0/pm[:-1,-1]+1.0/pm[1:,-1])
    dy = 0.5*(1.0/pn[:-1,-1]+1.0/pn[1:,-1])
    x[1:-1,-1] = x[1:-1,-2] + dx*np.cos(theta)
    y[1:-1,-1] = y[1:-1,-2] + dx*np.sin(theta)

    # west side
    theta = 0.5*(ang[:-1,0]+ang[1:,0])
    dx = 0.5*(1.0/pm[:-1,0]+1.0/pm[1:,0])
    dy = 0.5*(1.0/pn[:-1,0]+1.0/pn[1:,0])
    x[1:-1,0] = x[1:-1,1] - dx*np.cos(theta)
    y[1:-1,0] = y[1:-1,1] - dx*np.sin(theta)

    # north side
    theta = 0.5*(ang[-1,:-1]+ang[-1,1:])
    dx = 0.5*(1.0/pm[-1,:-1]+1.0/pm[-1,1:])
    dy = 0.5*(1.0/pn[-1,:-1]+1.0/pn[-1,1:])
    x[-1,1:-1] = x[-2,1:-1] - dy*np.sin(theta)
    y[-1,1:-1] = y[-2,1:-1] + dy*np.cos(theta)

    # here we are now going to the south side..
    theta = 0.5*(ang[0,:-1]+ang[0,1:])
    dx = 0.5*(1.0/pm[0,:-1]+1.0/pm[0,1:])
    dy = 0.5*(1.0/pn[0,:-1]+1.0/pn[0,1:])
    x[0,1:-1] = x[1,1:-1] + dy*np.sin(theta)
    y[0,1:-1] = y[1,1:-1] - dy*np.cos(theta)

    #Corners
    x[0,0] = 4.0*xr[0,0]-x[1,0]-x[0,1]-x[1,1]
    x[-1,0] = 4.0*xr[-1,0]-x[-2,0]-x[-1,1]-x[-2,1]
    x[0,-1] = 4.0*xr[0,-1]-x[0,-2]-x[1,-1]-x[1,-2]
    x[-1,-1] = 4.0*xr[-1,-1]-x[-2,-2]-x[-2,-1]-x[-1,-2]

    y[0,0] = 4.0*yr[0,0]-y[1,0]-y[0,1]-y[1,1]
    y[-1,0] = 4.0*yr[-1,0]-y[-2,0]-y[-1,1]-y[-2,1]
    y[0,-1] = 4.0*yr[0,-1]-y[0,-2]-y[1,-1]-y[1,-2]
    y[-1,-1] = 4.0*yr[-1,-1]-y[-2,-2]-y[-2,-1]-y[-1,-2]

    return x, y


def uvp_masks(rmask):
    '''
    return u-, v-, and psi-masks based on input rho-mask

    Parameters
    ----------

    rmask : ndarray
        mask at CGrid rho-points

    Returns
    -------
    (umask, vmask, pmask) : ndarrays
        masks at u-, v-, and psi-points

    '''
    rmask = np.asarray(rmask)
    assert rmask.ndim == 2, 'rmask must be a 2D array'
    assert np.all((rmask==0)|(rmask==1)), \
            'rmask array must contain only ones and zeros.'

    umask = rmask[:, :-1] * rmask[:, 1:]
    vmask = rmask[:-1, :] * rmask[1:, :]
    pmask = rmask[:-1, :-1] * rmask[:-1, 1:] * rmask[1:, :-1] * rmask[1:, 1:]

    return umask, vmask, pmask


def write_grd(grd, filename='ocean_grd.nc', full_output=True, verbose=False):

    Mp, Lp = grd.x_rho.shape
    M, L = grd.x_psi.shape

    xl = np.ptp(grd.x_rho[grd.mask_rho==1.0])
    el = np.ptp(grd.y_rho[grd.mask_rho==1.0])

    # Write ROMS grid to file
    nc = netCDF4.Dataset(filename, 'w', format='NETCDF3_CLASSIC')
    nc.Description = 'REMORA grid'
    nc.Author = 'Rob Hetland'
    nc.Created = datetime.now().isoformat()
    nc.type = 'REMORA GRD file'

    nc.createDimension('xi_rho', Lp)
    nc.createDimension('xi_u', L)
    nc.createDimension('xi_v', Lp)
    nc.createDimension('xi_psi', L)

    nc.createDimension('eta_rho', Mp)
    nc.createDimension('eta_u', Mp)
    nc.createDimension('eta_v', M)
    nc.createDimension('eta_psi', M)

    nc.createDimension('xi_vert', Lp+1)
    nc.createDimension('eta_vert', Mp+1)

    nc.createDimension('s_rho', grd.N)
    nc.createDimension('s_w', grd.N+1)

    nc.createVariable('xl', 'f8', ())
    nc.variables['xl'].units = 'meters'
    nc.variables['xl'] = xl

    nc.createVariable('el', 'f8', ())
    nc.variables['el'].units = 'meters'
    nc.variables['el'] = el
    
    nc.createVariable('Tcline', 'f8', ())
    nc.variables['Tcline'].units = 'meters'
    nc.variables['Tcline'] = 5.0

    nc.createVariable('hc', 'f8', ())
    nc.variables['hc'].units = 'meters'
    nc.variables['hc'] = 5.0

    nc.createVariable('Tcline', 'f8', ())
    

    nc.createVariable('spherical', 'S1', ())
    nc.variables['spherical'] = 'F'

    def write_nc_var(var, name, dimensions, units=None):
        nc.createVariable(name, 'f8', dimensions)
        if units is not None:
            nc.variables[name].units = units
        nc.variables[name][:] = var
        if verbose:
            print(' ... wrote ', name)

    write_nc_var(1.0/grd.dx, 'pm', ('eta_rho', 'xi_rho'), 'meters-1')
    write_nc_var(1.0/grd.dy, 'pn', ('eta_rho', 'xi_rho'), 'meters-1')
    write_nc_var(grd.dmde, 'dmde', ('eta_rho', 'xi_rho'))
    write_nc_var(grd.dndx, 'dndx', ('eta_rho', 'xi_rho'))
    write_nc_var(grd.angle_rho, 'angle', ('eta_rho', 'xi_rho'))

    write_nc_var(grd.f, 'f', ('eta_rho', 'xi_rho'), 'seconds-1')
    write_nc_var(grd.h, 'h', ('eta_rho', 'xi_rho'), 'meters')

    write_nc_var(grd.mask_rho, 'mask_rho', ('eta_rho', 'xi_rho'))
    write_nc_var(grd.mask_u, 'mask_u', ('eta_u', 'xi_u'))
    write_nc_var(grd.mask_v, 'mask_v', ('eta_v', 'xi_v'))
    write_nc_var(grd.mask_psi, 'mask_psi', ('eta_psi', 'xi_psi'))
    
    write_nc_var(grd.s_rho, 's_rho', ('s_rho',), '')
    write_nc_var(grd.s_w, 's_w', ('s_w',), '')

    write_nc_var(grd.Cs_r, 'Cs_r', ('s_rho',), '')
    write_nc_var(grd.Cs_w, 'Cs_w', ('s_w',), '')

    if full_output:
        write_nc_var(grd.x_vert, 'x_vert', ('eta_vert', 'xi_vert'), 'meters')
        write_nc_var(grd.y_vert, 'y_vert', ('eta_vert', 'xi_vert'), 'meters')
        write_nc_var(grd.x_rho, 'x_rho', ('eta_rho', 'xi_rho'), 'meters')
        write_nc_var(grd.y_rho, 'y_rho', ('eta_rho', 'xi_rho'), 'meters')
        write_nc_var(grd.x_u, 'x_u', ('eta_u', 'xi_u'), 'meters')
        write_nc_var(grd.y_u, 'y_u', ('eta_u', 'xi_u'), 'meters')
        write_nc_var(grd.x_v, 'x_v', ('eta_v', 'xi_v'), 'meters')
        write_nc_var(grd.y_v, 'y_v', ('eta_v', 'xi_v'), 'meters')
        write_nc_var(grd.x_psi, 'x_psi', ('eta_psi', 'xi_psi'), 'meters')
        write_nc_var(grd.y_psi, 'y_psi', ('eta_psi', 'xi_psi'), 'meters')
        try:
            write_nc_var(grd.lon_vert, 'lon_vert', ('eta_vert', 'xi_vert'), 'meters')
            write_nc_var(grd.lat_vert, 'lat_vert', ('eta_vert', 'xi_vert'), 'meters')
            write_nc_var(grd.lon_rho, 'lon_rho', ('eta_rho', 'xi_rho'), 'meters')
            write_nc_var(grd.lat_rho, 'lat_rho', ('eta_rho', 'xi_rho'), 'meters')
            write_nc_var(grd.lon_u, 'lon_u', ('eta_u', 'xi_u'), 'meters')
            write_nc_var(grd.lat_u, 'lat_u', ('eta_u', 'xi_u'), 'meters')
            write_nc_var(grd.lon_v, 'lon_v', ('eta_v', 'xi_v'), 'meters')
            write_nc_var(grd.lat_v, 'lat_v', ('eta_v', 'xi_v'), 'meters')
            write_nc_var(grd.lon_psi, 'lon_psi', ('eta_psi', 'xi_psi'), 'meters')
            write_nc_var(grd.lat_psi, 'lat_psi', ('eta_psi', 'xi_psi'), 'meters')
        except:
            if verbose:
                print('... NO GEOGRAPHIC GRID INFORMATION FOUND.')

    nc.close()


def check_s_limits(Cwrapped):
    def C(s):
        assert np.all( (s >= -1.0) & (s <= 0.0) ), \
            '-1.0 <= s <= 0.0 for valid Vstretching'
        return Cwrapped(s)
    return C

def get_Vtransform_2(C, h, hc):
    '''
    Return function Zo(s) based on Vtransform == 2

    New transformation: In UCLA-ROMS since 2005.
    New formulation: Compute vertical depths (meters, negative) at
                     RHO- and W-points, and vertical grid thicknesses.
    Various stretching functions are possible.

            depths(x,y,s,t) = zeta(x,y,t) + [zeta(x,y,t)+ h(x,y)] * Zo(x, y, s)

    where
            Zo = [hc * s(k) + C(k) * h(x,y)] / [hc + h(x,y)]
    or
            Zo(x,y,s) = [hc * s(k) + h(x,y) * C(k)] / [hc + h(x,y)]
    such that
            Zo(x,y,s) = 0         for s = 0,  C(s) = 0,  at the surface
            Zo(x,y,s) = -1        for s = -1, C(s) = -1, at the bottom

    The size of h defines the horizontal dimensions of the depths.

    '''

    def Zo(s):
        if np.ndim(h) == 1:
            s = s[:, np.newaxis]
        if np.ndim(h) == 2:
            s = s[:, np.newaxis, np.newaxis]

        return (hc * s + C(s) * h) / (hc + h)

    Zo.__doc__ = 'Return Zo based on Vtransform == 2\n'
    Zo.__doc__ += get_Vtransform_2.__doc__[1:]
    return Zo


def get_Vstretching_4(theta_s, theta_b):
    '''
    Return C(s), the vertical coordinate stretching for Vstretching == 4

    The range of meaningful values for the control parameters are:

         0 <  theta_s <= 10.0
         0 <= theta_b <=  3.0

    Users need to pay attention to extreme r-factor (rx1) values near
    the bottom.

    This vertical stretching function is defined, in the simplest form, as:

        C(s) = [1.0 - COSH(theta_s * s)] / [COSH(theta_s) - 1.0]

    it is similar in meaning to the original vertical stretcing function
    (Song and Haidvogel, 1994), but note that hyperbolic functions are
    COSH, and not SINH.

    Note that the above definition results in -1 <= C(s) <= 0
    as long as -1 <= s <= 0 and

           d[C(s)]/ds  -->  0      if  s -->  0

    For the purpose of bottom boundary layer C(s) is further modified
    to allow near-bottom refinement by using a continuous, second
    stretching function

           C(s) = [EXP(theta_b * C(s)) - 1.0] / [1.0 - EXP(-theta_b)]

    This double transformation is continuous with respect to "theta_s"
    and "theta_b", as both values approach to zero.
    '''
    assert 0.0 <=  theta_s <= 10.0, 'theta_s not in valid range for Vstretching == 4'
    assert 0.0 <= theta_b <= 3.0, 'theta_s not in valid range for Vstretching == 4'

    @check_s_limits
    def C(s):
        if theta_s>0:
            C = (1.0 - np.cosh(theta_s * s)) / (np.cosh(theta_s) - 1.0)
        else:
            C = -(s*s)
        if theta_b > 0.0:
            return (np.exp(theta_b * C) - 1.0) / (1.0 - np.exp(-theta_b))
        else:
            return -C

    C.__doc__ = get_Vstretching_4.__doc__
    C.__doc__ += '  -------------- Specified Parameters ----------\n'
    C.__doc__ += '  theta_s = %f\n' % theta_s
    C.__doc__ += '  theta_b = %f\n' % theta_b
    return C


def get_sw(N):
    'return N evenly s-coordinate w-points.'
    return np.linspace(-1.0, 0.0, N)


def get_srho(N):
    'return N evenly spaced s-coordinate rho-points'
    sr = np.linspace(-1.0, 0.0, N+1)
    return 0.5 * (sr[1:] + sr[:-1])


def get_s(grid, N):
    "return N s-coordinate points on grid: 'rho' or 'w'"
    if grid == 'w':
        return get_sw(N)
    elif grid == 'rho':
        return get_srho(N)
    else:
        raise Exception("grid must be either 'w' or 'rho'.")
