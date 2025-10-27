#!/usr/bin/env python3
"""
Script to create river forcing NetCDF files for REMORA simulations.
"""

import numpy as np
import netCDF4 as nc
from datetime import datetime
import os
from grid_utils import *


def create_river_forcing_file(filename, 
                              num_rivers, N, time, Eposition,
                              Xposition, direction, profile, temp, Q):
    
    # Create NetCDF file
    with nc.Dataset(filename, 'w', format='NETCDF3_CLASSIC') as ncfile:
        
        # Create dimensions
        ncfile.createDimension('river', num_rivers)
        ncfile.createDimension('s_rho', N)
        ncfile.createDimension('river_time', len(time))
                        
        # River E-position
        river_Eposition = ncfile.createVariable('river_Eposition', 'i4', ('river',))
        river_Eposition.long_name = "river ETA-position at RHO points"
        river_Eposition.units = "non-dimensional"
        river_Eposition.field = "river_Eposition, scalar"
        # Example positions - you can modify these
        river_Eposition[:] =  Eposition
        
        # River X-position
        river_Xposition = ncfile.createVariable('river_Xposition', 'i4', ('river',))
        river_Xposition.long_name = "river XI-position at RHO points"
        river_Xposition.units = "non-dimensional"
        river_Xposition.field = "river_Xposition, scalar"
        # Example positions - you can modify these
        river_Xposition[:] = Xposition
        
        # River vertical shape
        river_Vshape = ncfile.createVariable('river_Vshape', 'f8', ('s_rho', 'river'), 
                                           fill_value=np.nan)
        river_Vshape.long_name = "river runoff mass transport vertical profile"
        river_Vshape.requires = "must sum to 1 over s_rho"
        river_Vshape.units = "non-dimensional"
        river_Vshape.field = "river_Vshape, scalar"
        # Create vertical profiles that sum to 1 for each river

        river_Vshape[:] = profile
        
        # River direction
        river_direction = ncfile.createVariable('river_direction', 'i4', ('river',))
        river_direction.long_name = "river runoff grid-cell face flag"
        river_direction.flag_values = "0, 1, 2"
        river_direction.flag_meanings = "flow across u-face, flow across v-face, flow across w-face"
        river_direction.units = "non-dimensional"
        river_direction.field = "river_direction, scalar"
        # Example directions - you can modify these
        river_direction[:] = direction
        
        # River salinity
        river_salt = ncfile.createVariable('river_salt', 'f8', ('river_time', 's_rho', 'river'),
                                         fill_value=np.nan)
        # Example: constant freshwater (salinity = 0)
        river_salt[:, :, :] = 0.0
        
        # River temperature
        river_temp = ncfile.createVariable('river_temp', 'f8', ('river_time', 's_rho', 'river'),
                                         fill_value=np.nan)
        # Example: constant temperature
        river_temp[:, :, :] = temp
        
        # River time
        river_time = ncfile.createVariable('river_time', 'f8', ('river_time',),
                                         fill_value=np.nan)
        river_time.long_name = "Time-axis for riverine forcing"
        river_time.units = "days since initialization, 2020-01-01 00:00:00"
        river_time.field = "river_time, scalar, series"
        # Daily time steps for a month
        river_time[:] = time
        
        # River transport
        river_transport = ncfile.createVariable('river_transport', 'f8', ('river_time', 'river'),
                                              fill_value=1.e+37)
        river_transport.long_name = "river runoff mass transport"
        river_transport.units = "meter**3 second**-1"
        river_transport.positive = "LuvSrc=T flow in positive u,v direction, LwSrc=T flow into RHO-cell"
        river_transport.negative = "LuvSrc=T flow in negative u,v direction, LwSrc=T out of RHO-cell"
        river_transport.time = "river_time"
        river_transport.field = "river_transport, scalar, series"
        for i in range(num_rivers):
            river_transport[:, i] = Q
        
        # S-coordinate
        s_rho = ncfile.createVariable('s_rho', 'f8', ('s_rho',), fill_value=np.nan)
        s_rho.long_name = "S-coordinate at RHO-points"
        # Standard sigma coordinate from surface (-1) to bottom (0)
        s_w = np.linspace(-1.0, 0.0, N+1)
        s_rho[:] = 0.5*(s_w[1:]+s_w[:-1])
        
        # Global attributes
        ncfile.description = "River forcing file for the idealized RivGrid configuration used in REMORA testing."
        ncfile.created = f"Kyle Hinson. Created on {datetime.now().isoformat()}"
        ncfile.river_names = "West, North, East, South, PointSource"
        ncfile.history = f"{datetime.now().strftime('%a %b %d %H:%M:%S %Y')}: Created by make_river_frc.py"
        ncfile.NCO = "netCDF Operators version 5.2.1 (Homepage = http://nco.sf.net, Code = http://github.com/nco/nco, Citation = 10.1016/j.envsoft.2008.03.004)"
    
    print(f"Created river forcing file: {filename}")
    return os.path.abspath(filename)


def main():
    """
    Main function to demonstrate usage.
    """
    
    Eposition = 37
    Xposition = 1
    direction = 0
    time = np.linspace(0, 60, 60*24+1)
    T_tide = 1.0/2.0 # a 12 hour tide
    transport = 10000.0 * 0.5*(1 - np.cos(2*np.pi*time/T_tide))
    
    s_rho = get_srho(32)
    s_w = get_sw(33)
    C = get_Vstretching_4(3, 0.1)
    Zo = get_Vtransform_2(C, 10, 5)

    z_w = Zo(s_w)
    dz = np.diff(z_w)
    profile = dz/np.sum(dz)

    filename = create_river_forcing_file(filename='foo.nc',
                                          num_rivers=1, N=32, 
                                          time=time, 
                                          Eposition=Eposition, 
                                          Xposition=Xposition, 
                                          direction=direction, 
                                          profile=profile,
                                          temp=15.0, Q=transport)
    
    # Example of how to modify data
    # river_positions = {'x': [5, 15, 25, 35, 20], 'y': [10, 20, 30, 40, 25]}
    # modify_river_data(filename, river_positions=river_positions)
    
    print(f"River forcing file created successfully: {filename}")


if __name__ == "__main__":
    main()
