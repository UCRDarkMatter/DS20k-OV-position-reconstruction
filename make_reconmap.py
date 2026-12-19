"""Reconstruction BaLLLUT Generator
Author: Alec Peck, Emily Xu

Generate a 2D histogram of channel v. time of hits (reoncstructed PE) for each voxel of
the G4DS OV

Input: OV npz files from daq_slices

The output is compressed np file contains:
- pos: vectors with the centers of the 3D voxels

- occupancy histogram: time v. channel histogram for each voxel

Note:
(1) For symmetry, it may be convenient to have a voxel center or vertex at the origin
(2) Currently does not save statistical information on number of events per voxel

"""

print("Initializing...")
import argparse
import logging
import numpy as np
from pathlib import Path
import sys
from scipy.optimize import curve_fit
logger = logging.getLogger(__name__)


def main(input_path, output_path=None):

  if output_path is None:
      output_path = f'recon_map_data.npz'
  print(f'Output file name: {output_path}')

  print(f'Analyzing data at {input_path}...')
  if not input_path.exists():
      raise ValueError("Input file does not exist. Aborting!")
  if output_path.exists():
      raise ValueError("Output file already exists! Aborting!")
  
  ### Constants, containers, grid
  PE_conversion = 2100
  nOV_channels = 128

  mins = np.array([-4.55, -4.55, -4.2])
  maxs = np.array([4.55, 4.55, 4.2])
  voxel_dim = 0.35  # In meters

  grid_shape = np.ceil((maxs - mins) / voxel_dim).astype(int)
  print(f"Creating reconstruction map with {grid_shape} x,y,z voxels")

  summed_dist = np.zeros((128, 80, grid_shape[0], grid_shape[1], grid_shape[2]))
  
  ### Grab matching files
  files = sorted(list(input_path.glob('*.npz')))

  for i, input_file in enumerate(files):
      #if i>0: break
      print(f"Loading input file {input_file}...")

      with np.load(input_file, allow_pickle=True) as events:
        n_events = len(events['ev_pos'])
        print(f"Found {n_events} events")

        file_occs = events['occs'] / PE_conversion
        file_coords = events['ev_pos']

        # Determine which voxel the event is in
        voxel_coords = np.floor((file_coords - mins) / voxel_dim).astype(int)

        for j in range(n_events):
            #if j>5: break
            if j%1000==0: print(f"Processing event {j}",end="...\r")
            summed_dist[:,:,voxel_coords[j,0],voxel_coords[j,1],voxel_coords[j,2]] += file_occs[j]
        print("")

  summed_dist = np.where(summed_dist>0, summed_dist/summed_dist.sum(axis=(0,1)), summed_dist ) # normalize by total number of PE per event
  print(f"All file Complete! Saving output...")
  print(file_coords[:5],voxel_coords[:5])
  
  voxel_x = np.arange(mins[0],maxs[0],voxel_dim)+voxel_dim/2
  #voxel_x = np.append(voxel_x,voxel_x[-1]+voxel_dim)
  #voxel_x = voxel_x[:grid_shape[0]]
  voxel_y = np.arange(mins[1],maxs[1],voxel_dim)+voxel_dim/2
  voxel_z = np.arange(mins[2],maxs[2],voxel_dim)+voxel_dim/2

  ### Save the output; check if output file exists to initialize
  if not output_path.exists():
    # Initialize recon map file
    print("Output file does not exist! Creating new file.")
    np.savez_compressed(output_path, 
            recon_map=summed_dist,
            x=voxel_x,
            y=voxel_y,
            z=voxel_z)

    logger.info("Recon map file saved with new data.")
  else:
    logger.info("WARNING! Output already utput!")
    ### Load existing recon map file and save new data
    output = np.load(output_path)

  print('Done!')

  return output_path


  '''
  # from completely filled voxels, determine occupancies and LILSED fits
  occupancies, bin_edges = np.histogram(a=pe_channels.flatten(),
                                        bins=nOV_channels, range=(0, nOV_channels),
                                        weights=np.ones(len(pe_channels))*PDU_efficiency/len(evs))
  timeparam0 = np.full(nOV_channels,-666.0) 
  timeparam1 = np.full(nOV_channels,-666.0)
  timeparam2 = np.full(nOV_channels,-666.0)
  timeparam3 = np.full(nOV_channels,-666.0)
  timeparam4 = np.full(nOV_channels,-666.0)

  for channel in range(nOV_channels):
    times = pe_times[pe_channels==channel]

    logger.debug(f"Calculating time parameters for channel {channel}...")
    time_distribution,time_edges = np.histogram(a=times, bins=70, range=(0,700),weights=np.ones_like(times)/len(times))
    time_bins = 0.5*(time_edges[:-1] + time_edges[1:])
    time_mean = times.mean()
    lower = [-np.inf, 0, 1e-4, 0.0, 0.1]
    upper = [np.inf, np.inf, np.inf, 250.0, 0.4]
    if time_mean < 150: LILSED_p0 = (0.5*time_mean - 25., 
    setup_logging(DSLOGGERS + [__name__], level='info')
                                     0.00035*time_mean+0.013, 
                                     0.0000035*(time_mean-150.)**2 +0.002, 
                                     0.32*time_mean + 60., 
                                     0.2)
    else: 
      LILSED_p0 = (0.85*time_mean - 75., 
                   max(1e-5,-0.00035*time_mean + 0.12), 
                   max(1e-4,-0.00001*time_mean + 0.0032), 
                   min(250,0.25*time_mean + 70.), 
                   min(0.4,0.00233*time_mean - 0.15))
      if len(times)<300: 
        LILSED_p0 = (0.85*time_mean - 75.,
                     max(1e-5,-0.00035*time_mean + 0.12),
                     max(1e-4,-0.00001*time_mean + 0.0032),
                     min(250,0.25*time_mean + 70.),
                     0.4)
        lower = [-np.inf, 0, 1e-4, 100.0, 0.25]

    logger.debug(f"curve_fit initial guess {LILSED_p0}")
    try: popt, _ = curve_fit(LILSED_tof, time_bins, time_distribution,p0=LILSED_p0, bounds=(lower,upper))

    except RuntimeError:
      logger.debug(f"curve_fit encountered Runtime error on channel {channel}")
      if time_mean < 150: LILSED_p0 = (0.5*time_mean - 25.,
                                       1.0,#0.00035*time_mean+0.013,
                                       0.0000035*(time_mean-150.)**2 +0.002, 
                                       0.32*time_mean + 60.,
                                       0.2)
      try: popt, _ = curve_fit(LILSED_tof, time_bins, time_distribution,p0=LILSED_p0, bounds=(lower,upper))
      except RuntimeError: 
        logger.info(f"curve_fit encountered Runtime error on channel {channel}")
        timeparam0[channel],timeparam1[channel],timeparam2[channel],timeparam3[channel],timeparam4[channel] = LILSED_p0
        continue
    logger.debug(f"Saving LILSED parameters {popt}")
    timeparam0[channel],timeparam1[channel],timeparam2[channel],timeparam3[channel],timeparam4[channel] = popt
  '''

def LILSED_tof(time,timeparam0,timeparam1,timeparam2,timeparam3,timeparam4):
  """Generate time of flight probability given time and LILSED parameters
  """

  logistic_step = 1/(1+np.exp((time-timeparam0)/(timeparam3*timeparam4)))
  tof_probability = logistic_step*(timeparam2*time-timeparam2*timeparam0+timeparam1)+(1-logistic_step)*timeparam1*np.exp(-(time-timeparam0)/timeparam3)
  tof_probability = np.where(tof_probability>0,tof_probability,0)

  return tof_probability

def parse_args(argv=None):
  """Parse command line arguments.
  Args:
    argv (list): List of string arguments to parse. If None, use sys.argv. This is so the function can be called from Jupyter notebooks.
  Returns:
    dict: Dictionary of parameters.
  """
  if argv is None:
      argv = sys.argv[1:]
  parser = argparse.ArgumentParser(description='Light Map Generator')
  parser.add_argument('-o', '--output_path', type=Path, help='Output file name. If not specified: [rootfile].npz')
  parser.add_argument('-i', '--input_path', type=Path, required=True, help='Input root file name')
  pars = vars(parser.parse_args(argv))  # Convert to dictionary.
  logger.debug(f'Input parameters: {pars}')

  return pars

if __name__ == '__main__':
  """Main function."""
  kwargs = parse_args()
  path = main(**kwargs)
  if not path.exists():
      logger.info("Output path for this map does not exist. Aborting!")
  else:
      logger.info("Output path confirmed!  Exiting.")
