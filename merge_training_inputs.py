"""Merge training events for NN
Author: Alec Peck

Input: npz diagnostic file from daq_slices: must contain key 'ev_pos', 'occs'

The output is compressed np file contains:
- channels: channel occupancy distrbution for each event
- mean times: channel time distrbution for each event
- pos: rho, cos(phi), sin(phi), z

Note:
(1) channels is expressed in fraction of total number of pes to normalize for any energy
(2) time is relative to the event time, given by the mean time of all pe
(3) channels with no pe are given the mean time of all pe in the event

"""
print("Initializing...")
import argparse, logging, sys
import numpy as np
from pathlib import Path
import uproot as ur
import awkward as ak
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from datetime import datetime
import time as tm
logger = logging.getLogger(__name__)

class CustomFormatter(logging.Formatter):
    """Logging message formatter that includes milliseconds and converts timestamps to local time."""
    converter = datetime.fromtimestamp

    def formatTime(self, record, datefmt=None):
        ct = self.converter(record.created)
        if datefmt:
            s = ct.strftime(datefmt)
        else:
            t = ct.strftime("%Y-%m-%d %H:%M:%S")
            s = "%s.%03d" % (t, record.msecs)
        return s

    def format(self, record):                                                          
        return super().format(record)

def tic():
    # Initialize clock for timing
    global startTime_for_tictoc
    startTime_for_tictoc = tm.perf_counter_ns()
    return

def toc():
    # report time since last tic() initialization in seconds
    if 'startTime_for_tictoc' in globals():
        global most_recent_toc
        if most_recent_toc > startTime_for_tictoc: print("Toc Warning: Tic not reset.",end="  ")
        most_recent_toc = tm.perf_counter_ns()
        print (f"Elapsed time is {(tm.perf_counter_ns() - startTime_for_tictoc)*1e-9:.3f} seconds.")
    else:
        print ("Toc Error: start time not set")
    return
    
def tocms():
    # report time since last tic() initialization in ms
    if 'startTime_for_tictoc' in globals():
        global most_recent_toc
        if most_recent_toc > startTime_for_tictoc: print("Toc Warning: Tic not reset.",end="  ")
        most_recent_toc = tm.perf_counter_ns()
        print (f"Elapsed time is {(tm.perf_counter_ns() - startTime_for_tictoc)*1e-6:.3f} milliseconds.")
    else:
        print ("Toc Error: start time not set")
    return
global most_recent_toc
most_recent_toc = -666

def main(input_path, output_path=None, verbose='INFO'):
    """
    Args:
      input path: Directory for root files to pull
    Returns:
      npz file with compresed information
    """

    if output_path is None:
        output_path = f'training_events.npz'
    logger.info(f'Output file name: {output_path}')
  

    logger.info(f'Merging data from {input_path}')
    matching_files = list(input_path.glob('*.npz'))
    print("Found the following files that match the input path:",matching_files)
    if len(matching_files) == 0:
        raise ValueError("Path contains no npz files. Aborting!")
    # Define the light map grid coordinates
    nOV_channels = 128 

    max_evs = 1e6

    # Load input file
    for i,input_file in enumerate(matching_files):
        logger.info(f"Loading input file {input_file}...")
        evs = np.load(input_file,allow_pickle=True)

        logger.debug("Events loaded")
        if len(evs['t_starts'])>max_evs: evs = evs[:max_evs]
        # Determine event locations, occupancies, time parameters
        rho_coordinates = np.sqrt(evs['ev_pos'][:,0]**2 + evs['ev_pos'][:,1]**2)
        cosphi_coordinates = evs['ev_pos'][:,0]/rho_coordinates
        sinphi_coordinates = evs['ev_pos'][:,1]/rho_coordinates
        z_coordinates = evs['ev_pos'][:,2]
        logger.info(f"Dataframe loaded with {len(evs['t_starts'])} events.  Extracting occupancies...") 
        
        occupancies = np.sum(evs['occs'],axis=2)/np.tile(np.sum(evs['occs'],axis=(1,2)).reshape(-1,1),nOV_channels)
        # note: times must be relative to the time of the event (taken to be the average time of all PE)
        time_means = np.where(((evs['occs']).sum(axis=2)==0),
          None,
          (evs['occs']*np.arange(evs['occs'].shape[2])).sum(axis=2)/(evs['occs']).sum(axis=2)).astype("float64")
        time_means = np.where(time_means == time_means,
          time_means-np.tile(np.nanmean(time_means,axis=1).reshape(-1,1),nOV_channels),
          0)

        # Save the output; check if output file exists to initialize
        if i==0:#not output_path.exists():
            #logger.info("Output file does not exist! Creating new file.")
            out_rho = rho_coordinates
            out_cphi = cosphi_coordinates
            out_sphi = sinphi_coordinates
            out_z = z_coordinates
            out_occs = occupancies
            out_times = time_means
        else:
            logger.info(f"Appending results to output file at {output_path}...")
            out_rho = np.concatenate((out_rho,rho_coordinates))
            out_cphi = np.concatenate((out_cphi,cosphi_coordinates))
            out_sphi = np.concatenate((out_sphi,sinphi_coordinates))
            out_z = np.concatenate((out_z,z_coordinates))
            out_occs = np.concatenate((out_occs,occupancies),axis=0)
            out_times = np.concatenate((out_times,time_means),axis=0)

    np.savez_compressed(output_path,
                pos_rho = out_rho,
                pos_cphi = out_cphi,
                pos_sphi = out_sphi,
                pos_z = out_z,
                occs = out_occs,
                times = out_times)
    
    '''# Fit time distribution
    time_distribution,time_edges = np.histogram(a=times, bins=70, range=(0,700),weights=np.ones_like(times)/len(times))
    time_bins = 0.5*(time_edges[:-1] + time_edges[1:])
    time_mean = times.mean()
    lower = [-np.inf, 0, 1e-4, 0.0, 0.1]
    upper = [np.inf, np.inf, np.inf, 250.0, 0.4]
    if time_mean < 150: LILSED_p0 = (0.5*time_mean - 25., 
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
    timeparam0[channel],timeparam1[channel],timeparam2[channel],timeparam3[channel],timeparam4[channel] = popt'''
 
    logger.info('Done')
    return output_path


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
  #parser.add_argument('-v', '--volume', default='s2', help='s1, s2, or veto')
  parser.add_argument('-o', '--output_path', type=Path, help='Output file name. If not specified: [rootfile].npz')
  parser.add_argument('-i', '--input_path', type=Path, required=True, help='Input directory with files')
  parser.add_argument('-v', '--verbose', type=str, required=False, default='INFO', help='Logger verbosity')
  pars = vars(parser.parse_args(argv))
  logger.debug(f'Input parameters: {pars}')

  return pars

if __name__ == '__main__':
  """Main function."""
  #from dsutils import setup_logging, DSLOGGERS
  #setup_logging(DSLOGGERS + [__name__], level='info')
  kwargs = parse_args()
  logger.setLevel(kwargs['verbose'])
  #level = getattr(logging, kwargs['verbose'])
  #DEFAULT_LOG_FORMAT = "[%(asctime)s][%(levelname)s][%(module)s.%(funcName)s():%(lineno)s] %(message)s"
  #formatter = CustomFormatter(DEFAULT_LOG_FORMAT)
  logger.addHandler(logging.StreamHandler())#.setFormatter(formatter))
  
  path = main(**kwargs)
  if not path.exists():
    logger.info("Output path for this map and position does not exist. Aborting!")
  else:
    logger.info("Output path confirmed!  Exiting.")
    #logger.debug("Plotting occupancy distribution of loaded file...")
    #plot_light_map(path,rho_index,phi_index,z_index)
