from readwrite import stitch_x_tiles_into_zarr
from time import time
import numpy as np

path_to_raw_data = r'G:\TruLive RAID6-1\Garcia Lab\Brandon\2026_03_10_hmlDelta-mCherry_shineGal4_high1_UAS-SINV-GFP_timeseries\2026-03-10_172121\raw'
path_to_output_zarr = r'G:\TruLive RAID6-1\Garcia Lab\Brandon\2026_03_10_hmlDelta-mCherry_shineGal4_high1_UAS-SINV-GFP_timeseries\2026-03-10_172121\tmp.zarr'
stack_number = 5
time_points = None
chunks= None
processes = 4

if __name__ == '__main__':
    t_start = time()
    stitch_x_tiles_into_zarr(path_to_raw_data, path_to_output_zarr, stack_number, time_points, chunks=chunks, processes=processes)
    t_end = time()
    print(t_end - t_start)