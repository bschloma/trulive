import numpy as np
import h5py
import zarr
from glob import glob
from pathlib import Path
import json
import dask.array as da
import ome_zarr
from typing import List
from skimage.transform import downscale_local_mean
from ome_zarr.scale import Scaler
from ome_zarr.io import parse_url
from ome_zarr.writer import write_multiscale
from multiprocessing import Pool


def extract_metadata(path_to_json):
    """extract just the metadata we need to register tiles"""
    with open(path_to_json, 'r') as file:
        metadata = json.load(file)
    x_start_um = metadata['processingInformation']['acquisition'][0]['stage_positions'][0]['start_um']
    y_start_um = metadata['processingInformation']['acquisition'][0]['stage_positions'][1]['start_um']
    z_start_um = metadata['processingInformation']['acquisition'][0]['stage_positions'][2]['start_um']
    x_size_px = metadata['processingInformation']['image_size_vx']['height']
    y_size_px = metadata['processingInformation']['image_size_vx']['width']
    z_size_px = metadata['processingInformation']['image_size_vx']['depth']
    xy_voxel_size = metadata['processingInformation']['voxel_size_um']['height']
    z_voxel_size = metadata['processingInformation']['voxel_size_um']['depth']

    metadata = {'x_start_um': x_start_um,
                'y_start_um': y_start_um,
                'z_start_um': z_start_um,
                'x_size_px': x_size_px,
                'y_size_px': y_size_px,
                'z_size_px': z_size_px,
                'xy_voxel_size': xy_voxel_size,
                'z_voxel_size': z_voxel_size}

    return metadata


def read_h5(path_to_h5):
    """extract the image data"""
    with h5py.File(path_to_h5, 'r') as file:
        data = file['Data'][:]

    return data


def stitch_x_tiles_into_zarr(path_to_raw_data, path_to_output_zarr, stack_number, time_points=None, chunks=(1, 32, 512, 512), processes=4):
    """create a large zarr array to contain the stitched image. assumes that we are only stitching in x and that
    each tile is the same size. registration is done using stage coordinates."""
    path_to_raw_data = Path(path_to_raw_data)
    stack_dirs = sorted(path_to_raw_data.glob(f'stack_{stack_number}*'))
    n_tiles = len(stack_dirs)

    """figure out the size of the zarr we need to create by parsing metadata"""
    # do we have long, short, or both cameras?
    channels = []
    have_long = len(sorted(stack_dirs[0].glob('Cam_long*'))) > 0
    if have_long:
        channels.append('long')
    have_short = len(sorted(stack_dirs[0].glob('Cam_short*'))) > 0
    if have_short:
        channels.append('short')
    n_channels = len(channels)
    cam_to_read_for_metadata = 'long' if have_long else 'short'

    # figure out how many time points we have by counting .h5 files---assumes all stacks and have same
    # number of time points.
    if time_points is None:
        n_time_points = len(sorted(stack_dirs[0].glob(f'*{cam_to_read_for_metadata}*.h5')))
        time_points = np.arange(n_time_points)
    else:
        n_time_points = len(time_points)

    # extract the x positions and sizes of the tiles in pixels
    x_start_px_arr = np.zeros(n_tiles)
    for i, stack_dir in enumerate(stack_dirs):
        # read first file
        path_to_json = Path(stack_dir) / f'Cam_{cam_to_read_for_metadata}_00000.json'
        metadata = extract_metadata(path_to_json)
        x_start_px_arr[i] = int(metadata['x_start_um'] / metadata['xy_voxel_size'])
        if i == 0:
            x_size_px = int(metadata['x_size_px'])

            # also collect the sizes in the y and z directions. assumed the same for all tiles.
            big_y_size = int(metadata['y_size_px'])
            big_z_size = int(metadata['z_size_px'])

    # shift x positions to start as zero
    x_start_px_arr -= x_start_px_arr[0]
    big_x_size = int(x_start_px_arr[-1] + x_size_px)
    big_shape = (n_time_points, n_channels, big_z_size, big_x_size, big_y_size, )

    # if the user passes chunks=None, chunk in planes
    if chunks is None:
        chunks = (1, 1, 1, big_x_size, big_y_size)

    # create the output zarr. WARNING: overwrites existing file. This is ok because this file is temporary.
    big_stack = zarr.create_array(store=path_to_output_zarr, shape=big_shape, chunks=chunks, dtype='uint16', overwrite=True)

    """loop over tiles, read from the h5, and store in the zarr"""
    for i, stack_dir in enumerate(stack_dirs):
        """parallelize the reading and writing for other axes"""
        parameter_list = []
        for t in range(n_time_points):
            for c, channel in enumerate(channels):
                # read the h5 file to extract image stack
                time_point_str = str(time_points[t]).zfill(5)
                im_str = f'Cam_{channel}_' + time_point_str + '.lux.h5'
                path_to_h5 = stack_dir / im_str
                if processes > 1:
                    # use multiprocessing. store various parameters into a list
                    parameter_list.append([path_to_output_zarr, path_to_h5, t, c, x_start_px_arr[i], x_start_px_arr[i]+x_size_px])
                else:
                    # serial loop
                    big_stack[t, c, :, int(x_start_px_arr[i]):int(x_start_px_arr[i] + x_size_px), :] = read_h5(path_to_h5)
        if processes > 1:
            with Pool(processes=processes, initializer=init_worker, initargs=(path_to_output_zarr,)) as pool:
                _ = pool.map(read_h5_and_write_to_zarr, parameter_list)


    return


def init_worker(path_to_output_zarr):
    global big_stack
    big_stack = zarr.open(path_to_output_zarr, mode='r+')


def read_h5_and_write_to_zarr(parameters):
    # unpack parameters
    path_to_zarr, path_to_h5, t, c, x_start, x_end = parameters

    """open the zarr"""
    #big_stack = zarr.open(path_to_zarr, mode='r+')
    big_stack[t, c, :, int(x_start):int(x_end), :] = read_h5(path_to_h5)
    return

def create_pyramid_from_zarr(path_to_plain_zarr, path_to_ome_zarr, pyramid_scales=5, chunk_size=None, method='local_mean', downscale=2):
    data = da.from_zarr(path_to_plain_zarr)

    if len(data.shape) == 3:
        data = da.reshape(data, (1, 1,) + data.shape)
    elif len(data.shape) == 4:
        data = da.reshape(data, (1,) + data.shape)

    if chunk_size is not None:
        data = da.rechunk(data, chunks=chunk_size)

    # code modified from Constantine Pape's tutorial
    scaler = DaskScaler()
    scaler.downscale = downscale
    scaler.max_layer = pyramid_scales - 1
    if method == 'local_mean':
        multi_scale_image = scaler.dask_local_mean(data)
    elif method == 'nearest':
        multi_scale_image = scaler.nearest(data)
    else:
        raise ValueError('currently supported scaling methods are: [local_mean, nearest]')

    # create the ome zarr file. OVERWRITES!
    loc = parse_url(path_to_ome_zarr, mode="w")

    # create a zarr root level group at the file path
    group = zarr.group(loc.store, overwrite=True)

    # write the actual data
    write_multiscale(multi_scale_image, group)

    return


class DaskScaler(Scaler):
    """implement local mean downsampling on dask arrays using map blocks"""
    def dask_local_mean(self,  base: np.ndarray) -> List[np.ndarray]:
        rv = [base]
        stack_dims = base.ndim - 2
        factors = (*(1,) * stack_dims, *(self.downscale, self.downscale))
        for i in range(self.max_layer):
            rv.append(dask_downscale_local_mean(rv[-1], factors=factors).astype(base.dtype))
        return rv


def dask_downscale_local_mean(data, factors):
    # use a map_blocks wrapper around the skimage downscale_local_mean function.
    # If we can compute the final size of the arrays ahead of time,
    # I think we can avoid the compute call here and reduce memory usage.
    # At the moment, without the compute call there
    # is an error due to dask telling the zarr writer that the size of the
    # downscaled arrays doesn't change, when they actually do.

    # compute downscaling on one slice to get the output shape. use this to construct a "meta" for the map_blocks call.
    one_slice = da.map_blocks(downscale_local_mean, data[0, 0, 0], factors=factors[3:]).compute()
    downscaled_shape = data.shape[:3] + one_slice.shape
    meta = da.zeros(shape=downscaled_shape, dtype=data.dtype, chunks=(1, 1, 1,) + one_slice.shape)
    return da.map_blocks(downscale_local_mean, data, factors=factors, meta=meta, chunks=(1, 1, 1,) + one_slice.shape)#.compute()



