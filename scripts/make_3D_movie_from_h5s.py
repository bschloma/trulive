import napari
import h5py
from glob import glob

data_dir = r'G:\TruLive RAID6-1\Garcia Lab\Brandon\2026_03_10_hmlDelta-mCherry_shineGal4_high1_UAS-SINV-GFP_timeseries\2026-03-10_172121\raw\stack_5-x00-y00_channel_0_obj_bottom'
save_dir = r'G:\TruLive RAID6-1\Garcia Lab\Brandon\2026_03_10_hmlDelta-mCherry_shineGal4_high1_UAS-SINV-GFP_timeseries\2026-03-10_172121\raw\stack_5-x00-y00_channel_0_obj_bottom\renders\2026_03_12-1'
red_files = glob(data_dir + '/*long*.h5')
green_files = glob(data_dir + '/*short*.h5')
contrast_limits_red = (192, 7636)#(138, 65000)#(33, 4791)
contrast_limits_green = (126, 304)
gamma_red = 0.41#0.2
blending = 'additive'
scale = (2, 0.52, 0.52)
camera_angles = (-48.871248097159565, 52.466951902646954, 124.47083301658522)
zoom = 0.9211190688933537
center=(240.0, 598.78, 598.78)
assert len(red_files) == len(green_files)

viewer = napari.Viewer()
viewer.window.resize(2000, 1000)
viewer.scale_bar.visible = True

for i in range(len(red_files)):
    # load images
    red_im = h5py.File(red_files[i], 'r')['Data']
    green_im = h5py.File(green_files[i], 'r')['Data']

    # add images to viewer
    viewer.add_image(red_im, colormap='magenta', blending=blending, contrast_limits=contrast_limits_red, gamma=gamma_red)
    viewer.add_image(green_im, colormap='green', blending=blending, contrast_limits=contrast_limits_green)

    # set up viewer
    viewer.dims.ndisplay = 3
    viewer.camera.center = center
    viewer.camera.zoom = zoom
    viewer.camera.angles = camera_angles
    for layer in viewer.layers:
        layer.scale = scale

    # save screenshot
    viewer.screenshot(path=save_dir + f'/render_{i}.png', size=(1000, 2000))

    # remove layers
    layer_names = [layer.name for layer in viewer.layers]
    for name in layer_names:
        viewer.layers.remove(name)






