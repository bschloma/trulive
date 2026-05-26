from readwrite import create_pyramid_from_zarr


path_to_plain_zarr = r'G:\TruLive RAID6-1\Garcia Lab\Brandon\2026_03_10_hmlDelta-mCherry_shineGal4_high1_UAS-SINV-GFP_timeseries\2026-03-10_172121\tmp.zarr'
path_to_ome_zarr = r'G:\TruLive RAID6-1\Garcia Lab\Brandon\2026_03_10_hmlDelta-mCherry_shineGal4_high1_UAS-SINV-GFP_timeseries\2026-03-10_172121\stack_5.ome.zarr'

create_pyramid_from_zarr(path_to_plain_zarr, path_to_ome_zarr)
