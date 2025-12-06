mkdir colmap

# colmap feature_extractor --ImageReader.camera_model PINHOLE --ImageReader.camera_params 517.3,516.5,318.6,255.3 --ImageReader.single_camera yes --database_path colmap/database.db --image_path images
# colmap feature_extractor --ImageReader.camera_model PINHOLE --ImageReader.camera_params 600.0,600.0,599.5,339.5 --ImageReader.single_camera yes --database_path colmap/database.db --image_path images
colmap feature_extractor --ImageReader.camera_model PINHOLE  --database_path colmap/database.db --ImageReader.camera_params 600.0,600.0,599.5,339.5 --image_path images
# colmap feature_extractor --ImageReader.camera_model PINHOLE --ImageReader.camera_params 535.4,539.2,320.1,247.6 --ImageReader.single_camera yes --database_path colmap/database.db --image_path images
# tum 3

# colmap feature_extractor --ImageReader.camera_model PINHOLE --ImageReader.single_camera yes --database_path colmap/database.db --image_path images

colmap sequential_matcher --database_path colmap/database.db

# colmap mapper --database_path colmap/database.db --image_path images --output_path colmap --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0  --Mapper.ba_refine_extra_params 0
colmap mapper --database_path colmap/database.db --image_path images --output_path colmap 
colmap model_converter --input_path ./colmap/0 --output_path ./colmap/0 --output_type TXT
# python /home/zhaoyibin/3DRE/dalunwen/deep-image-matching/zybtools/pycolmap_sfm.py --database_path colmap/database.db --image_dir images/ --sfm_dir colmap/