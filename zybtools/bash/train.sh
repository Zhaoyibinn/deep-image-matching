

for working_dir in  tum_pioneer_360_less; 
do
	python demo.py --dir "data_test/tum/${working_dir}" --pipeline superpoint+lightglue --force --camera_options "data_test/tum/${working_dir}/camera_options.yaml"
	python demo.py --dir "data_test/tum/${working_dir}" --pipeline sift+kornia_matcher --force --camera_options "data_test/tum/${working_dir}/camera_options.yaml"
	python demo.py --dir "data_test/tum/${working_dir}" --pipeline disk+lightglue --force --camera_options "data_test/tum/${working_dir}/camera_options.yaml"
	python demo.py --dir "data_test/tum/${working_dir}" --pipeline superpoint+kornia_matcher --force --camera_options "data_test/tum/${working_dir}/camera_options.yaml"
	python demo.py --dir "data_test/tum/${working_dir}" --pipeline orb+kornia_matcher --force --camera_options "data_test/tum/${working_dir}/camera_options.yaml"

	
	
	cd "data_test/tum/${working_dir}"
	bash /home/zhaoyibin/3DRE/dalunwen/deep-image-matching/zybtools/bash/colmap.sh
	cd /home/zhaoyibin/3DRE/dalunwen/deep-image-matching

	
done




# python demo.py --dir data_test/tum_360_less --pipeline sift+kornia_matcher --force --camera_options data_test/tum_360_less/camera_options.yaml
# python demo.py --dir data_test/tum_360_less --pipeline superpoint+kornia_matcher --force --camera_options data_test/tum_360_less/camera_options.yaml
# python demo.py --dir data_test/tum_360_less --pipeline disk+lightglue --force --camera_options data_test/tum_360_less/camera_options.yaml
