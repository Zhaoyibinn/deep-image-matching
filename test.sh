root_path=data_test/vis/tum/360

python demo.py --dir $root_path --pipeline superpoint+lightglue --force --camera_options $root_path/camera_options.yaml -V -s bruteforce
python demo.py --dir $root_path --pipeline sift+kornia_matcher --force --camera_options $root_path/camera_options.yaml -V -s bruteforce
python demo.py --dir $root_path --pipeline orb+kornia_matcher --force --camera_options $root_path/camera_options.yaml -V -s bruteforce
python demo.py --dir $root_path --pipeline superpoint+kornia_matcher --force --camera_options $root_path/camera_options.yaml -V -s bruteforce
python demo.py --dir $root_path --pipeline disk+lightglue --force --camera_options $root_path/camera_options.yaml -V -s bruteforce
