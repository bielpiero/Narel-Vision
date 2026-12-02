from glob import glob
from setuptools import find_packages, setup
package_name = 'narel_vision'
setup(name=package_name, version='0.2.0', packages=find_packages(exclude=['tests']), data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]), ('share/' + package_name, ['package.xml']), ('share/' + package_name + '/launch', glob('launch/*.launch.py')), ('share/' + package_name + '/config', glob('config/*.yaml'))], install_requires=['setuptools', 'numpy', 'scipy', 'pyyaml'], zip_safe=True, maintainer='alvarcasmo', description='NAREL-Vision: RGB-D perception and semantic map refinement for assistive wheelchairs.', extras_require={'test': ['pytest']}, entry_points={'console_scripts': ['perception_node = narel_vision.perception.perception_node:main']})
