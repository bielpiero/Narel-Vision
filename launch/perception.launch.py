import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration as Arg
from launch_ros.actions import Node

def generate_launch_description():
    config = os.path.join(get_package_share_directory('narel_vision'), 'config', 'config.yaml')
    arguments = [DeclareLaunchArgument(name, default_value=value) for name, value in (('config', config), ('camera_x', '0.0'), ('camera_y', '0.0'), ('camera_z', '0.73'), ('camera_roll', '0.0'), ('camera_pitch', '0.0'), ('camera_yaw', '0.0'))]
    camera_tf = Node(package='tf2_ros', executable='static_transform_publisher', arguments=['--x', Arg('camera_x'), '--y', Arg('camera_y'), '--z', Arg('camera_z'), '--roll', Arg('camera_roll'), '--pitch', Arg('camera_pitch'), '--yaw', Arg('camera_yaw'), '--frame-id', 'base_link', '--child-frame-id', 'camera_link'])
    perception = Node(package='narel_vision', executable='perception_node', output='screen', parameters=[{'config': Arg('config')}])
    return LaunchDescription([*arguments, camera_tf, perception])
