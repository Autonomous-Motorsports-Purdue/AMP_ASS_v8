"""Build configuration for the AMP ROS 2 node package."""

from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'ros2_parts'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='ROS 2 nodes for the AMP autonomous software stack.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # -- Sensors ---------------------------------------------------
            'bno086 = nodes.bno086_node:main',
            'frame_publisher = nodes.frame_publisher_node:main',
            'gps = nodes.gps_node:main',
            'gps_csv = nodes.gps_csv_node:main',
            'image_publisher = nodes.image_publisher_node:main',
            'imu = nodes.imu_node:main',
            'lidar = nodes.lidar_node:main',
            'zed_frame_publisher = nodes.zed_frame_publisher_node:main',

            # -- Simulated sensors -----------------------------------------
            'fake_gps = nodes.fake_gps_node:main',
            'fake_imu = nodes.fake_imu_node:main',
            'test = nodes.part_test_node:main',

            # -- Localization ----------------------------------------------
            'ekf_localizer = nodes.ekf_localizer_node:main',
            'gps_to_xy = nodes.gps_to_xy_node:main',
            'heading_fusion = nodes.heading_fusion_node:main',
            'predictive_model = nodes.predictive_model_node:main',
            'xy_to_gps = nodes.xy_to_gps_node:main',

            # -- Perception ------------------------------------------------
            'curve_fit = nodes.curve_fit_node:main',
            'image_cv = nodes.image_cv_node:main',
            'lane_detect = nodes.lane_detect_node:main',
            'onnx = nodes.onnx_node:main',
            'preprocessor = nodes.preprocessor_node:main',
            'segment_model = nodes.segment_model_node:main',
            'translate = nodes.translate_node:main',

            # -- Control ---------------------------------------------------
            'closed_loop_controller = nodes.controller_node:main_closed_loop',
            'control_mux = nodes.control_mux_node:main',
            'cte_controller = nodes.cte_controller_node:main',
            'gps_pid = nodes.gps_pid_node:main',
            'mpc_part = nodes.controller_node:main',
            'pure_pursuit = nodes.pure_pursuit_node:main',
            'pure_pursuit_controller = nodes.pure_pursuit_controller_node:main',

            # -- Actuation -------------------------------------------------
            'uart = nodes.uart_node:main',
            'uart_backup = nodes.uart_backup_node:main',
            'uart_backup2 = nodes.uart_backup2_node:main',

            # -- Telemetry, logging and visualization ----------------------
            'gps_visualizer = nodes.gps_visualizer_node:main',
            'gstreamer_video_sync = nodes.gstreamer_video_sync_node:main',
            'health_check = nodes.health_check_node:main',
            'imu_visualizer = nodes.imu_visualizer_node:main',
            'log = nodes.log_node:main',
            'logger = nodes.logger_node:main',
            'logger2 = nodes.logger2_node:main',
            'logger_gps = nodes.logger_gps_node:main',
            'loop_clock = nodes.loop_clock_node:main',
            'threaded_socket_pub = nodes.threaded_socket_pub_node:main',
        ],
    },
)
