from setuptools import setup

package_name = 'my_car_actuation'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vardhan',
    maintainer_email='vardhan@todo.todo',
    description='Direct Jetson Orin Nano skid-steer IBT-2 driver and encoder publisher.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'skid_steer_driver = my_car_actuation.skid_steer_driver_node:main',
            'wheel_encoder = my_car_actuation.wheel_encoder_node:main',
        ],
    },
)
