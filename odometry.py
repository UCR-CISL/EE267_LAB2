class Odometry:
    def __init__(self):
        # Setup Sensors:
        self.sensors()

        # Add other initialization logic here
        pass

    def sensors(self):  # pylint: disable=no-self-use
        """
        Define the sensor suite required by the detector. The location is defined with respect to the actor center
        -- x axis is longitudinal (forward-backward)
        -- y axis is lateral (left and right)
        -- z axis is vertical
        Unit is in meters

        :return: a list containing the required sensors in the following format:

        [
            {'type': 'sensor.camera.rgb', 'x': 0.7, 'y': -0.4, 'z': 1.60, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                      'width': 300, 'height': 200, 'fov': 100, 'id': 'Left'},

            {'type': 'sensor.camera.rgb', 'x': 0.7, 'y': 0.4, 'z': 1.60, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                      'width': 300, 'height': 200, 'fov': 100, 'id': 'Right'},
        ]

        """
        # Feel free to change the sensor setup to your requirement
        sensors = [
            {'type': 'sensor.camera.rgb', 'x': 0.7, 'y': -0.4, 'z': 1.60, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                      'width': 1280, 'height': 720, 'fov': 100, 'id': 'Left'},

            {'type': 'sensor.camera.rgb', 'x': 0.7, 'y': 0.4, 'z': 1.60, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                      'width': 1280, 'height': 720, 'fov': 100, 'id': 'Right'},
        ]

        return sensors

    def get_pose(self, sensor_data, prev_sensor_data):
        """Compute the pose of the FIRST sensor in sensors() at the current frame, relative to its pose at frame 0.

        Return either a 4x4 matrix or [x, y, z, roll, pitch, yaw] (meters, degrees) in CARLA's sensor axes
        (x forward, y right, z up), or None if there is no estimate (frame 0 is the origin; later frames keep the
        previous estimate). utils/pose.py has pose_to_matrix / matrix_to_pose / relative_pose helpers.
        Note: OpenCV camera axes are x right, y down, z forward; convert before returning.
        """
        # Prev sensor data on initialization would be None
        if prev_sensor_data is None:
            return None

        return None

    
