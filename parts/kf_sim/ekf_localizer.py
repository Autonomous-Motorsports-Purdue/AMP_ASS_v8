import time
import math
import numpy as np

DEFAULT_HZ = 50
NUM_STATES = 5
# TODO: find these offsets
# these are the position of each GPS in the KART BODY FRAME
# (x forward along the kart heading, y to the left), relative to the
# point the state vector tracks
ZED_GPS_OFFSET_M = (0.1, 0.25) # offset of the ZED gps from where position is measured from
GEM_GPS_OFFSET_M = (0.1, -0.25) # offset of the GEM gps from where position is measured from

# Measured 2026-12-12 with imu_allan.py on a 14 min stationary log (logs/white_noise.csv, see
# docs/imu_noise_results.md). Units: m/s^2/sqrt(Hz) and rad/s/sqrt(Hz), i.e. noise densities, which is
# what make_Q's sigma^2 * dt expects. Datasheet typicals were 1.47e-3 and 2.44e-4; measured values sit
# within 20 % of them. Linear accel is the hub's gravity-removed output, so this includes its fusion noise.
# TODO: these are bench values with the IMU on a table. Vibration on the kart will raise the effective
# accel noise well above this; treat it as the floor and tune up from kart data.
ACCEL_STDEV = 1.67e-3   # larger of ax (1.668e-3) and ay (1.490e-3), 95% CI 1.638e-3 to 1.699e-3
GYRO_STDEV = 2.0e-4     # gz, 95% CI 1.959e-4 to 2.041e-4
# CEP of ZED_F9P = 0.01 m, standard dev of ZED_F9P = 0.00849 m
ZED_GPS_STDEV = 0.00849
# CEP of GEM1305 = 0.02 m, standard dev of GEM1305 = 0.01698
GEM_GPS_STDEV = 0.01698

# TODO: tune these
INIT_POSITION_STDEV = 0.5 # need to tune as needed
INIT_HEADING_STDEV = math.radians(5)  # random guess, will prob have to tune as needed
INIT_FWD_VEL_STDEV = 0.01 # very low cus kart should start stationary
INIT_GYRO_BIAS_STDEV = math.radians(3) # will prob have to tune as needed

# TODO: need to find
DRIVE_ENC_STDEV = 0.05

# represents the stddev of the amount the bias increases per sec
# TODO: need to find allan variance of this with varying time intervals (need prob at least 6 hours of data according to claude)
# using the points in the allan graph with slop roughly 1/2, find regression line (x and y of line are still log(t) and log(sigma))
# evaluate the line at t=3
# equation sigma(t)=K*sqrt(t/3) gives K=sigma(t) at t=3
# K is bias_walk_rate_stdev
# (gyro_stdev was verified this way on 2026-12-12, see above.)
# MEASURED 2026-12-12 from a 7.75 h overnight stationary log (logs/overnight.csv, docs/imu_noise_results.md).
# The gz Allan curve never shows a real +1/2 region: the bias floor (instability) is 2.4e-5 rad/s and is
# only reached at tau = 1400 s, so the bias barely moves. Two readings agree on the order of magnitude:
#   +1/2 fit on the last points   7.0e-7 rad/s/sqrt(s)   (only two points, weak)
#   floor / sqrt(1400 s)          1.0e-6 rad/s/sqrt(s)
# 2e-6 is that with ~2x margin for kart vibration and engine heat, which the table test cannot show.
# Too small is the worse error (the filter stops tracking a moving bias), so lean high, not low.
# The old value 3.4e-5 was a guess, about 30x too large.
BIAS_WALK_RATE_STDEV = 2e-6


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

# Rotates a 2D vector counter-clockwise by a given angle in radians
def rotate_2d_vector(vector, angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    R = np.array(((c, -s), (s, c)))
    return R @ vector

class EKF_Localizer:
    """
    state vector: 
        position_x (eastward meters relative to first waypoint)
        position_y (northward meters relative to first waypoint)
        heading (radians according to unit circle, with east being 0rad)
        forward_vel (meters/sec velocity in the direction of the heading of the kart)
        gyro_bias (rad/sec representing the estimated bias of the gyro)

    position_x and position_y represent position of center of 2 gps's
    angular velocity of kart is not in state vector, it is just stored separately as instance data

    the 2 GPSs on the kart
    ZED-F9P
    GEM1305
    """
    def __init__(self, start_x, start_y, start_heading, dist_between_gps):
        self.dist_between_gps = dist_between_gps
        self.x = np.array([start_x, start_y, start_heading, 0, 0], dtype=float)

        # H matricies to convert state vector x into sensor measurement
        # drive encoder measurement
        self.H_enc = np.array([
            [0, 0, 0, 1, 0]
        ])
        # H matrix for gps position is calculated dynamically b/c 
        # h(x) for gps is nonlinear
        # and its linearization H_gps changes based on heading

        # R matricies representing covariance of each sensor measurement
        self.R_gps_zed = np.array([
            [ZED_GPS_STDEV ** 2, 0],
            [0, ZED_GPS_STDEV ** 2]
        ])
        self.R_gps_gem = np.array([
            [GEM_GPS_STDEV ** 2, 0],
            [0, GEM_GPS_STDEV ** 2]
        ])

        
        # TODO: need to find drive encoder velocity covariance with data
        self.R_enc = np.asarray([[DRIVE_ENC_STDEV ** 2]])

        # matrix representing covariance of error between current estimated state and true state
        # these are 1-sigma guesses at how wrong the starting state is: how far
        # off (start_x, start_y, start_heading) are, plus the fact that forward
        self.est_error_cov = np.diag([
            INIT_POSITION_STDEV ** 2,
            INIT_POSITION_STDEV ** 2,
            INIT_HEADING_STDEV ** 2, # dont want to actually do math for this, will prob need to tune as needed
            INIT_FWD_VEL_STDEV ** 2, # very confident cus it should be 0 (kart starts stationary)
            INIT_GYRO_BIAS_STDEV ** 2, # idk
        ])

        self.prev_update_time = None
        self.last_gyro_heading_vel = 0.0

    # Q changes based on dt from last frame so need to rebuild every frame
    # returns nxn matrix
    def make_Q(self, dt):
        Q = np.zeros((NUM_STATES, NUM_STATES))
        Q[0,0] = Q[1,1] = 1e-9 # numerical padding
        Q[2,2] = (GYRO_STDEV ** 2) * dt
        Q[3,3] = (ACCEL_STDEV ** 2) * dt
        Q[4,4] = (BIAS_WALK_RATE_STDEV ** 2) * dt
        return Q
   
    # h(x) = [pos_x, pos_y] + R(heading) @ offset_body
    # this returns the predicted gps position and the H matrix b/c h(x) is a nonlinear function
    # so it is better to directly evaluate predicted_gps_position than to use H to find linearized version
    # kart_to_gps_offset should be a tuple with 2 elements
    def make_h_and_H_gps(self, kart_to_gps_offset: tuple[float, float]):
        heading = self.x[2]
        c, s = math.cos(heading), math.sin(heading)
        lx, ly = kart_to_gps_offset

        predicted_gps_pos = self.x[0:2] + rotate_2d_vector(np.array(kart_to_gps_offset, dtype=float), heading)

        H = np.zeros((2, NUM_STATES))
        H[0,0] = 1.0
        H[1,1] = 1.0
        H[0,2] = -lx * s - ly * c
        H[1,2] =  lx * c - ly * s
        return predicted_gps_pos, H

    # predicts the next state with euler integration
    def predict_next_state(self, x, dt: float, accel_fwd: float, ang_vel_gyro: float):
        assert x.shape == (NUM_STATES,)
        pos_x, pos_y, heading, speed_fwd, bias_gyro = x

        heading_rate = ang_vel_gyro - bias_gyro

        pos_x += speed_fwd * math.cos(heading) * dt
        pos_y += speed_fwd * math.sin(heading) * dt
        speed_fwd += accel_fwd * dt
        heading = wrap(heading + heading_rate * dt)
        return np.array([pos_x, pos_y, heading, speed_fwd, bias_gyro])


    # F is the jacobian of function f(x, u) with respect to x taken at x
    # f(x, u) is the function specifying the euler integration used in predict_next_state
    # this needs to be recalculated every loop because F is a linearization of partial derivative of f(x, u)
    # because f(x, u) is a nonlinear function (as seen below with the cos and sin)
    # the partials are taken at the current heading and speed
    # F is nxn matrix
    def build_F(self, x, dt: float, accel_fwd: float, ang_vel_gyro: float):
        assert x.shape == (NUM_STATES,)
        pos_x, pos_y, heading, speed_fwd, bias_gyro = x

        cos = math.cos(heading)
        sin = math.sin(heading)

        F = np.eye(NUM_STATES)
        F[0,2] = -speed_fwd * sin * dt
        F[0,3] = cos * dt
        F[1,2] = speed_fwd * cos * dt
        F[1,3] = sin * dt
        F[2,4] = -dt
        return F

    # uses F and Q to update the error covariance
    # (the covariance would normally grow)
    # this is a standard formula
    def propogate_error_through_model(self, x, dt: float, accel_fwd: float, ang_vel_gyro: float):
        assert x.shape == (NUM_STATES,)
        F = self.build_F(x, dt, accel_fwd, ang_vel_gyro)
        Q = self.make_Q(dt)
        return F @ self.est_error_cov @ F.T + Q

    # calculates the kalman gain matrix of a specific measurement given:
    # the estimated state error covariance matrix (nxn matrix)
    # H (matrix to convert x into measurement dimensions)
    # R (covariance of measurement, this is property of sensor)
    # returns an nxm matrix where n is NUM_STATES and m is num sensor measurements
    def calculate_kalman_gain(self, est_error_cov, H, R):
        assert est_error_cov.shape == (NUM_STATES,NUM_STATES)
        assert H.shape[0] == R.shape[0] == R.shape[1]
        assert H.shape[1] == NUM_STATES
        #          nxn         nxm                mxn       nxn        nxm  mxm
        return est_error_cov @ H.T @ np.linalg.inv(H @ est_error_cov @ H.T + R)

    # updates the state when a measurement comes in according to the kalman_gain
    # added predicted_measurement so a nonlinear h(x) can be
    # passed in; when it is None this behaves exactly as before)
    # kalman_gain: nxm
    # measurement: m
    # H: mxn
    # returns new state vector (vector w n entries)
    def update_state_with_measurement(self, x, kalman_gain, measurement, H, predicted_measurement=None):
        assert x.shape == (NUM_STATES,)
        num_measurements = measurement.shape[0]
        assert kalman_gain.shape == (NUM_STATES,num_measurements)
        assert H.shape == (num_measurements,NUM_STATES)
        
        if predicted_measurement is None:
            # mx1                  mxn nx1
            predicted_measurement = H @ x
        innovation = measurement - predicted_measurement
        #              nxm          mx1
        x_new = x + kalman_gain @ innovation
        x_new[2] = wrap(x_new[2])
        return x_new

    # updates the covariance of the estimated state after recieving a measurement
    # (the covariance would normally shrink)
    # kalman gain: nxm
    # H: mxn
    # prev_error: nxn
    # returns new error, so nxn
    def update_error_after_measurement(self, kalman_gain, H, prev_error):
        assert kalman_gain.shape == (NUM_STATES,H.shape[0])
        assert H.shape[1] == NUM_STATES
        assert prev_error.shape == (NUM_STATES,NUM_STATES)
        new_error = (np.eye(NUM_STATES) - kalman_gain @ H) @ prev_error
        return 0.5 * (new_error + new_error.T)

    # imu_accel is [ax, ay], (control input to the prediction)
    # gyro_heading_vel is scalar (control input to the prediction)
    # gps_position is [eastward meters, northward meters] 
    # drive_encoder_vel is scalar (measurement)
    # cur_time is in seconds
    def update(self, imu_accel, gyro_heading_vel, gps_zed_position, gps_gem_position, drive_encoder_vel, cur_time=None):
        cur_time = cur_time if cur_time is not None else time.monotonic()
        dt = cur_time - self.prev_update_time if self.prev_update_time is not None else 1. / DEFAULT_HZ

        # update state with model and update error covariance when either accel or gyro is not null
        if imu_accel is not None or gyro_heading_vel is not None:
            self.prev_update_time = cur_time
            # if imu accel data is None, assume 0 accel (not sure if there is a better way to do this)
            # TODO: change to assume previous accel
            accel_x, accel_y = imu_accel if imu_accel is not None else (0, 0)
            # if gyro data is None, assume previous gyro data (not sure if there is a better way to do this)
            self.last_gyro_heading_vel = gyro_heading_vel if gyro_heading_vel is not None else self.last_gyro_heading_vel
            self.est_error_cov = self.propogate_error_through_model(self.x, dt, accel_x, self.last_gyro_heading_vel)
            self.x = self.predict_next_state(self.x, dt, accel_x, self.last_gyro_heading_vel)

        # update state with measurements and update error covariance
        # read in gps position measurement(s)
        gps_info = [] # list of tuples (position, R, offset from kart)
        if gps_zed_position is not None:
            gps_info.append((gps_zed_position, self.R_gps_zed, ZED_GPS_OFFSET_M))
        if gps_gem_position is not None:
            gps_info.append((gps_gem_position, self.R_gps_gem, GEM_GPS_OFFSET_M))
        for gps_pos, gps_R, gps_offset in gps_info:
            predicted_gps_pos, H_gps = self.make_h_and_H_gps(gps_offset)
            kalman_gain = self.calculate_kalman_gain(self.est_error_cov, H_gps, gps_R)
            self.x = self.update_state_with_measurement(
                self.x,
                kalman_gain,
                np.asarray(gps_pos, dtype=float),
                H_gps,
                predicted_measurement=predicted_gps_pos,
            )
            self.est_error_cov = self.update_error_after_measurement(kalman_gain, H_gps, self.est_error_cov)

        # update state with drive encoder measurement
        if drive_encoder_vel is not None:
            kalman_gain = self.calculate_kalman_gain(self.est_error_cov, self.H_enc, self.R_enc)
            self.x = self.update_state_with_measurement(self.x, kalman_gain, np.array([drive_encoder_vel]), self.H_enc)
            self.est_error_cov = self.update_error_after_measurement(kalman_gain, self.H_enc, self.est_error_cov)

    # get x, y of the kart in meters relative to first waypoint
    def get_position(self):
        return self.x[0], self.x[1]

    # get heading in radians of the kart according to unit circle convention
    # 0 rad is east, increasing counter clockwise
    def get_heading_rad(self):
        return self.x[2]

    # get heading in degrees of kart according to compass direction
    # 0 deg is north, increasing clockwise
    def get_compass_heading_deg(self):
        rad_from_north = wrap(self.get_heading_rad() - 0.5 * math.pi) # [-pi, pi]
        deg_from_north = math.degrees(rad_from_north) # [-180, 180]
        deg_from_north_clockwise = -deg_from_north # [-180, 180]
        return deg_from_north_clockwise

   # get the velocity in meters/sec of kart that is in direction of kart heading
    def get_tangential_vel(self):
        return self.x[3]

    # get the angular velocity in rad/sec of kart with positive being counter clockwise rotation
    def get_angular_vel_rad(self):
        return self.last_gyro_heading_vel - self.x[4]

    # get the angular velocity in deg/sec of kart with positive being clockwise
    def get_angular_vel_deg(self):
        rad = self.get_angular_vel_rad()
        return -math.degrees(rad)