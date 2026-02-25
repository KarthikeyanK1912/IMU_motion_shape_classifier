import numpy as np
from scipy.spatial.transform import Rotation as R


def noisy(v, sigma=0.05):
    return v + np.random.normal(0, sigma, v.shape)


def simulate_quaternion_rotation(shape="circle", n=300, dt=0.01):
    """
    Returns simulated IMU accelerometer + gyro using quaternion integration.
    """
    # storage
    acc = []
    gyro = []
    quat = []

    # gravity in world frame
    g = np.array([0, 0, 9.81])

    # base orientation
    q = R.from_quat([0, 0, 0, 1])

    if shape == "circle":
        angles = np.linspace(0, 2*np.pi, n)
        wx = np.zeros(n)
        wy = np.zeros(n)
        wz = np.gradient(angles, dt)

    elif shape == "square":
        wz = np.repeat([1,0,-1,0], n//4)
        wx = np.zeros(n)
        wy = np.zeros(n)

    elif shape == "triangle":
        wz = np.concatenate([
            np.linspace(0,1,n//3),
            np.linspace(1,-1,n//3),
            np.linspace(-1,0,n//3)
        ])
        wx = np.zeros(n)
        wy = np.zeros(n)

    else:
        raise ValueError("Unknown shape")

    # integrate motion
    for i in range(n):
        # angular velocity vector
        omega = np.array([wx[i], wy[i], wz[i]])

        # integrate quaternion
        dq = R.from_rotvec(omega * dt)
        q = q * dq

        # world → body accel (gravity)
        acc_b = q.inv().apply(g)

        acc.append(noisy(acc_b))
        gyro.append(noisy(omega))
        quat.append(q.as_quat())

    return np.array(acc), np.array(gyro), np.array(quat)
