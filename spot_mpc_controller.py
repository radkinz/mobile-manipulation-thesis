import numpy as np
from scipy.optimize import minimize
import mujoco
import numpy as np

class SpeedMPC:
    def __init__(
        self,
        dt=0.1,
        horizon=10,
        mass=12.0,
        push_min=0.13,
        push_max=0.18,
        vx_des=0.10,
    ):
        self.dt = dt
        self.N = horizon
        self.mass = mass
        self.push_min = push_min
        self.push_max = push_max
        self.vx_des = vx_des

        self.prev_u = 0.14
        self.prev_applied_u = 0.14

        self.push_gain = 1.0
        self.drag = 0.5
        self.max_delta = 0.005

    def dynamics(self, state, u):
        x, vx = state
        ax = self.push_gain * u - self.drag * vx

        x_next = x + self.dt * vx
        vx_next = vx + self.dt * ax

        return np.array([x_next, vx_next])

    def solve(self, x0):
        u0 = np.ones(self.N) * self.prev_u

        def cost(U):
            state = np.array(x0)
            J = 0.0

            for k in range(self.N):
                u = U[k]
                state = self.dynamics(state, u)

                _, vx = state

                speed_error = vx - self.vx_des
                smoothness = (u - self.prev_u) ** 2 if k == 0 else (u - U[k - 1]) ** 2

                J += 100.0 * speed_error**2
                J += 60.0 * smoothness

            return J

        bounds = [(self.push_min, self.push_max)] * self.N

        result = minimize(
            cost,
            u0,
            bounds=bounds,
            method="SLSQP",
            options={"maxiter": 30, "ftol": 1e-4},
        )

        if result.success:
            u_star = result.x[0]
        else:
            u_star = self.prev_u

        # rate limit final applied command
        u_applied = np.clip(
            u_star,
            self.prev_applied_u - self.max_delta,
            self.prev_applied_u + self.max_delta,
        )

        u_applied = np.clip(u_applied, self.push_min, self.push_max)

        self.prev_u = u_star
        self.prev_applied_u = u_applied

        return u_applied

class JointPDController:
    def __init__(self, model, actuator_names, kp=25.0, kd=2.0):
        self.model = model
        self.kp = kp
        self.kd = kd

        self.actuator_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in actuator_names
        ]

        self.qpos_ids = []
        self.qvel_ids = []

        for actuator_id in self.actuator_ids:
            joint_id = model.actuator_trnid[actuator_id, 0]
            self.qpos_ids.append(model.jnt_qposadr[joint_id])
            self.qvel_ids.append(model.jnt_dofadr[joint_id])

        self.qpos_ids = np.array(self.qpos_ids)
        self.qvel_ids = np.array(self.qvel_ids)

    def get_current_q(self, data):
        return data.qpos[self.qpos_ids].copy()

    def compute(self, data, q_des):
        q = data.qpos[self.qpos_ids]
        dq = data.qvel[self.qvel_ids]

        tau = self.kp * (q_des - q) - self.kd * dq

        full_ctrl = np.zeros(self.model.nu)
        for i, actuator_id in enumerate(self.actuator_ids):
            full_ctrl[actuator_id] = tau[i]

        return np.clip(
            full_ctrl,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )

class TrotGaitScheduler:
    def __init__(self, period=0.5, duty_factor=0.6):
        self.period = period
        self.duty_factor = duty_factor
        self.feet = ["fl", "fr", "rl", "rr"]

    def get_contacts(self, t):
        phase = (t % self.period) / self.period

        contacts = {
            "fl": False,
            "fr": False,
            "rl": False,
            "rr": False,
        }

        # diagonal trot pairs
        if phase < self.duty_factor:
            contacts["fl"] = True
            contacts["rr"] = True
        else:
            contacts["fr"] = True
            contacts["rl"] = True

        return contacts


class SimpleBodyMPC:
    """
    Very simplified MPC-like force optimizer.

    It computes vertical + horizontal ground reaction forces for stance feet
    to track body height and forward velocity.

    This is not full quadruped MPC yet, but it is the right starting skeleton.
    """

    def __init__(
        self,
        mass,
        gravity=9.81,
        mu=0.6,
        fz_min=5.0,
        fz_max=250.0,
        desired_height=0.45,
        desired_vx=0.3,
    ):
        self.mass = mass
        self.g = gravity
        self.mu = mu
        self.fz_min = fz_min
        self.fz_max = fz_max
        self.desired_height = desired_height
        self.desired_vx = desired_vx

        self.kp_z = 700.0
        self.kd_z = 80.0
        self.kp_vx = 80.0

    def compute_forces(self, body_pos, body_vel, contacts):
        stance_feet = [foot for foot, is_contact in contacts.items() if is_contact]
        n = len(stance_feet)

        if n == 0:
            return {}

        z = body_pos[2]
        vz = body_vel[2]
        vx = body_vel[0]

        total_fz_des = (
            self.mass * self.g
            + self.kp_z * (self.desired_height - z)
            - self.kd_z * vz
        )

        total_fx_des = self.kp_vx * (self.desired_vx - vx)

        # decision variable: [fx1, fy1, fz1, fx2, fy2, fz2, ...]
        x0 = np.zeros(3 * n)
        for i in range(n):
            x0[3 * i + 2] = total_fz_des / n

        def cost(x):
            forces = x.reshape(n, 3)

            total_force = np.sum(forces, axis=0)

            fx_error = total_force[0] - total_fx_des
            fy_error = total_force[1]
            fz_error = total_force[2] - total_fz_des

            effort = 0.001 * np.sum(forces**2)

            return (
                10.0 * fx_error**2
                + 5.0 * fy_error**2
                + 10.0 * fz_error**2
                + effort
            )

        constraints = []

        for i in range(n):
            fx_i = 3 * i
            fy_i = 3 * i + 1
            fz_i = 3 * i + 2

            # friction cone approximation
            constraints += [
                {"type": "ineq", "fun": lambda x, fx_i=fx_i, fz_i=fz_i: self.mu * x[fz_i] - x[fx_i]},
                {"type": "ineq", "fun": lambda x, fx_i=fx_i, fz_i=fz_i: self.mu * x[fz_i] + x[fx_i]},
                {"type": "ineq", "fun": lambda x, fy_i=fy_i, fz_i=fz_i: self.mu * x[fz_i] - x[fy_i]},
                {"type": "ineq", "fun": lambda x, fy_i=fy_i, fz_i=fz_i: self.mu * x[fz_i] + x[fy_i]},
            ]

        bounds = []
        for _ in range(n):
            bounds += [
                (-self.mu * self.fz_max, self.mu * self.fz_max),
                (-self.mu * self.fz_max, self.mu * self.fz_max),
                (self.fz_min, self.fz_max),
            ]

        result = minimize(cost, x0, bounds=bounds, constraints=constraints, method="SLSQP")

        if not result.success:
            forces = x0.reshape(n, 3)
        else:
            forces = result.x.reshape(n, 3)

        return {foot: forces[i] for i, foot in enumerate(stance_feet)}
