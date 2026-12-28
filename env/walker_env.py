"""
Walker2D custom Gymnasium environment using PyBullet.

The robot is a planar biped: it moves forward along world +y, up along z,
and its torso leans by rotating about x. Three passive "root" joints keep it
in that plane; only the six leg joints have motors.

Observation space: 22-dimensional vector
    [0]    torso height (m)
    [1]    torso pitch (rad)
    [2:8]  joint angles (rad): right hip, knee, ankle, left hip, knee, ankle
    [8:14] joint velocities (rad/s), same order
    [14]   forward velocity (m/s, world +y)
    [15]   lateral velocity (m/s, world x; zero for this planar robot)
    [16]   vertical velocity (m/s)
    [17]   pitch rate (rad/s)
    [18]   left foot contact (binary)
    [19]   right foot contact (binary)
    [20]   left hip angle (rad)
    [21]   right hip angle (rad)

Action space: 6-dimensional vector in [-1, 1]
    Torques for the six leg joints, in the order above.

Episode ends when:
    - torso height < 0.8 m  (robot fell)
    - |torso pitch| > 1.0 rad  (robot tipped)
    - 1000 steps elapsed (truncation)
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False

from env.reward_functions import dense_reward


WALKER_URDF = os.path.join(
    os.path.dirname(__file__), "assets", "walker2d.urdf"
)


class Walker2DEnv(gym.Env):
    """
    PyBullet bipedal walker environment with a Gymnasium API.

    Parameters
    ----------
    reward_fn : callable, optional
        A function with signature (obs, action, info) -> float.
        Defaults to the dense reward function.
    render_mode : str, optional
        "human" for GUI window, "rgb_array" for pixel output,
        or None (default) for headless (fastest) mode.
    max_episode_steps : int
        Maximum number of steps per episode. Default 1000.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    OBS_DIM = 22
    ACT_DIM = 6
    MAX_HEIGHT_FALL = 0.8      # m  -- episode ends below this
    MAX_PITCH = 1.0            # rad -- episode ends above this
    SIM_HZ = 240               # physics steps per second
    CTRL_HZ = 60               # agent control steps per second
    SIM_PER_CTRL = SIM_HZ // CTRL_HZ   # = 4
    TORQUE_SCALE = 100.0       # scale action [-1,1] to [-100, 100] Nm
    START_DROP = -0.304        # lowers the root so the feet start on the ground
    LEG_JOINTS = (
        "torso_to_rightleg", "r_knee", "r_ankle",
        "torso_to_leftleg", "l_knee", "l_ankle",
    )

    def __init__(
        self,
        reward_fn=None,
        render_mode=None,
        max_episode_steps=1000,
    ):
        if not PYBULLET_AVAILABLE:
            raise ImportError(
                "pybullet is not installed. "
                "Run:  pip install pybullet"
            )

        super().__init__()
        self.reward_fn = reward_fn if reward_fn is not None else dense_reward
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self._step_count = 0
        self._physics_client = None

        # Observation space: all floats, generous bounds
        obs_high = np.full(self.OBS_DIM, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(
            -obs_high, obs_high, dtype=np.float32
        )

        # Action space: torques scaled to [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.ACT_DIM,),
            dtype=np.float32,
        )

        self._setup_physics()

    # -----------------------------------------------------------------
    # Public Gymnasium API
    # -----------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self._load_robot()
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        torques = action * self.TORQUE_SCALE

        # PyBullet clears applied torques after every physics step,
        # so they must be re-applied on each substep.
        for _ in range(self.SIM_PER_CTRL):
            p.setJointMotorControlArray(
                self._robot,
                self._leg_ids,
                p.TORQUE_CONTROL,
                forces=torques.tolist(),
                physicsClientId=self._physics_client,
            )
            p.stepSimulation(physicsClientId=self._physics_client)

        obs = self._get_obs()
        info = self._get_info(obs)
        reward = float(self.reward_fn(obs, action, info))

        self._step_count += 1
        terminated = self._is_terminal(obs)
        truncated = self._step_count >= self.max_episode_steps

        if self.render_mode == "human":
            p.resetDebugVisualizerCamera(
                cameraDistance=3.0,
                cameraYaw=90,
                cameraPitch=-20,
                cameraTargetPosition=info["torso_pos"],
                physicsClientId=self._physics_client,
            )

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        w, h = 640, 480
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=self._torso_state()[0],
            distance=3.0,
            yaw=90,  # side-on view of the walking plane
            pitch=-10,
            roll=0,
            upAxisIndex=2,
            physicsClientId=self._physics_client,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=60, aspect=w / h, nearVal=0.1, farVal=100,
            physicsClientId=self._physics_client,
        )
        _, _, px, _, _ = p.getCameraImage(
            w, h, view, proj, physicsClientId=self._physics_client
        )
        return np.array(px, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]

    def close(self):
        if self._physics_client is not None:
            try:
                p.disconnect(physicsClientId=self._physics_client)
            except Exception:
                pass
            self._physics_client = None

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _setup_physics(self):
        """Connect to a PyBullet physics server."""
        if self.render_mode == "human":
            self._physics_client = p.connect(p.GUI)
            p.resetDebugVisualizerCamera(3.0, 90, -10, [0, 0, 1])
        else:
            self._physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(),
            physicsClientId=self._physics_client,
        )
        p.setGravity(0, 0, -9.81, physicsClientId=self._physics_client)
        p.setTimeStep(
            1.0 / self.SIM_HZ, physicsClientId=self._physics_client
        )
        self._plane = p.loadURDF(
            "plane.urdf", physicsClientId=self._physics_client
        )
        self._robot = None

    def _load_robot(self):
        """Remove and reload the walker robot at its start pose."""
        if self._robot is not None:
            p.removeBody(self._robot, physicsClientId=self._physics_client)

        # The URDF already places the torso 1.4 m above its root, and the
        # root link has zero mass, so the root stays fixed at the origin.
        self._robot = p.loadURDF(
            WALKER_URDF,
            [0, 0, 0],
            useFixedBase=True,
            physicsClientId=self._physics_client,
        )

        # Look joints up by name so their order in the URDF cannot mislead us
        joints, links = {}, {}
        for j in range(p.getNumJoints(self._robot, physicsClientId=self._physics_client)):
            info = p.getJointInfo(self._robot, j, physicsClientId=self._physics_client)
            joints[info[1].decode()] = j
            links[info[12].decode()] = j
        self._leg_ids = [joints[n] for n in self.LEG_JOINTS]
        self._pitch_joint = joints["torso_to_z"]
        self._torso = links["torso"]
        self._left_foot = links["l_foot"]
        self._right_foot = links["r_foot"]

        # Switch off PyBullet's default motors on every joint
        for j in joints.values():
            p.setJointMotorControl2(
                self._robot, j, p.VELOCITY_CONTROL, force=0,
                physicsClientId=self._physics_client,
            )
        p.resetJointState(
            self._robot, joints["z_to_y"], self.START_DROP,
            physicsClientId=self._physics_client,
        )
        p.performCollisionDetection(physicsClientId=self._physics_client)

    def _torso_state(self):
        """World position and linear velocity of the torso."""
        state = p.getLinkState(
            self._robot, self._torso, computeLinkVelocity=1,
            computeForwardKinematics=1,
            physicsClientId=self._physics_client,
        )
        return state[0], state[6]

    def _foot_contact(self, link):
        return int(len(p.getContactPoints(
            self._robot, self._plane, link, -1,
            physicsClientId=self._physics_client,
        )) > 0)

    def _get_obs(self):
        """Build the 22-dim observation vector from PyBullet state."""
        pos, vel = self._torso_state()
        pitch, pitch_rate = p.getJointState(
            self._robot, self._pitch_joint,
            physicsClientId=self._physics_client,
        )[:2]
        # The pitch joint is continuous, so wrap the angle into [-pi, pi]
        pitch = np.arctan2(np.sin(pitch), np.cos(pitch))

        joint_states = p.getJointStates(
            self._robot, self._leg_ids,
            physicsClientId=self._physics_client,
        )
        joint_angles = np.array([js[0] for js in joint_states], dtype=np.float32)
        joint_vels = np.array([js[1] for js in joint_states], dtype=np.float32)

        return np.concatenate([
            [pos[2]],                               # [0]  torso height
            [pitch],                                # [1]  torso pitch
            joint_angles,                           # [2:8]
            joint_vels,                             # [8:14]
            [vel[1]],                               # [14] forward velocity
            [vel[0]],                               # [15] lateral velocity
            [vel[2]],                               # [16] vertical velocity
            [pitch_rate],                           # [17] pitch rate
            [self._foot_contact(self._left_foot)],  # [18]
            [self._foot_contact(self._right_foot)], # [19]
            [joint_angles[3]],                      # [20] left hip
            [joint_angles[0]],                      # [21] right hip
        ]).astype(np.float32)

    def _get_info(self, obs):
        pos, _ = self._torso_state()
        return {
            "torso_pos": list(pos),
            "torso_height": float(obs[0]),
            "torso_pitch": float(obs[1]),
            "forward_velocity": float(obs[14]),
        }

    def _is_terminal(self, obs):
        height = obs[0]
        pitch = obs[1]
        return bool(height < self.MAX_HEIGHT_FALL or abs(pitch) > self.MAX_PITCH)
