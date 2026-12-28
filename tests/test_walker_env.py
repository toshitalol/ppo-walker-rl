"""Sanity checks for the walker: run with  python -m pytest"""

import numpy as np
import pybullet as p
import pytest

from env.walker_env import Walker2DEnv


@pytest.fixture
def env():
    e = Walker2DEnv()
    e.reset(seed=0)
    yield e
    e.close()


def rollout(env, action, max_steps=1000):
    for step in range(1, max_steps + 1):
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return obs, info, step, terminated


def test_starts_upright_on_its_feet(env):
    obs, _ = env.reset()
    assert 1.0 < obs[0] < 1.2
    assert abs(obs[1]) < 0.01
    env.step(np.zeros(6))
    obs = env._get_obs()
    assert obs[18] == 1 and obs[19] == 1


def test_a_limp_robot_falls_and_ends_the_episode(env):
    obs, _, steps, terminated = rollout(env, np.zeros(6))
    assert terminated and steps < 300


def test_motors_are_on_the_six_leg_joints(env):
    names = [
        p.getJointInfo(env._robot, j, physicsClientId=env._physics_client)[1].decode()
        for j in env._leg_ids
    ]
    assert names == list(env.LEG_JOINTS)


@pytest.mark.parametrize("joint", range(6))
def test_each_action_moves_its_own_joint(joint):
    def angle(value):
        e = Walker2DEnv()
        e.reset()
        action = np.zeros(6)
        action[joint] = value
        obs = e.step(action)[0]
        e.close()
        return obs[2 + joint]

    assert angle(1.0) > angle(-1.0)


def test_forward_is_world_y(env):
    state = env._torso_state()[0]
    # slide the passive forward joint: the torso must move along +y
    p.resetJointState(env._robot, 0, 0.5, physicsClientId=env._physics_client)
    moved = env._torso_state()[0]
    assert moved[1] - state[1] == pytest.approx(0.5, abs=1e-3)
    p.resetJointState(env._robot, 0, 0.5, 1.0, physicsClientId=env._physics_client)
    assert env._get_obs()[14] == pytest.approx(1.0, abs=1e-3)
