"""Create a local survey hexacopter, then fly it headlessly with MuJoCo contacts."""

import numpy as np
import heavenjo as hj


def fly(name="survey_hex"):
    if name not in hj.rust_core.list_builtin_airframes():
        hj.create_airframe(
            name, "typhoon_h480", mass=2.98, inertia_diag=[0.041, 0.043, 0.046], collision_radius=0.41
        )
    spec = hj.get_airframe_spec(name)
    if spec.mass != 2.98 or spec.num_rotors != 6:
        raise ValueError("Choose an unused profile ID")
    print(name, spec.hover_thrust_norm, hj.rust_core.airframe_xml_path(name))
    env = hj.HeavenJoEnv(
        airframe=name,
        control_mode="position",
        use_mujoco=True,
        max_episode_steps=1100,
        obs_mode="ground_truth",
    )
    try:
        obs, _ = env.reset(seed=42, options={"start_pos_ned": [1.0, 0.0, 0.0]})
        for x in (1.0, 2.0):
            target = np.array([x, 0.0, -1.5, 0.0])
            for _ in range(500):
                obs, _, terminated, truncated, info = env.step(target)
                if terminated or truncated:
                    raise RuntimeError(info)
            print("NED", obs["state"][:3])
            np.testing.assert_allclose(obs["state"][:3], target[:3], atol=0.06)
        return obs["state"][:3]
    finally:
        env.close()


if __name__ == "__main__":
    fly()
