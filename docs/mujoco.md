# MuJoCo Visualization

The MuJoCo tools provide a schematic visualization of RT-1 end-effector actions.
They do not reconstruct the joint layout, physical trajectory, or CAD model of
the original Everyday Robots platform.

Run all commands from the repository root after activating the WSL environment.

## Verify the environment

```bash
python -c "import mujoco; print(mujoco.__version__)"
python -m mujoco.viewer
```

## Interactive position viewer

```bash
python visualization/mujoco/visualize_world_vector.py
```

The viewer accumulates the normalized RT-1 `world_vector` deltas.

## Camera GIF

This command creates a 12 FPS GIF with four display frames per source frame.

```bash
python visualization/export_episode_frames_gif.py
```

Output:

```text
visualization_artifacts/episode_00001/camera_frames.gif
```

## MuJoCo gripper GIF

```bash
python visualization/mujoco/export_world_vector_gif.py
```

The simplified arm and gripper visualize seven arm-action values: accumulated
`x`, `y`, `z`, `roll`, `pitch`, and `yaw`, plus gripper opening and closing.
Episode 1 base actions are effectively stationary center-bin values and are not
visualized.

Output:

```text
visualization_artifacts/episode_00001/world_vector.gif
```

## Combine camera and MuJoCo GIFs

```bash
python visualization/combine_camera_vector_gifs.py
```

The default captions are `RT-1 Camera` and `ONNX RT-1 Action (MuJoCo)`.

```text
visualization_artifacts/episode_00001/camera_and_world_vector.gif
```

Use `python visualization/combine_camera_vector_gifs.py --help` to inspect path
and caption options.

## Limitations

The visualization does not reproduce real link lengths, joint values, inverse
kinematics, collisions, or physical interaction. It must not be used to assess
robot safety or task success.
