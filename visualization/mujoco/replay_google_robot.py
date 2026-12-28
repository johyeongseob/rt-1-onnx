"""Replay RT-1 end-effector actions on the MuJoCo Menagerie Google robot.

The first replay follows the recorded end-effector poses. The others start from
the same pose and integrate the RT-1 actions predicted by one or more runtimes.
All are converted to joint angles with inverse kinematics and rendered from the
head camera next to the camera image. A side view shows the whole robot for the
recorded motion only.

RT-1 actions are commands, and the real robot covers only part of each command
before the next one arrives. The response ratio is fitted on the recorded
episode and applied to the policy actions. The replay is kinematic: it contains
no objects, contacts, or feedback from the robot to the policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPOSITORY_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ROBOT_DIR = REPOSITORY_DIR / "models/mujoco_menagerie/google_robot"
ARM_JOINTS = (
    "joint_torso", "joint_shoulder", "joint_bicep", "joint_elbow",
    "joint_forearm", "joint_wrist", "joint_gripper",
)
FINGER_JOINTS = ("joint_finger_right", "joint_finger_left")
# Google robot start pose used by SimplerEnv. It only seeds inverse kinematics.
INITIAL_ARM_QPOS = np.array([
    -0.26394572, 0.08319134, 0.50176115, 1.15685903, 0.02858367, 1.59259820,
    -1.08065296,
])
FINGER_OPEN, FINGER_CLOSED = 0.01, 1.0
# Base height used by SimplerEnv (0.06205 + 0.017 m). Recorded tool heights are
# lower than the Menagerie frame by this amount at the same joint pose.
BASE_HEIGHT = 0.07905
RESPONSE_DELAY = 1  # Control steps between a command and its motion.
GRIPPER_THRESHOLD = 0.1
CAMERA_TILT = 0.785
GIF_COLORS = 255  # Index 255 marks unchanged pixels.
GIF_TOLERANCE = 12  # Smaller color changes (0-255) are not stored.
CAMERA_FOVY = 62.0
TILE_WIDTH, TILE_HEIGHT, CAPTION_HEIGHT = 320, 256, 52
TITLE_COLOR, DETAIL_COLOR, BACKGROUND = "white", (150, 200, 255), (20, 22, 28)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Replay recorded and RT-1 actions on the Google robot."
  )
  parser.add_argument("--episode-index", type=int, default=3)
  parser.add_argument(
      "--policy",
      action="append",
      nargs=3,
      metavar=("JSON", "TITLE", "DETAIL"),
      help=(
          "Policy output and its two caption lines. Repeat it to add tiles. "
          "Defaults to the TensorFlow official.json."
      ),
  )
  parser.add_argument("--robot-dir", type=Path, default=DEFAULT_ROBOT_DIR)
  parser.add_argument("--substeps", type=int, default=4)
  parser.add_argument("--fps", type=float, default=12.0)
  parser.add_argument("--output", type=Path)
  return parser.parse_args()


def _build_model(robot_dir: Path) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(robot_dir / "scene.xml"))
  sine, cosine = np.sin(CAMERA_TILT), np.cos(CAMERA_TILT)
  # Approximate head camera: looks forward (+x) and down, right is -y.
  rotation = np.column_stack([
      [0.0, -1.0, 0.0], [sine, 0.0, cosine], [-cosine, 0.0, sine]
  ])
  quaternion = np.zeros(4)
  mujoco.mju_mat2Quat(quaternion, rotation.ravel())
  spec.worldbody.add_camera(
      name="head", pos=[0.17, 0.0, 1.30], quat=quaternion, fovy=CAMERA_FOVY
  )
  return spec.compile()


def _rpy_quaternion(rpy: np.ndarray) -> np.ndarray:
  quaternion = np.zeros(4)
  mujoco.mju_euler2Quat(quaternion, np.asarray(rpy, dtype=np.float64), "XYZ")
  return quaternion


def _multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
  result = np.zeros(4)
  mujoco.mju_mulQuat(result, left, right)
  return result


def _rotation_between(start: np.ndarray, end: np.ndarray) -> np.ndarray:
  """Return the base-frame rotation vector from start to end."""
  inverse, velocity = np.zeros(4), np.zeros(3)
  mujoco.mju_negQuat(inverse, start)
  mujoco.mju_quat2Vel(velocity, _multiply(end, inverse), 1.0)
  return velocity


def _recorded_path(states: list[dict]) -> tuple[np.ndarray, ...]:
  poses = np.array([state["base_pose_tool_reached"] for state in states])
  # The dataset stores xyzw quaternions; MuJoCo uses wxyz.
  quaternions = poses[:, [6, 3, 4, 5]]
  quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
  closedness = np.array([state["gripper_closed"][0] for state in states])
  positions = poses[:, :3] + [0.0, 0.0, BASE_HEIGHT]
  return positions, quaternions, closedness


def _fit_response(
    actions: list[dict], path: tuple[np.ndarray, ...]
) -> tuple[float, float, float]:
  """Fit motion / command ratios for translation, rotation, and gripper."""
  positions, quaternions, closedness = path
  count = len(actions) - 1 - RESPONSE_DELAY
  commands = [
      np.array([action[key] for action in actions[:count]]).ravel()
      for key in ("world_vector", "rotation_delta")
  ]
  motions = [
      np.diff(positions, axis=0)[RESPONSE_DELAY:].ravel(),
      np.array([
          _rotation_between(quaternions[i], quaternions[i + 1])
          for i in range(RESPONSE_DELAY, len(actions) - 1)
      ]).ravel(),
  ]
  translation, rotation = (
      float(command @ motion / (command @ command))
      for command, motion in zip(commands, motions)
  )
  return translation, rotation, float(np.abs(np.diff(closedness)).max())


def _integrate(
    actions: list[dict],
    path: tuple[np.ndarray, ...],
    response: tuple[float, float, float],
) -> tuple[np.ndarray, ...]:
  """Integrate commanded actions from the recorded start pose."""
  positions, quaternions = [path[0][0]], [path[1][0]]
  closedness, target = [path[2][0]], path[2][0]
  for index in range(len(actions) - 1):
    if index < RESPONSE_DELAY:
      delta, rotation, gripper = np.zeros(3), np.zeros(3), 0.0
    else:
      action = actions[index - RESPONSE_DELAY]
      delta = np.asarray(action["world_vector"])
      rotation = np.asarray(action["rotation_delta"])
      gripper = action["gripper_closedness_action"][0]
    if abs(gripper) > GRIPPER_THRESHOLD:
      target = float(gripper > 0)
    positions.append(positions[-1] + response[0] * delta)
    quaternions.append(
        _multiply(_rpy_quaternion(response[1] * rotation), quaternions[-1])
    )
    closedness.append(
        closedness[-1]
        + np.clip(target - closedness[-1], -response[2], response[2])
    )
  return np.array(positions), np.array(quaternions), np.array(closedness)


def _solve_ik(model, data, site_id, qpos_ids, dof_ids, limits, position,
              quaternion) -> tuple[float, float]:
  """Move the arm to the target with damped least squares; return errors."""
  jacobian = np.zeros((6, model.nv))
  site_quaternion, inverse, difference = np.zeros(4), np.zeros(4), np.zeros(4)
  error = np.zeros(6)
  for _ in range(200):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    error[:3] = position - data.site_xpos[site_id]
    mujoco.mju_mat2Quat(site_quaternion, data.site_xmat[site_id])
    mujoco.mju_negQuat(inverse, site_quaternion)
    mujoco.mju_mulQuat(difference, quaternion, inverse)
    mujoco.mju_quat2Vel(error[3:], difference, 1.0)
    if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
      break
    mujoco.mj_jacSite(model, data, jacobian[:3], jacobian[3:], site_id)
    arm = jacobian[:, dof_ids]
    step = arm.T @ np.linalg.solve(arm @ arm.T + 1e-4 * np.eye(6), error)
    data.qpos[qpos_ids] = np.clip(
        data.qpos[qpos_ids] + np.clip(step, -0.2, 0.2), *limits
    )
  return np.linalg.norm(error[:3]), np.linalg.norm(error[3:])


def _render_replay(model, renderer, path, substeps, side_view=False):
  """Return the views of each display frame and the worst IK error.

  The head view comes first, followed by the side view if requested.
  """
  positions, quaternions, closedness = path
  data = mujoco.MjData(model)
  joint = lambda name: model.joint(name)  # pylint: disable=g-long-lambda
  qpos_ids = np.array([joint(name).qposadr[0] for name in ARM_JOINTS])
  dof_ids = np.array([joint(name).dofadr[0] for name in ARM_JOINTS])
  limits = np.array([joint(name).range for name in ARM_JOINTS]).T
  finger_ids = [joint(name).qposadr[0] for name in FINGER_JOINTS]
  site_id = model.site("gripper").id
  data.qpos[qpos_ids] = INITIAL_ARM_QPOS
  side = mujoco.MjvCamera()
  side.lookat[:] = [0.35, 0.0, 0.80]
  side.distance, side.azimuth, side.elevation = 2.3, 125.0, -18.0
  cameras = ("head", side) if side_view else ("head",)
  frames, worst = [], np.zeros(2)
  for index in range(len(positions)):
    following = min(index + 1, len(positions) - 1)
    velocity = _rotation_between(quaternions[index], quaternions[following])
    for substep in range(substeps):
      fraction = substep / substeps
      angle = np.linalg.norm(velocity) * fraction
      partial = np.zeros(4)
      axis = velocity / max(np.linalg.norm(velocity), 1e-9)
      mujoco.mju_axisAngle2Quat(partial, axis, angle)
      target = _multiply(partial, quaternions[index])
      blend = lambda values: (  # pylint: disable=g-long-lambda
          (1 - fraction) * values[index] + fraction * values[following]
      )
      worst = np.maximum(worst, _solve_ik(
          model, data, site_id, qpos_ids, dof_ids, limits, blend(positions),
          target,
      ))
      data.qpos[finger_ids] = (
          FINGER_OPEN + (FINGER_CLOSED - FINGER_OPEN) * blend(closedness)
      )
      mujoco.mj_forward(model, data)
      views = []
      for camera in cameras:
        renderer.update_scene(data, camera=camera)
        views.append(Image.fromarray(renderer.render().copy()))
      frames.append(views)
  return frames, worst


def _save_gif(frames: list[Image.Image], output: Path, fps: float) -> None:
  """Save a compact GIF that stores only the pixels changed in each frame."""
  width, height = frames[0].size
  samples = [frames[i * (len(frames) - 1) // 3] for i in range(4)]
  sheet = Image.new("RGB", (width, height * len(samples)))
  for index, sample in enumerate(samples):
    sheet.paste(sample, (0, index * height))
  palette = sheet.quantize(GIF_COLORS, method=Image.Quantize.MEDIANCUT)
  colors = palette.getpalette()[:GIF_COLORS * 3]
  colors += [0] * (768 - len(colors))

  shown, encoded = None, []
  for frame in frames:
    pixels = np.asarray(frame, dtype=np.int16)
    indices = np.array(
        frame.quantize(palette=palette, dither=Image.Dither.NONE)
    )
    if shown is None:
      shown = pixels.copy()
    else:
      changed = np.abs(pixels - shown).max(axis=-1) > GIF_TOLERANCE
      shown[changed] = pixels[changed]
      indices[~changed] = GIF_COLORS
    image = Image.fromarray(indices)
    image.putpalette(colors)
    encoded.append(image)
  # GIF stores times in units of 10 ms; round the running total, not each frame.
  times = [round(100 * index / fps) * 10 for index in range(len(frames) + 1)]
  encoded[0].save(
      output, save_all=True, append_images=encoded[1:],
      duration=[end - start for start, end in zip(times, times[1:])],
      loop=0, transparency=GIF_COLORS, disposal=1, optimize=False,
  )


def main() -> None:
  args = _parse_args()
  name = f"episode_{args.episode_index:05d}"
  episode_dir = REPOSITORY_DIR / "data/fractal_samples" / name
  policies = args.policy or [(
      REPOSITORY_DIR / "validation_artifacts" / name / "episode/official.json",
      "TensorFlow",
      "RT-1 actions",
  )]
  output = args.output or (
      REPOSITORY_DIR / "visualization_artifacts" / name / "google_robot.gif"
  )
  metadata = json.loads((episode_dir / "metadata.json").read_text("utf-8"))
  recorded = json.loads((episode_dir / "steps.json").read_text("utf-8"))
  state_path = episode_dir / "robot_state.json"
  if not state_path.is_file():
    raise FileNotFoundError(
        f"{state_path} was not found. Run scripts/download_robot_state.py "
        f"--episode-index {args.episode_index} first."
    )
  states = json.loads(state_path.read_text("utf-8"))
  if len(recorded) != len(states):
    raise ValueError("Recorded actions and robot states differ in length.")

  recorded_actions = [step["action"] for step in recorded]
  recorded_path = _recorded_path(states)
  response = _fit_response(recorded_actions, recorded_path)
  policy_paths = []
  for policy_path, _, _ in policies:
    policy = json.loads(Path(policy_path).read_text("utf-8"))
    if policy["instruction"] != metadata["instruction"]:
      raise ValueError(
          f"{policy_path} was generated with {policy['instruction']!r}, but "
          f"the episode instruction is {metadata['instruction']!r}."
      )
    if len(policy["steps"]) != len(recorded):
      raise ValueError(f"{policy_path} and the episode differ in length.")
    policy_paths.append(_integrate(
        [step["actions"] for step in policy["steps"]], recorded_path, response
    ))
  # Integrating the recorded commands shows the error of the response model.
  check_path = _integrate(recorded_actions, recorded_path, response)

  model = _build_model(args.robot_dir)
  with mujoco.Renderer(model, TILE_HEIGHT, TILE_WIDTH) as renderer:
    replays = [
        _render_replay(
            model, renderer, path, args.substeps, side_view=index == 0
        )
        for index, path in enumerate((recorded_path, *policy_paths))
    ]

  title_font = ImageFont.load_default(size=21)
  detail_font = ImageFont.load_default(size=17)
  row_height = CAPTION_HEIGHT + TILE_HEIGHT
  # Recorded data fills the first two columns and the policies fill the rest,
  # row by row. Each tile has a column, a row, and two caption lines.
  policy_columns = (len(policies) + 1) // 2
  camera_tile = (0, 0, "Camera", "Recorded, 3 Hz")
  replay_tiles = [
      (1, 0, "Recorded motion", "Dataset, 3 Hz"),
      (1, 1, "Google robot", "Recorded motion"),
      *(
          (2 + index % policy_columns, index // policy_columns, title, detail)
          for index, (_, title, detail) in enumerate(policies)
      ),
  ]
  gif_frames = []
  for index in range(len(replays[0][0])):
    canvas = Image.new(
        "RGB",
        (TILE_WIDTH * (2 + policy_columns), row_height * 2),
        BACKGROUND,
    )
    draw = ImageDraw.Draw(canvas)
    source = index // args.substeps
    camera = Image.open(episode_dir / recorded[source]["frame"]).convert("RGB")
    canvas.paste(camera.resize((TILE_WIDTH, TILE_HEIGHT)), (0, CAPTION_HEIGHT))
    for column, row, title, detail in (camera_tile, *replay_tiles):
      left, top = column * TILE_WIDTH + 8, row * row_height
      draw.text((left, top + 3), title, TITLE_COLOR, title_font)
      draw.text((left, top + 28), detail, DETAIL_COLOR, detail_font)
    draw.multiline_text(
        (8, row_height + 12),
        "\n".join((
            *textwrap.wrap(metadata["instruction"], width=26),
            "",
            f"Frame {source + 1}/{len(recorded)}",
            "",
            "Kinematic replay",
            "without objects",
        )),
        TITLE_COLOR, detail_font,
    )
    views = [view for frames, _ in replays for view in frames[index]]
    for (column, row, _, _), view in zip(replay_tiles, views):
      canvas.paste(
          view, (column * TILE_WIDTH, row * row_height + CAPTION_HEIGHT)
      )
    gif_frames.append(canvas)
  output.parent.mkdir(parents=True, exist_ok=True)
  _save_gif(gif_frames, output, args.fps)

  print(f"Motion / command ratio: translation {response[0]:.3f}, "
        f"rotation {response[1]:.3f}")
  titles = [title for _, title, _ in policies]
  for label, path in (("Response model check", check_path),
                      *zip(titles, policy_paths)):
    gap = np.linalg.norm(path[0] - recorded_path[0], axis=1) * 100
    turn = np.degrees([
        np.linalg.norm(_rotation_between(a, b))
        for a, b in zip(recorded_path[1], path[1])
    ])
    print(f"{label} vs recorded: mean {gap.mean():.1f} cm, max {gap.max():.1f} "
          f"cm, final {gap[-1]:.1f} cm; max rotation {turn.max():.1f} deg")
  for label, (_, worst) in zip(("Recorded", *titles), replays):
    print(f"{label} worst IK error: {worst[0] * 1000:.2f} mm, "
          f"{np.degrees(worst[1]):.2f} deg")
  print(f"Output: {output}")


if __name__ == "__main__":
  main()
