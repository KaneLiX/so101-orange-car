# SO-101 Orange Car: learning pick-and-place from pixels

[中文说明](README.zh-CN.md) · [Dataset](https://huggingface.co/datasets/KaiLxxxxx/so101_orange_car) · [Model (v3)](https://huggingface.co/KaiLxxxxx/act_so101_orange_car)

![The v3 policy puts the car on the paper](docs/images/demo.gif)

A low-cost SO-101 robot arm learns to **pick up an orange toy car and place it on a sheet of white paper**
from two USB cameras. The robot **collects its own demonstrations**: a scripted expert calibrates itself, picks
and places the car, checks the result and resets the scene. An ACT policy is then trained on that data by
imitation learning. Everything runs natively on Windows 11 with one laptop GPU and is scored by an
**independent vision-based referee** instead of by eye.

> **Status:** evaluated with a fixed layout: the camera stand holds the paper down, the car starts at random places beside it.
> The final evaluation was planned with 20 trials and stopped after 6 (all successful); it is not a full 20-trial result.
>
> **Newest result:** v4, trained on 133 cleaned-up demonstrations, scored **16/20** (80 %, 95 % CI 58-92 %) with a new position of camera and
> paper. All 4 failures started in an area with almost no demonstrations ([details](#where-v4-fails)). The published model is still v3,
> which has not been tested with this new layout.

| Result | Value |
|---|---|
| **Success rate on the real robot (v4)** | 16/20 (95 % CI 58-92 %), new camera and paper position |
| Success rate on the real robot (v3) | 6/6 with the paper at its usual place (95 % CI 61-100 %); not tested with the paper elsewhere |
| Demonstrations (v3) | 136 scripted episodes (45 min), all accepted by the referee; 106 by lamp light, 30 by daylight |
| Training | 60,000 steps in 99 min on an RTX 5080 Laptop GPU |
| Open-loop error on 14 held-out episodes | 1.0-2.2 deg per arm joint (mean over 100-step chunks; not a success rate) |

### From 3/6 to the final policy

| Policy | Data | Real-robot result | What was learned |
|---|---|---|---|
| v1, open-loop chunks | 50 demos | 0/3 | let go too early: no feedback within a chunk |
| v1, temporal ensembling | same | 3/6 | froze above the paper when the car was gripped at its wide part: *holding* looked like *already released* |
| v2, grip augmentation | 56 demos | 4/5 by the referee, stopped early; in the 5th trial the video shows the car on the paper, the referee had seen only part of the sheet | gripper readings varied during training; the scripted reset then dragged the camera stand |
| **v3**, varied demos, two kinds of light | 136 demos | **6/6**, stopped early | the paper was at the same image position in every demo; 56 demos showed the car lying on its side, hanging or upside down |
| v4, clean demos | 133 demos: 80 of the old ones + 53 new ones with another camera and paper position | **16/20** | the new grip rule recorded the last 20 demos without a single tipped car, but the start positions left a gap close to the paper: all 4 failures lie there |
| v5 (experiment): v4 + 20 min of further training | 15 demos after camera and paper were moved once more, 53 earlier ones | 6/10 with the car on its wheels; 6/8 more trials do not count as regular, because the scripted reset had tipped the car on its side | the paper was at the edge of the reach: in 3 of the 4 regular failures the car stood on the paper with its bucket over the edge |

### Where v4 fails

![Start positions of the 20 trials and of the demonstrations](docs/images/v4_starts.png)

Around each successful start there are 7-25 demonstrations (of the 53 with the new camera position) within 40 px, around the 4 failed ones 0 or 1. In the failures the hand
stopped to the right of the car and hesitated until the time limit; once it touched the car and tipped it over. The next step is to
record demonstrations in that gap.

The 20 trials were run in two parts (12 + 8, new random starts, same model and settings): after trial 12 the scripted reset could not
reach the car any more, because the camera stand had slid by 4 mm. The reset then fetched the car and the run went on. No trial was
repeated or left out.

### Notes on the smaller runs

The small runs (3-6 trials) guided development; they are too short for a comparison of success rates.

A first 20-trial run of v3 scored 16/20 and is **not** used as the result: in the 4 failures the scripted reset had dropped the
car half on the paper, so the task had not been set up (all 16 correctly started trials succeeded). The reset now checks
that the car lies completely beside the paper and repeats itself otherwise; then a new 20-trial run was started with new
start positions. It was stopped after 6 successful trials: in trial 6 the car hung nose-down from the gripper, its nose
pushed the paper and with it the camera stand by 13 mm.

## How it works

```
scripted expert (auto-reset) ─> follower arm + 2 cameras ──> LeRobot dataset ──> ACT policy (RTX 5080 Laptop)
                                                                │                    │
                                                          referee: demo QA     autonomous episodes
                                                                                     │
                                                              referee: success rate + 95 % CI + failure types
```

- **Expert (data collection only):** overhead detection plus arm kinematics and a camera model, fitted from fingertip
  sightings and by gently touching the table. Demonstrations are scripted, not teleoperated by a human.
- **Policy:** ACT (ResNet-18 + transformer) maps two 640x480 images and the joint positions to a chunk of the
  next 100 joint targets at 30 Hz. It uses neither the object detector nor the
  calibration nor any scripted motion.
- **Evaluation:** the policy does the task alone; the expert only puts the car back at a random place between trials
  and checks that it lies completely beside the paper.
  Safety limits (speed, joint range, table, camera stand) can end a trial, which then counts as failed.
- **Referee:** finds car and paper in the overhead image and decides success. An overhead camera cannot tell
  *held above the paper* from *lying on it*, so the car must also **stay put while the arm moves away**.
- **Reporting:** success rate with a Wilson 95 % interval, outcome of every episode, and a map of start
  positions, so failures can be compared with where demonstrations were collected.

## Problems solved along the way

| Problem | Cause | Solution |
|---|---|---|
| Glare on the table detected as paper | in HSV both are bright and pale | Lab colour space, thresholds measured on the real scene |
| Training would crash at the first checkpoint | LeRobot needs symlinks; Windows denies them to normal users | directory junction ([train_entry.py](orange_car/train_entry.py)) |
| Recording crashes with `vcodec=auto` | `h264_nvenc` rejects LeRobot's default GOP settings | CPU H.264 |
| Session aborts when one servo packet is lost | LeRobot enables torque without retries | retry register writes ([robot_entry.py](orange_car/robot_entry.py)) |
| Front/wrist camera swap after re-plugging | Windows camera indices are not stable | look cameras up by USB port ([cameras.py](orange_car/cameras.py)) |
| Leader and follower disagree by up to 40° | the arms have different mechanical ranges | align both in one shared pose ([align_leader.py](tools/align_leader.py)) |
| Kinematics put the table 3 cm too high | fingertip pixels alone do not fix depth well | touch the table, use the contacts in the fit ([expert.py](orange_car/expert.py)) |
| Gripper stopped before reaching the car | servo lag looked like contact | contact = the jaw has stopped moving, not lag |
| Policy freezes while holding the car | a wide grip reads like an open gripper | vary gripper reading and command together in training ([augment.py](orange_car/augment.py)) |
| Paper, car and fingertips misdetected by daylight | redder wood, flickering white balance | car and paper limits relative to the colour of the table in the same image ([perception.py](orange_car/perception.py)) |
| Camera stand gets dragged unnoticed | it stands on the paper | match the wood grain with a reference image before and after every trial ([view.py](orange_car/view.py)) |
| Car tips over between the fingers, flips and ends up out of reach | its rear is heavy; gripped a few mm too far ahead it hangs down | recognise the bucket end ([perception.py](orange_car/perception.py)), grip 5 mm further back, compare the wrist picture before and after lifting and grip again if the car tipped ([expert.py](orange_car/expert.py)) |
| Calibration range wraps to 0-4095 | start pose far from mid-range | unwrap encoder readings while sweeping ([auto_calibrate.py](tools/auto_calibrate.py)) |

## Usage

Requirements: see [requirements.txt](requirements.txt). All settings live in [project.yaml](configs/project.yaml).

```powershell
.\run.ps1 cams                    # list cameras, save one frame of each
.\run.ps1 check                   # arms, cameras, car and paper found?
.\run.ps1 auto --calibrate --episodes 0  # self-calibration, after moving camera or arm base
.\run.ps1 auto --episodes 50      # collect demonstrations without a human (Esc stops)
.\run.ps1 auto --vary --episodes 50  # the same with disturbances, other grips and start poses
.\run.ps1 auto --vary --move-paper --episodes 50  # experimental: also drag the (loose) paper to a new place each time
.\run.ps1 record --episodes 10    # alternative: teleoperate with a leader arm
.\run.ps1 judge                   # quality check of the demonstrations
.\run.ps1 train
.\run.ps1 eval                    # 20 policy trials with automatic reset + measured success rate
.\run.ps1 demo --dataset data\eval_... --episode 0
.\run.ps1 publish --user NAME --dataset --policy outputs\train\...\pretrained_model
```

Tests need no robot: `python -m pytest`, and `python tools/smoke_test.py` for dataset -> referee ->
training -> inference on synthetic episodes.

## Limitations

- The expert is a script, so the policy imitates one consistent strategy; it does not learn human recovery behaviour.
- The paper has a fixed place: it was at the same image position in every demonstration of v3, so that policy may have learned the place
  rather than the look of the paper. It was never tested with the paper elsewhere. An option to vary it (`--move-paper`) exists but has
  only been tested in simulation.
- Start positions cover only a small area in front of the gripper; expect failures outside it (measured for v4, see above).
- One car, one table, two lighting situations; v3 was evaluated by daylight, v4 by lamp light, each with one camera position.
- A car gripped off-centre hangs nose-down; when it is put down it can push the unfixed paper (seen in 1 of 22 correctly started trials).
- The referee can be fooled if the car is held perfectly still in the image while the arm keeps moving.

Built on [LeRobot](https://github.com/huggingface/lerobot) 0.6.1. Method: Zhao et al., *Learning Fine-Grained
Bimanual Manipulation with Low-Cost Hardware* (ACT), 2023. License: Apache-2.0.
