# Dual-expert DAgger

This directory connects the frozen Go2 RL Lab blind checkpoint with the frozen PROOF browser policy.

The blind checkpoint is /home/ubuntu/ZLX/go2_rl_lab/model_82500.pt. The PROOF expert is loaded from the gh-pages commit afd6ada through its published actor.onnx and depth_encoder.onnx files. The adapter preserves the declared 12-joint order and action scales.

## Verify the experts

Use the Isaac Lab environment from go2_rl_lab.

    python scripts/dual_expert/check_experts.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --duration 4

This CPU MuJoCo check verifies both frozen experts independently on flat ground and stairs. It writes a JSON report and can export the blind branch as TorchScript with --export-blind.

## Isaac Lab baselines

The Isaac Lab scene runner creates flat ground, real stairs, visual-only fake stairs, visual-only grass, camera occlusion, and depth-noise variants. Routing uses scene truth only during collection. A routed sample stores both expert actions, the selected action, reliability, physical-obstacle state, action conflict, and post-step state.

    python scripts/dual_expert/run_dagger.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd /absolute/path/to/go2.usd \
      --mode baselines

The --go2-usd option is required when the Go2 RL Lab checkout contains a Git LFS pointer instead of the USD payload.

## Train and evaluate

The stair policy initializes its proprioceptive branch from the Go2 blind checkpoint. A CNN-GRU learns a joint position correction of up to 0.06 rad per joint from the routed targets and the student's DAgger trajectories. The predicted reliability scales the correction. The training route still uses the scene labels. With --visible-reliability, the reliability head labels fake stairs and grass when the corruption affects either of the two depth frames.

    python scripts/dual_expert/run_dagger.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd logs/dual_expert/go2.usd \
      --mode train --experiment dagger_reliability \
      --blind-initialization --visible-reliability \
      --scenes flat stairs fake_stairs grass occlusion noise \
      --seed 30 --replicas 3 --rounds 3 --epochs 10 \
      --output logs/dual_expert/stair-final

    python scripts/dual_expert/run_dagger.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd logs/dual_expert/go2.usd \
      --mode evaluate --experiment dagger_reliability --student-only \
      --visible-reliability --seed 99 --replicas 6 \
      --student-checkpoint logs/dual_expert/stair-final/student-deployment.torchscript.pt \
      --output logs/dual_expert/stair-final-acceptance

The TorchScript file takes float32 depth with shape [batch, 2, 23, 44] and oldest-first proprioception with shape [batch, 10, 45]. Each proprioception frame contains angular velocity, projected gravity, the velocity command, relative joint position, joint velocity, and the previous action in PROOF units. It returns position targets in radians, a visual reliability probability, and recurrent state. Pass None as the recurrent state after a reset. The exported policy contains its proprioceptive branch and visual correction.

Stair replay requires the robot to reach the crest, clear the final stair with all four feet, and finish the course upright.

## Blind policy's highest recorded terrain

The Go2 RL Lab RoboGauge results record level 10 for forward stairs and obstacles. RoboGauge commit add2c7ee0185ea8fd93d242f86e1c8cac6e9913b defines stairs with 0.23 m risers and 0.31 m tread spacing, and five 0.28 m obstacles.

    python scripts/dual_expert/run_dagger.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd logs/dual_expert/go2.usd \
      --robogauge-root /absolute/path/to/RoboGauge \
      --mode compare --scenes stairs_10 obstacle_10 \
      --seed 0 --replicas 3 --steps 1500 --speed 0.8 \
      --visible-reliability \
      --student-checkpoint logs/dual_expert/stair-final/student-deployment.torchscript.pt \
      --output logs/dual_expert/robogauge-level10

The comparison uses the original terrain boxes in Isaac Lab and gives both policies the same fixed forward command. A stair trial ends when the robot reaches x = 4.5 m within 1 m of the centerline and its four feet reach the target stair elevation or the tread immediately below it. An obstacle trial records passage over each of the five obstacles and ends once all four feet clear the last obstacle. This comparison measures traversal under these Isaac Lab conditions. RoboGauge uses its own command profiles and simulation setup.

## Heading control and obstacle recovery

The recovery package uses the exported Student with a 50 Hz command supervisor. For straight-ahead commands, the supervisor estimates heading and lateral drift from body angular velocity, projected gravity, and body linear velocity. After two seconds of low forward progress, it commands a brief retreat and a faster approach. In Isaac Lab the simulator supplies the body velocity estimate.

    python scripts/dual_expert/recovery.py \
      --student logs/dual_expert/stair-final/student-deployment.torchscript.pt \
      --output logs/dual_expert/recovery-v1/student-deployment.torchscript.pt

At reset, initialize both the supervisor state and the Student recurrent state to None. On each policy tick, call reference_command with the requested body command, body angular velocity, projected gravity, estimated body linear velocity, and the latest supervisor state. Insert the returned command into the newest proprioception frame and call the Student with that history and the depth pair. The evaluation runner detects and exercises this interface when loading the recovery package.

Standalone expert evaluation uses --mode expert --expert blind or --mode expert --expert visual. Keep the same geometry, seed, requested speed, timeout, and success criteria when comparing policies.

## Direct fused joint policy

The direct policy uses a shared proprioceptive branch, two fine-tuned joint correction heads, and a recurrent terrain gate learned from depth and proprioception. The deployment interface takes depth, proprioception with the requested command, and recurrent state. It returns 12 joint target positions, visual reliability, and updated recurrent state with shape [1, batch, 304].

Policy training uses the visual expert on difficult physical obstacles and the routed expert targets on ordinary terrain and visually degraded scenes. The stair refinement also trains on demonstrated joint targets from centered stair traversals. The input histories for that refinement contain the original requested command.

In the following command, the relative paths point to the recorded training outputs. Omit --router-weights to train the gate from the supplied trajectory data.

    python scripts/dual_expert/train_gate.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --primary logs/dual_expert/direct-fusion/fit-stairs/epoch-4.pt \
      --obstacle logs/dual_expert/direct-fusion/fit-c/epoch-4.pt \
      --data logs/dual_expert/direct-fusion/visual/*/trajectories.npz \
      --router-weights logs/dual_expert/direct-fusion/learned-gate/terrain-gate.pt \
      --output logs/dual_expert/direct-fusion/export

Load the TorchScript file with the Student-only evaluator and keep the same command throughout each test episode.

## Low-lift fusion and stairs in grass

`grass_stairs` combines depth-visible grass with five solid stair treads. The risers are 7–7.5 cm high, and the grass tips sit 2–5 cm above the highest tread. `grass_fake_stairs` uses the same geometry and rise for the same seed. Its treads pass through the robot. The grass follows the project's visual-only grass model. The real-stair test requires reaching the crest and clearing the final solid tread with all four feet.

`train_low_lift.py` fits a recurrent fusion weight from depth and proprioception. The training loss uses the terrain label to supervise that weight and emphasizes joint target differences between the blind expert and the previously trained Student. It also upweights states with high feet on courses with no solid obstacles. Training uses blind expert trajectories, Student-visited states with fresh expert labels, and replay from physical courses. The export includes the trained fusion weight and both original correction heads in one TorchScript model.

The input and joint order match the direct fused policy. The final export returns a recurrent state with shape `[1, batch, 353]`. Pass `None` on reset and feed the returned state back on the next call. The model directly outputs 12 position targets. The trained steep-stair classifier uses the first depth image to retain the original climbing gait for rollouts that start on level-10 stairs. This classifier was trained for the recorded stair starts. The training log records the base checkpoint hash, data paths, initial fusion weights, seed, and epoch metrics.

Reproduce the lift suppression training from the saved second-stage gate and the recorded datasets. Then fit the steep-stair classifier and export the full policy.

    fusion=logs/dual_expert/direct-fusion
    python scripts/dual_expert/train_low_lift.py \
      --base "$fusion/stair-fusion-4/student-deployment.torchscript.pt" \
      --init "$fusion/low-lift-grass-v2/low-lift-gate.pt" \
      --data "$fusion"/{low-lift-blind,low-lift-dagger,low-lift-real,general,student-b,stair-guidance,grass-stair-expert,grass-stair-dagger,low-lift-gap}/speed-*/trajectories.npz \
      --epochs 10 --seed 231 --output "$fusion/low-lift-retrained"

    python scripts/dual_expert/train_low_lift.py \
      --base "$fusion/stair-fusion-4/student-deployment.torchscript.pt" \
      --init "$fusion/low-lift-retrained/low-lift-gate.pt" \
      --data "$fusion"/{low-lift-blind,low-lift-dagger,low-lift-real,general,student-b,stair-guidance,grass-stair-expert,grass-stair-dagger,low-lift-gap,visual}/speed-*/trajectories.npz \
      --stair-prior --epochs 0 --seed 231 --output "$fusion/low-lift-retrained-final"

Run the paired grass staircase test over four seeds at each of five fixed speeds with the following command.

    python scripts/dual_expert/eval_grass_stairs.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd logs/dual_expert/go2.usd \
      --checkpoint /absolute/path/to/student-deployment.torchscript.pt \
      --output logs/dual_expert/grass-stair-evaluation \
      --seed 53000

Use `--expert blind` or `--expert visual` in place of `--checkpoint` for the corresponding reference. The runner saves each episode. On virtual stairs, `high_foot_events` counts upward crossings of 0.12 m by the maximum height across all four feet.

## Random mixed courses with route tracking

Each seed changes the order and spacing of four segments along one straight route. The segments include grass, solid stairs in grass, a virtual rock with or without grass, and another set of solid stairs with ordinary or 23 cm risers. The virtual rock is a single 31 × 55 cm box, 10–13 cm high, visible to depth and without collision. The robot starts on flat ground. To pass, it must stay within 1.3 m of the centerline, reach the crest of both solid stair segments, clear all segments with all four feet, and reach the finish upright.

`StraightRouteTracker` takes the route endpoints, robot position, and orientation. It commands the requested speed along the route and applies a proportional lateral velocity of up to 0.35 m/s toward the centerline. It converts that planar velocity to the body frame and issues zero yaw rate. The existing fused TorchScript reads the resulting velocity through its proprioception history and outputs joint positions. This Isaac Lab test uses the simulated robot pose.

    python scripts/dual_expert/eval_mixed.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd logs/dual_expert/go2.usd \
      --checkpoint logs/dual_expert/direct-fusion/low-lift-grass-final/student-deployment.torchscript.pt \
      --controllers student --route-velocity --seed 68000 --replicas 20 \
      --output logs/dual_expert/mixed-courses/velocity-replay

The runner writes the seed and speed of every course, each segment's result, cross-track error, foot-height events, and the checkpoint SHA-256. Use `--controllers student blind visual` to replay the same routes with both experts. Omit `--route-velocity` for the fixed body-forward command baseline. Use `--mixed-virtual stairs` with the historical mixed-course results described below. The historical layout has five virtual treads.

## Stair impacts on mixed courses

Add `--measure-impacts` to sample MuJoCo Warp contacts at 200 Hz. The meter counts loaded foot contacts with stair walls and loaded contacts between other robot links and solid stairs. It uses a 15 N normal-force threshold and merges contacts on the same link and section when the pause is less than 30 ms. The report gives the fraction of entered solid stair sections with at least one impact, the fraction reaching 100 N, and the mean peak force per section. Foot-height events on virtual stairs use the existing 12 cm threshold.

`train_impact_fusion.py` trains a recurrent gate on mixed-course rollouts from the prior Student and the blind expert. The gate learns the selected action blend for each terrain, with extra loss weight on frames before measured impacts. The final export includes a depth classifier trained to recognize the level-10 continuous obstacle course at reset and retain the prior fusion there. The export takes the same depth and proprioception inputs. Initialize the recurrent state with `None` and feed the returned `[1, batch, 402]` state back on each tick.

Use `logs/dual_expert/mixed-courses/impact-fusion-final/student-deployment.torchscript.pt` in the mixed replay command with `--measure-impacts`. The paired replay uses seed 68000 with 20 courses per speed and the same route tracker. The training log records the source rollouts, blend targets, and terrain classifier training data.

## Steep-stair joint target refinement

`train_stair_motion.py` fits a recurrent detector for steep stair approaches and traversals. Its simulator search evaluates candidate changes to the joint position targets against course completion, contact count, and peak force. The speed-conditioned export applies a small increase in joint target tracking effort near the 0.65 and 0.95 m/s command bands when the detector recognizes steep stairs. It takes the same inputs and returns a `[1, batch, 450]` recurrent state. Initialize that state with `None` and feed the returned tensor back each tick.

The optimized checkpoint is `logs/dual_expert/mixed-courses/stair-motion-optimized/student-deployment.torchscript.pt`. For the expert comparison, replay seed 85000 with 20 courses per speed, `--route-velocity`, and `--measure-impacts`. The expert reference is the fraction of routes completed by at least one expert when each expert runs the entire route independently.

## Distillation from lower-impact expert segments

`train_selected_experts.py` compares matched rollouts from the existing fusion policy, the blind expert, and the visual expert. It considers successful expert traversals and scores each solid stair segment by its impact count plus peak normal force divided by 65 N. It selects an expert when that score beats the incumbent by more than one point. The recurrent head learns these preferences and the visual expert's joint targets from the collected observations. The protected export attenuates the learned blend when the existing network is confident that a low-lift gait is appropriate.

Training uses the paired courses starting at seed 87000. The paired 100-route comparison uses seed 91000 with the same route tracker and 20 courses per speed. Load `logs/dual_expert/mixed-courses/selected-experts-protected/student-deployment.torchscript.pt` for the protected export. It takes the existing policy inputs and returns a `[1, batch, 498]` recurrent state. Initialize that state with `None` and feed the returned tensor back on each tick.

## Joint feedback for impending impacts

`train_impact_feedback.py` trains a recurrent classifier to predict a contact of at least 100 N within the next 20–120 ms from depth and proprioception. The exported policy uses that estimate to scale a small swing-foot and joint-target adjustment. It still reads the original observations and returns the 12 joint targets. Pass `None` as the recurrent state on reset and reuse the returned `[1, batch, 546]` state for later calls.

The calibrated checkpoint is `logs/dual_expert/mixed-courses/impact-feedback-calibrated/student-deployment.torchscript.pt`. The calibration uses the paired results from seed sets 85000 and 91000 to select the 0.65 and 0.75 m/s command bands for joint feedback. Seed set 93000 provides a separate 20-route test. The visual reference cohort contains every route the visual expert completed. The report records completion on all routes and compares impact counts, segments reaching 100 N, and mean per-segment peak force on the reference cohort.

## Reward-based expert selection and acceptance

From the repository root, reproduce the policy by scoring the archived blind, visual, and calibrated-feedback rollouts, fitting a new recurrent expert selector, and replaying the acceptance suites.

    mixed=logs/dual_expert/mixed-courses
    /home/ubuntu/IsaacLab/.venv/bin/python3 scripts/dual_expert/train_reward_fusion.py \
      --go2-root /home/ubuntu/ZLX/go2_rl_lab \
      --go2-usd logs/dual_expert/go2.usd \
      --base "$mixed/selected-experts-protected/student-deployment.torchscript.pt" \
      --feedback "$mixed/impact-feedback-calibrated/student-deployment.torchscript.pt" \
      --reference "$mixed/selected-experts-v2/final/student-deployment.torchscript.pt" \
      --reference-results "$mixed/selected-experts-v2/threshold-0.60" \
      --training-layout stairs --reuse-collection "$mixed/expert-selection-103000" \
      --output "$mixed/reward-fusion-run"

On solid stairs, a traversal must clear the section inside the route boundary to earn a reward. Each impact costs one point and each 65 N of peak force costs one point. Switching away from fusion requires a one-point advantage. Within four points of the best score and 25 N of the selected peak, the visual expert can supply the demonstration. On grass and virtual obstacles, an improvement of more than two high-foot events can select blind walking. `--strong-impact-penalty` and `--time-penalty` add separate penalties for reaching 100 N and for elapsed time. Both default to zero to reproduce the recorded selection.

For reward experiments, `--virtual-lift-penalty` scales the cost of each high-foot event. `--steep-lift-penalty` adds a cost for every 10 cm of peak foot height beyond the highest tread plus a 15 cm allowance. The foot-height measure covers the full section. With a positive `--strong-impact-penalty`, the visual preference may only accept a strong impact if the alternative also reached 100 N. Use `--additional-collection` to fit on both virtual layouts and `--init-head` with `--learning-rate` to fine-tune an existing selector.

Use `--visual-primary` to favor successful visual demonstrations on grass and virtual obstacles. On solid stairs the same eligibility and contact checks govern visual selection. This setting disables the new selector's low-lift protection and the training lift penalties. The protected base still supplies fallback actions. Evaluation reports foot height and bases acceptance on completion, falls, route exits and impacts. The contact-priority experiment uses `--peak-weight 40 --strong-impact-penalty 8 --visual-slack 0 --strength .63 --threshold .50` with both training collections.

The head trains on observations visited by all three controllers and gives extra weight to frames preceding contacts. The calibrated-feedback rollout sets the score for preserving fusion. During deployment the selector blends the protected base policy with the distilled expert actions. The new head is trained from an existing terrain encoder. The finished reference checkpoint serves as the acceptance comparator.

`demonstrations.json` records per-section rewards and choices. `training.json` records the fit. `verification.json` compares the exported policy with the reference on 100 historical mixed courses, 40 historical low-speed courses, 40 independent mixed rock courses, 40 paired grass stair trials, and 35 basic trials. The process exits with status 1 if the candidate fails a comparison. The new mixed courses use the same route tracker and zero yaw-rate command. Add `--resume` to continue an interrupted run with the same options and output directory. To collect fresh teacher trajectories for single-rock training, omit `--training-layout` and `--reuse-collection` and choose a new output directory.
