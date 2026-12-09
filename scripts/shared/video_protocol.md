# Video inference and rendering

Use the pinned Video Depth Anything example clip. For davis_rollercoaster, keep all 70 frames at 24 FPS. For the optional Tokyo-Walk_rgb clip, take the first 100 frames at 15 FPS. Resize each decoded frame once with OpenCV INTER_AREA to a maximum side of 640 pixels.

Part 1 runs Depth Anything V2 Small independently on each frame at input size 518. Part 2 uses the offline Video Depth Anything Small with the same frames and input size. Preserve the models' relative-depth units and floating-point outputs. The run records identify every working RGB frame by SHA-256.

The comparison uses one fixed min/max over the entire clip for each method, the inferno colormap, and the original frame rate. Verify all frame identities, full-clip ranges and the decoded output frame count. The supplementary A and D methods inherit the framewise baseline's display range.
