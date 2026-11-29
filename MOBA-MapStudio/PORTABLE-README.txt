MOBA Map Studio | Windows source setup package

Requirements
- Windows 10/11, 64-bit
- Python 3.11 or newer
- Internet access on first launch to install Python runtime packages

Start
1. Extract this ZIP into a writable folder.
2. Double-click run.bat.
3. The first launch creates a local .venv and installs runtime packages.

Phone input
- Connect an Android phone by USB, enable USB debugging, and approve this computer.
- The app embeds the scrcpy H.264 phone feed in the upper-left panel. It cannot float over or cover the map panel.
- The app reads that fixed panel area, so moving the main app does not change the projection source location.
- Drag the splitters between panels to adjust their sizes. The phone feed itself remains locked inside the upper-left panel.
- Reconnecting stops the previous scrcpy process and matches the new window by process ID. The embedded child is resized to the host panel's actual Win32 client size, and minimap location search includes smaller captures.
- Click “候选诊断” to inspect the stages without reading code: the upper-right map shows numbered raw detector candidates, the lower-left list shows the same IDs with team, coordinate, source, and score, and the lower-right map remains the final output. Up to 40 highest-scoring candidates are shown. Send a screenshot and circle IDs as “real hero”, “false positive”, or “same hero duplicated”.

Detection notes
- The reconstructed map uses canonical coordinates 362x355.
- Without a custom weight file, the app uses its color/shape baseline and labels it as waiting for a model. A learned model is only active when models\moba_minimap.pt exists.
- A trained minimap model is run with Ultralytics YOLO frame-by-frame. OC-SORT is not used for hero display. The first launch after adding the model installs the optional training/inference dependencies; this is a large download.
- A small labelled YOLO set is included under datasets\moba_players_v1. Its 125 training images are augmentations of only five source frames; the full split has just seven unique frames from one match (five train sources, one validation frame, one test frame). It is enough to exercise the pipeline, not to establish general accuracy across matches.
- Seven manually annotated jungle camps and two Buff sites are mirrored across the map's 180-degree symmetry, checking 14 camps and four Buff sites for current-frame yellow pixels. Red and blue Buff markers render yellow too. Verify coordinates against the current game version.
- Hero names are disabled for this phase. Both teams use color-coded markers. At most five detections per side are selected by confidence, then matched one-to-one over up to five frames / 0.22 seconds using position and inner-icon color histograms. A robust short-window motion fit estimates the latest position while downweighting inconsistent frames, reducing the lag of a plain average. Ally markers may bridge a gap for up to 0.35 seconds; enemy markers require a current-frame observation. No long-range route prediction or map-wide distance merging is used. Analysis targets 20 FPS; video sampling uses timestamps so 30 FPS videos are not reduced to 15 FPS by integer frame skipping. Displayed detector scores are not a recall/accuracy percentage.
- Towers keep their state through hero overlap and are marked destroyed only after 4 seconds of clear, unoccluded absence.
- A continuous warm highlight ring around a hero is marked as a suspected recall, not a confirmed spell state.
- Objective icons render only when a filled center is visible. Outline and countdown-only states are hidden.
- Minions are read as red/blue discrete pixels near the three fixed lanes; each marker must persist across two analysis samples, and at least two nearby lane candidates form a displayed sequence, capped at six dots per wave. Undetected units are not fabricated or inferred from the match clock.
- Generic team markers are rendered for heroes; official portraits are not used for identity in this phase. The package retains hero portrait assets for a later identity-classification phase.

Hero sample annotation and first training loop
- Click “标注英雄样本” in the main window. No recording is required: the window starts from the main window's current detected minimap. Click “采集当前帧” to capture each new moment. You can also load a gameplay recording and use “框选小地图”.
- Near-identical same-team candidates at almost the same center are consolidated, keeping the larger box; nearby heroes at distinct centers remain separate. Left-click a numbered candidate to confirm it as the selected team; right-click a candidate to mark it false. Click blank map space to add a missed hero. Right-click a manual mark to delete it. The visible target boxes are enlarged for easier clicking.
- If the whole minimap has no visible hero, check “本帧确实无人”; this saves an empty-label background frame. Press 1/2/3 for enemy/ally/self. In live capture mode, save the frame, then click “采集当前帧” for the next one; in video mode, use arrows and Enter to save and advance.
- If you later spot a bad saved frame, open “管理已保存帧”, inspect its annotated preview, and move the whole frame out of training. The image and labels are preserved under datasets\moba_players_v2\rejected and can be restored there. “回退模型” restores the previous checkpoint, or returns to the color/shape baseline when there is no previous checkpoint.
- Keep all frames from one match in the same split. Put at least 10 reviewed frames in “训练集”; the button shows the count and enables “开始试训” at 10. First training needs internet to install optional components and fetch initial weights, then runs 30 CPU epochs.
- Ten frames are only a pilot and can overfit. Training has no independent validation split; its final check uses the same training frames and is not a generalization score. The previous model is backed up before each replacement. After training, stop and restart analysis to load the model, then inspect a different recording and add more labels when needed. No accuracy is guaranteed from the frame count alone.

The package is a Python source setup, not a standalone EXE. Copyright in game portraits and other game assets remains with Tencent and other rights holders. Local research/demo use only.
Ultralytics is an optional AGPL-3.0 dependency. See THIRD_PARTY_NOTICES.md before redistribution or product use.
