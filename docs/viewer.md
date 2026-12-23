# Using the Dance Agent demo

See how the same dancer moves to the same music with different style prompts. The showcase plays precomputed dances offline. The music, motion data and both avatars are included.

## Quick start

1. Extract the repository archive and open its top-level folder. Keep its files and subfolders together.
2. Open **index.html** in desktop Chrome. The first example opens paused at **8.8 seconds**.
3. Click **Loop 7.8–10.5 s** to replay the highlighted move, or **From start** to watch all 20 seconds with music.

Open [Avatar studio](../studio.html) and select **Studio** or **Sakurada** to switch dancers. Use the top navigation to switch views. Opening either HTML file directly requires no Python installation, model download or server connection.

| View | Where to start | What you can do |
| --- | --- | --- |
| Avatar studio | [studio.html](../studio.html) | Try 12 performances across 3 tracks, change the dancer and move the camera. |
| Compare | [index.html](../index.html) | Play three dances in sync, switch between avatars and skeletons, and rate performances. |
| Results | [Results tab](../index.html#results) | Review average scores and filter individual results by track, method or seed. |

## Three comparisons to try

In **Compare**, choose a track from the playlist and click **Loop**. Switch to **Skeletons** to follow the joints more closely.

| Track | View and loop | What to watch |
| --- | --- | --- |
| E08 · Relaxed vs. sharp | Style prompts · 7.8–10.5 s | Pause at 8.8 s. The middle dancer keeps both hands low. The dancer on the right opens both arms and lifts a knee. |
| E10 · Hip-hop vs. popping | Style prompts · 1.8–4.4 s | Watch how the shoulders and feet shift from a wide hip-hop step to a short popping accent. |
| E09 · Five beats in a row | Methods · 1.9–4.7 s | Listen for five consecutive beats. Compare the first two dancers, then check the matched accents on the motion timeline. |

**Methods** shows A (fixed playback), B (music only) and C1 (music with a style prompt). **Style prompts** shows B, C1 and C2 (a second prompt) on tracks E08–E11. The English prompts translate the original Chinese instructions.

## Change the dancer

In **Avatar studio**, try E08 for energy, E10 for dance style or E01 for body movements. Switch versions of the same track while it plays to keep the music in sync.

- Under **Avatar**, click **Studio** or **Sakurada**. Pause E08 at 8.8 s to compare the same pose, or switch during playback. The time, music, speed and camera view stay in sync. In full screen, look for both portraits at the bottom of the stage.
- On a phone, the first switch may take a moment to load. To use your own dancer, select **Import avatar** or drag a local VRM file onto the stage. Click either portrait to return to a built-in dancer. Refreshing the page restores Studio.
- Drag to rotate, scroll to zoom and double-click to return to the front view.
- Turn on **Show motion source** to see which frames the agent retrieved and which frames EDGE generated.

In both demos, press **Space** to play or pause. Use **←** and **→** to move one second at a time.

## Scores and ratings

**Compare** features 10 tracks from seed 42. **Results** covers all 15 tracks and both seeds, 42 and 43. Scores use the full 20 seconds, even when you loop a shorter passage. Open **Scoring guide** for metric definitions and study design.

| To do this | Choose |
| --- | --- |
| Save scores for the three visible performances | **Save CSV** below the motion timeline |
| Download all 98 score rows or the original skeleton videos | **Export** |
| Rate timing, smoothness and style match from 1 to 5 | **Rate performances** |
| Share your ratings with the team | **Export → Export ratings**, then send the CSV |

Ratings stay in your browser. Export them before changing browsers, switching to the local viewer or clearing site data.

## If something does not work

- **Missing files or blank page**   Extract the entire ZIP first. Open the HTML file from the extracted folder, keeping `media/`, `lib/`, `stage/` and the other folders in place.
- **No sound**   Click **From start** and check the speaker button and the browser tab’s mute setting.
- **No 3D avatar**   The avatar views require WebGL 2. Check Chrome’s graphics acceleration setting, or use **Compare → Skeletons**.
- **Browser blocks local files**   Use the optional viewer below.

### Optional local viewer

With Python 3 installed, double-click **Start_Mac.command** on macOS or **Start_Windows.bat** on Windows. The viewer opens [Compare](http://127.0.0.1:8797/) on your computer. Keep the terminal open while viewing and press **Ctrl+C** to stop.

You can also open a terminal in the extracted folder and run `python3 serve.py --port 0` on macOS or `py -3 serve.py --port 0` on Windows. This picks an available port and opens the browser automatically.

[Reproduce the scores](../scoring/README.md) · [3D motion data](../stage/TRACKS.md) · [Inter font license](../lib/LICENSE-Inter.txt)

The second dancer is [Sakurada Fumiriya](https://vroid.pixiv.help/hc/en-us/articles/360014788554-Sakurada-Fumiriya), a CC0 sample from pixiv’s VRoid project. The viewer uses a copy with smaller textures for faster loading.
