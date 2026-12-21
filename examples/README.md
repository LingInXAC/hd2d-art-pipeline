# Examples & Config Templates

Zero-cost configuration templates demonstrating the exact JSON contracts accepted by the offline CLI tools.

- `sample_static_job.json` — Input config for `python -B skills/hd2d-art-pipeline/scripts/hd2d_art.py keyframes --job examples/sample_static_job.json --run-audit`
- `sample_video_compile.json` — Input config for `python -B skills/hd2d-art-pipeline/scripts/hd2d_art.py video compile --config examples/sample_video_compile.json`
- `sample_pose_custom.json` — Custom 4-frame joint target override for `mannequin_guide_driver.py --mode movie_slash_4f --pose-json examples/sample_pose_custom.json`
- `sample_gemini_manifest.json` — Batch 2×2 icon/prop manifest for `gemini-2d generate --preset manifest --manifest examples/sample_gemini_manifest.json --dry-run`

## Quick Offline Smoke Test (No External Media Required)

Run the bundled synthetic end-to-end test suite to exercise cutout, B2 green/twilight-purple despill, OKLab color lock, V2 normal baking, video math, mannequin layout, GLB parsing, and QA sentinels without spending any API credits:

```bash
python -B skills/hd2d-art-pipeline/tests/run_all.py
```
