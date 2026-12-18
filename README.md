# CleanFrame

CleanFrame is a local Windows editor for restoring small baked-in watermarks on videos you own or have permission to edit. It proposes positions over time, including jumps, and lets you correct the track before previewing and exporting. Small opaque overlays use CPU inpainting. Known translucent overlays can use inverse blending with a matching RGBA template.

## Run locally

Requires Python 3.11, Node.js 24, and FFmpeg/FFprobe on PATH. FFmpeg needs the x264 and FFV1 encoders.

```powershell
powershell -ExecutionPolicy Bypass -File .\Start-CleanFrame.ps1
```

Open [CleanFrame](http://127.0.0.1:8765). The first run builds the editor and installs pinned dependencies. Later runs can use the installed tools offline. If developing the frontend, rebuild changed files with `npm.cmd --prefix web run build`.

## Edit a clip

1. Choose or drop your downloaded MP4 or MOV. Check the permission box below the selected filename, then click **Import video**. Detection runs automatically after import.
2. Click **Draw removal box** and drag across the overlay in the source viewer. The box applies to the whole video by default. For a moving watermark, set start and end frames under **Correct a frame range**, then draw or enter a box for that range. The end frame is exclusive. **Next flagged range** jumps to uncertain or missing automatic detections. The brush limits cleanup inside a box. Use **Skip range** to leave footage as-is.
3. Choose a preview start on the timeline, then generate and compare the restored clip. Use **Reconstruct background (AI)** for opaque overlays over detailed backgrounds. Use **Fill solid background** for text on a plain panel. Check that the outer mask outline covers the entire overlay and any shadow, and that panel borders stay outside the mask. For inverse blending, upload the RGBA template, set its compositing space, and align its full extent using the rectangle.
4. Review and approve the track and preview, export, then download the verified video and quality report. If MP4 cannot stream-copy an audio codec, choose MKV or explicitly approve AAC conversion. Some browsers cannot play x264 lossless exports. The comparison preview uses a browser-oriented MP4.

## Supported clips and verification

Use progressive 8-bit SDR H.264 with 4:2:0 pixels and a constant frame rate between 1 and 60 fps. Landscape, portrait, square, ultrawide, and non-square pixels are supported with even frame dimensions up to 1920 pixels per side. The viewer and exports preserve source display proportions. The import limit is 2 GiB and 30 minutes. Rotation metadata, variable frame timing, interlacing and HDR are reported at import.

The detector looks for recurring screen-space patterns. A graphic or subtitle can be proposed by mistake, and faint or changing overlays can be missed. Review areas near faces, subtitles, and busy edges. For baked-in opaque overlays, inpainting estimates covered pixels from nearby content. The report checks timing, decoding, audio, pre-encode unmasked integrity, and post-encode differences. It cannot measure correct recovery of hidden pixels on clips without clean references.

## Local storage

Imported copies, templates, analysis, and exports live under `.cleanframe`. Source files outside that folder are left untouched. Delete individual artifacts in **Local job history**, or use **Remove copy** in the source viewer to clear the current clip and its jobs. The default worker count is one and the data limit is 20 GiB. Set `CLEANFRAME_WORKERS` to 1 or 2, `CLEANFRAME_STORAGE_GIB` to another integer limit, or `CLEANFRAME_DATA` to an alternate storage directory before starting.

## Development checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests\benchmark.py
npm.cmd --prefix web run build
```

The fixtures are generated locally. Platform-specific detection still needs validation on authorized Instagram and TikTok downloads with different positions and backgrounds. The main processing dependencies are OpenCV, NumPy, OpenEXR, and the system FFmpeg installation.

**Reconstruct background (AI)** uses [Carve's LaMa ONNX export](https://huggingface.co/Carve/LaMa-ONNX) under Apache 2.0. On another machine, run `powershell -ExecutionPolicy Bypass -File .\Install-Reconstruction.ps1` to install ONNX Runtime and the checksum-verified 208 MB model. Inference is local. Moving scenes may take longer than the fast fill and can show changes in reconstructed detail between frames.

Reconstruction matches color and brightness to nearby clean pixels and blends a narrow edge inside the mask. **Fill solid background** samples the surrounding color and follows gentle gradients on plain surfaces. A tight mask around the overlay preserves more original texture. Regenerate any older preview before exporting with the updated repair methods.

In a Windows run on the i5-1335U, 30-second synthetic clips took about 58 seconds at 720p and 94 seconds at 1080p for detection, fast fill with balanced export, and verification. The 720p clip was downscaled from the 1080p fixture. Peak process-tree memory was about 526 MiB and 955 MiB respectively. Real clips can vary with overlay size, content, and export settings.
