<!-- SECOURSES:START -->
<div align="center">

# CodeFormer Face Restoration App: Fix Blurry Faces in Batches

**CodeFormer Gradio app by SECourses that repairs blurry, old or AI made faces in single photos and whole folders, on Windows, RunPod, Massed Compute and Kaggle.**

<a href="https://www.patreon.com/posts/104691847"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="CodeFormer Face Restoration: 1-Click Installers for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/codeformer-face-restoration-1-click-installers-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[CodeFormer Face Restoration: 1-Click Installers for Windows & Cloud](https://www.patreon.com/posts/104691847)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer)

CodeFormer is a face restoration network. It finds every face in a picture, rebuilds eyes, skin and hair from a damaged input, and pastes the clean face back in place. Real-ESRGAN can enlarge the background in the same run.

This repository holds the SECourses web app for it. We added batch processing for folders, automatic saving and an outputs button. The installers on Patreon fetch these files, the original CodeFormer code and the models.

## What you get

- Single image mode and batch folder mode with live status
- Batch results keep the name of the input file, are saved as PNG and never overwrite an existing picture
- A fidelity slider from 0 to 1 to choose between a cleaner face and a closer likeness
- Background enhancement and face upsampling, with a rescaling factor up to 4
- Installers for Windows, RunPod and Massed Compute, and a notebook for a free Kaggle account

## 🚀 How to install on Windows

1. Install Python 3.10.11, Git, FFmpeg, CUDA and the C++ tools. The [PC setup guide](https://furkangozukara.com/guides/ai-requirements-installer-windows-ubuntu/) does this in one run.
2. Download the zip from the [CodeFormer post](https://www.patreon.com/posts/104691847) and extract it to a path without spaces, such as `C:/CodeFormerAI`.
3. Run `Windows_Install.bat`, wait until it finishes, then run `Windows_Start_app.bat`.

On your own Linux machine use the Massed Compute scripts.

## 🎛️ How to use it

- **One picture:** upload it, set the rescaling factor and the fidelity, then press Submit. Results are saved in `outputs`.
- **A folder:** fill in the batch input folder and, if you like, an output folder, then press Start Batch Processing.
- **Large pictures:** above 1000 pixels the app limits the factor to 2, and above 1500 pixels it restores the faces without enlarging the picture. This keeps memory use low.

## 📁 What the files do

| File | Purpose |
| --- | --- |
| `app.py` | The current app with batch processing |
| `app_2.py` | The earlier version for single images |
| `requirements.txt`, `packages.txt` | Python and system packages |

The model and the research come from the [original CodeFormer project](https://github.com/sczhou/CodeFormer). The app started from its Hugging Face demo, whose Space settings follow the [Spaces configuration reference](https://huggingface.co/docs/hub/spaces-config-reference).

## 📖 Guides on furkangozukara.com

- [CodeFormer Face Restoration: 1-Click Installers for Windows & Cloud](https://furkangozukara.com/apps/codeformer-face-restoration-1-click-installers-for-windows-cloud/): CodeFormer robust face restoration and enhancement network as a Gradio app with batch folder processing that never overwrites existing images.
- [Image and Video Upscaling and Restoration](https://furkangozukara.com/topics/upscaling/): SECourses Upscaler Pro (SeedVR2, FlashVSR+), SUPIR, AuraSR, CodeFormer, ResShift and video frame interpolation, with installers, comparisons and tutorials.
- [Best Local AI Image Upscaler: SeedVR2, SUPIR, Upscayl Tested](https://furkangozukara.com/guides/best-ai-image-upscaler-local/): Two photos and two screenshots on one RTX 5090: SeedVR2 kept photos closest, UltraSharpV2 every letter, Upscayl is the easy app. Free steps, times, VRAM.
- [AI Video & Image Upscaling Tutorials: SeedVR2, FlashVSR+, RelayVSR, SUPIR](https://furkangozukara.com/playlists/video-and-image-upscalers/): Upscale blurry, low-resolution videos and photos to sharp 4K with local AI upscalers on your own GPU.
- [Face Swap, Deepfake and Talking Avatar Apps](https://furkangozukara.com/topics/face-swap/): FaceFusion, VisoMaster, Rope, Roop Unleashed, Deep Live Cam, LivePortrait, FantasyTalking and other face and portrait apps with 1-click installers.

## 🧩 Related SECourses apps and posts

- **[SECourses Upscaler Pro: SeedVR2 & FlashVSR+ Video and Image Upscaler](https://www.patreon.com/posts/150202809)**: SECourses Upscaler Pro turns low-resolution videos and images into sharp 1080p, 2K and 4K results with nine AI engines in one standalone app. ([guide](https://furkangozukara.com/apps/secourses-upscaler-pro-seedvr2-flashvsr-video-and-image-upscaler/))
- **[SUPIR 1-Click Installer for Windows, Linux, Cloud & Free Kaggle](https://www.patreon.com/posts/99176057)**: SUPIR upscales and restores images better than Magnific, for example a 3x upscale from 1024 to 3072 px with face restore, and now supports up to 4 LoRAs. ([guide](https://furkangozukara.com/apps/supir-1-click-installer-for-windows-linux-cloud-free-kaggle/))
- **[AuraSR GigaGAN 4x Upscaler App With Seams Fix & Batch Processing](https://www.patreon.com/posts/121441873)**: AuraSR GigaGAN always upscales images 4x with the same VRAM for any input size; it is fast and VRAM friendly, so it works on weaker PCs. ([guide](https://furkangozukara.com/apps/aurasr-gigagan-4x-upscaler-app-with-seams-fix-batch-processing/))
- **[FaceFusion 3.5 1-Click Installers: DeepFake App for Windows & Cloud](https://www.patreon.com/posts/103765029)**: FaceFusion 3.5.2 deepfake and face swap app with 1-click installers that now use uv, so installs run up to 100x faster on RunPod and faster on Windows. ([guide](https://furkangozukara.com/apps/facefusion-3-5-1-click-installers-deepfake-app-for-windows-cloud/))

## ❓ Questions and answers

**Where do I download the CodeFormer installer?**

The zip with the Windows, RunPod, Massed Compute and Kaggle files is attached to the [CodeFormer post on Patreon](https://www.patreon.com/posts/104691847).

**What does the CodeFormer fidelity slider do?**

Near 0 the face looks cleaner but can drift from the person. Near 1 it stays closer to the original identity. The app starts at 0.5.

**Can CodeFormer restore a whole folder of photos?**

Yes. Enter an input folder and press Start Batch Processing. The results go to `batch_outputs` or to a folder you choose.

**Is there a tool that also restores the rest of the photo?**

[SUPIR](https://www.patreon.com/posts/99176057) rebuilds the whole picture and has its own face option. [SECourses Upscaler Pro](https://www.patreon.com/posts/150202809) does it for images and videos.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
