# VoGAN FreeVC

One-shot voice conversion in a single notebook, for Kaggle or a Mac: give it a source recording and about 10 seconds of any voice, and it speaks the source in that voice, with no training per voice. A second approach for the VoGAN voice conversion project.

The notebook fine-tunes [FreeVC](https://github.com/OlaWod/FreeVC) from its official pretrained weights on LibriTTS train-clean-100, the data VoGAN uses. The FreeVC model code is written out in the notebook.

## How it works

- **Content:** WavLM Large turns the source speech into features about what is said. FreeVC's content encoder squeezes out most of who says it.
- **Voice:** FreeVC's pretrained speaker encoder turns the reference clip into a 256-number voice embedding.
- **Audio:** a VITS model with a HiFi-GAN decoder, trained as a GAN, speaks the content in the target voice.

Fine-tuning trains on 200 LibriTTS speakers. VoGAN's validation and test speakers are left out, so the test speakers are voices the model has never heard. The notebook converts into each of them before and after fine-tuning and scores speaker similarity with a separate speaker model (WavLM base plus SV).

## Run on Kaggle

1. Upload `vogan_freevc_kaggle.ipynb` to Kaggle (Create → New Notebook → File → Import Notebook).
2. In the notebook settings, set the accelerator to GPU T4 or P100 and turn Internet on.
3. Adjust the Settings cell if you like. To try your own voice, add a 10 second wav with Add Input and set `MY_REFERENCE` to its path.
4. Click Save Version → Save & Run All (Commit). Kaggle runs it in the background, up to 12 hours, and keeps everything in `/kaggle/working`. Training stops by itself before `TIME_LIMIT_HOURS`.
5. Download the results from the version's Output tab.

To carry on a stopped run, add the earlier version's output as an input and set `RESUME_FROM` to its `checkpoints/latest.pt`.

## Run on a Mac

`vogan_freevc_mac.ipynb` is the same notebook set up for a Mac with Apple Silicon (M1 or later, macOS 12.3 or newer). It trains on the Mac's GPU through PyTorch's `mps` device and falls back to the CPU for the few steps it doesn't support.

1. Install Python 3.11 or 3.12 (for example from python.org).
2. In a terminal, in the repo folder:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch jupyterlab
   jupyter lab
   ```
   The regular `torch` from pip already includes Mac GPU support. The notebook's first code cell installs everything else.
3. Open `vogan_freevc_mac.ipynb` and run all cells. To try your own voice, put a 10 second wav next to the notebook and set `MY_REFERENCE` to its name.

Keep about 15 GB free: the LibriTTS archive is about 6 GB, plus the models and the prepared features. Results go to `outputs/` and downloads to `cache/`.

The defaults are smaller than on Kaggle (40 speakers with 10 clips each, 20 epochs, batch size 8), so a run should take roughly a couple of hours on a recent MacBook, with the download and data preparation taking a good part of it. That is a rough estimate, not a measured time. Keep the Mac plugged in and awake. If a run stops, running the notebook again picks up from `outputs/checkpoints/latest.pt`.

## Outputs

- `models/freevc_vogan.pth`: the fine-tuned generator, in FreeVC's own checkpoint format
- `losses.csv`, `loss_curves.png`
- `compute_cost.json`: GPU and minutes used
- `speaker_similarity.csv`: speaker similarity per test speaker, before and after fine-tuning
- `samples/pretrained`, `samples/finetuned`: reference, source and converted audio for each test speaker
- `checkpoints/latest.pt`: full training state for resuming

## Notes

- FreeVC's authors published the generator only, so the discriminator starts from scratch and trains alone for the first `DISC_WARMUP_STEPS` steps.
- FreeVC's spectrogram-resize augmentation needs a separate HiFi-GAN vocoder. The notebook uses `librosa.effects.pitch_shift` as a simpler stand-in, and `librosa.effects.split` in place of the speaker encoder's voice activity detector.
- The model works at 16 kHz.

## Credits

- FreeVC by Jingyi Li et al., MIT licence. Model design and pretrained weights from the [FreeVC repository](https://github.com/OlaWod/FreeVC) and its [Hugging Face demo](https://huggingface.co/spaces/OlaWod/FreeVC).
- WavLM Large and WavLM base plus SV by Microsoft, from Hugging Face.
- LibriTTS by Zen et al., CC BY 4.0.
- TTS samples use Meta's MMS TTS, CC BY-NC 4.0.
