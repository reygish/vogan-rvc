# VoGAN FreeVC

One-shot voice conversion in a single Kaggle notebook: give it a source recording and about 10 seconds of any voice, and it speaks the source in that voice, with no training per voice. A second approach for the VoGAN voice conversion project.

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
