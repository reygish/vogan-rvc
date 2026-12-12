# VoGAN RVC

Fine-tunes an RVC v2 voice model on one speaker in a single Kaggle notebook, then turns TTS speech into that voice. A second approach for the VoGAN voice conversion project.

## Run on Kaggle

1. Upload `vogan_rvc_kaggle.ipynb` to Kaggle (Create → New Notebook → File → Import Notebook).
2. In the notebook settings, set the accelerator to GPU T4 or P100 and turn Internet on.
3. Pick the dataset and training length in the Settings cell.
4. Click Save Version → Save & Run All (Commit). Kaggle runs it in the background, up to 12 hours, and keeps everything in `/kaggle/working`.
5. Download the results from the version's Output tab.

To carry on a stopped run, add the earlier version's output as an input and set `RESUME_FROM` to its `checkpoints/latest.pt`.

## Datasets

| `DATASET` | What it is | Licence |
|---|---|---|
| `indspeech` | INDspeech News TTS: one female Indonesian speaker, 2,012 sentences, 16 kHz | CC BY-NC-SA 4.0 |
| `libritts` | One speaker from LibriTTS train-clean-100, the VoGAN data (speaker 40 by default) | CC BY 4.0 |

INDspeech is recorded at 16 kHz, so its converted audio has nothing above 8 kHz.

## Outputs

- `models/vogan_rvc.pth`: the voice model, loadable in Applio or the RVC WebUI
- `losses.csv`, `loss_curves.png`
- `compute_cost.json`: GPU and minutes used
- `samples/`: TTS input and converted audio
- `checkpoints/latest.pt`: full training state for resuming

## Credits

Model classes, pretrained weights, RMVPE and ContentVec come from [Applio](https://github.com/IAHispano/Applio) (MIT), pinned to one commit. TTS samples use Meta's MMS TTS (CC BY-NC 4.0). INDspeech News TTS by Sakti et al.
