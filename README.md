# Human activity recognition from video

[Open the live dashboard](https://kth-activity-lab.vercel.app/) · [Run in Colab](https://colab.research.google.com/github/HarshitManhas/human-activity-recognition/blob/main/Project_4_KTH.ipynb) · [Executed notebook](Project_4_KTH.ipynb) · [Offline explorer](Activity_explorer.html) · [Download metrics](https://kth-activity-lab.vercel.app/metrics.csv) · [Test predictions](results/predictions.csv) · [KTH dataset](https://www.csc.kth.se/cvap/actions/)

Can a model tell jogging from running when someone new steps in front of the camera? This PyTorch project compares six classifiers on walking, jogging, running, boxing, hand clapping and hand waving. All nine people in the test set were absent from training and validation.

**The Transformer and Mamba each got 682 of 863 clips right.** A CNN that simply averaged motion features over time got 678 right. The four-clip difference is small enough that the most useful lesson comes from examining the errors.

## Explore an error

1. [Open the dashboard](https://kth-activity-lab.vercel.app/) or download [Activity_explorer.html](Activity_explorer.html) for offline use. Both versions include all 863 test predictions and a motion map for each clip.
2. With **Mamba** selected, click **69** in the **Run** row and **Jog** column. These are running clips that Mamba called jogging. It correctly recognized only 65 of the 144 runs.
3. Press **Play** to see where movement was strongest. Brighter colors indicate greater optical flow. Switch models to compare their scores on the same clip.

The viewer shows derived motion maps at a fixed playback speed. Each prediction applies to the whole clip. If your browser restricts local files, run `python -m http.server 8000 --bind 127.0.0.1` in the project folder and visit [the local viewer](http://127.0.0.1:8000/Activity_explorer.html).

## Run in Google Colab

Download [Project_4_KTH.ipynb](Project_4_KTH.ipynb), open [Colab](https://colab.research.google.com/), and choose **File → Upload notebook**. Select **Runtime → Run all**. The notebook contains its own code and uses the standard Colab packages. A CPU works. Training uses CUDA when available.

The first run retrieves about 1.15 GB of video archives from KTH. Allow 3 GB of free disk space. To classify your own short video after training, set `UPLOAD=True` in the last code cell and run that cell again.

## Results

| Model | Correct | Accuracy | Macro F1 | Top-2 accuracy |
|---|---:|---:|---:|---:|
| Mean CNN | 678 | 78.56% | 0.7850 | **95.25%** |
| RNN | 673 | 77.98% | 0.7756 | 95.02% |
| LSTM | 677 | 78.45% | 0.7836 | 93.86% |
| Transformer | **682** | **79.03%** | **0.7867** | 95.02% |
| Mamba | **682** | **79.03%** | 0.7860 | 93.74% |
| Video attention | 670 | 77.64% | 0.7723 | 94.09% |

The default predictor uses Mamba because it had the highest [validation macro F1](results/validation.csv), 0.8448. Macro F1 gives each action equal weight. The Transformer had the highest test macro F1. These results come from one CPU run with seed 42. Multiple clips share the same performer, so a difference of four clips does not establish a reliable advantage.

![Training curves and confusion matrix for the validation-selected classifier](results/comparison.png)

### How much does sequence order help?

The notebook applies one fixed [shuffle](results/order_check.csv) to the 12 motion samples in every test clip. Accuracy fell by 0.46 percentage points for both Mamba and the Transformer. The mean CNN stayed unchanged. Each sample still contains the direction and magnitude of movement between two frames, so the experiment measures sensitivity to the order of those samples.

## How it works

1. **Split by person.** The [official annotations](https://www.csc.kth.se/cvap/actions/00sequences.txt) give 760 training clips from eight people, 768 validation clips from eight others and 863 test clips from nine more.
2. **Measure motion.** Sample 12 frame pairs per clip, each 80 ms apart at 25 fps. Each pair yields brightness change plus horizontal and vertical Farnebäck optical flow. The input shape is `12 × 3 × 24 × 32`. Horizontal flips also reverse the horizontal flow sign.
3. **Train a baseline.** A three-layer CNN learns from motion. Spatial mean and max pooling produce 80 features per sample. The baseline averages them over time.
4. **Compare temporal models.** Freeze the CNN after selecting its best checkpoint. The RNN, LSTM, Transformer and educational Mamba implementation use 12 feature vectors. Video attention uses four spatial regions per step for 48 tokens. Mamba uses an explicit selective scan with simplified initialization.
5. **Select checkpoints.** Train the CNN for 10 epochs and each temporal model for 14. Maximize validation macro F1, breaking ties by lower cross-entropy. Evaluate the saved checkpoints on the held-out people.

The [clip index](results/clip_index.csv) records all 2,391 intervals from 599 videos. KTH marks one recording as missing. Overlapping intervals stay with the same person. The decoder reported an MPEG-4 warning during boxing extraction. One validation interval, `person01_boxing_d4_4`, ends at decoded frame 305 instead of annotated frame 370. Both endpoints are recorded. A second extraction produced identical motion tensors.

## Predict locally with the included weights

From the extracted project directory, create a Python 3.11 or 3.12 environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --video my_clip.mp4
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The command uses [saved weights](results/activity.pt) and reads up to six seconds from the start. Try a single person in full view performing one action with a stationary camera. The model always picks one of six classes, even for an empty room or an unrelated action. Softmax scores can be overconfident.

For a rolling two-second demo on a desktop with a webcam and GUI support, run `python predict.py --webcam`. Press **Q** to close it. File prediction was tested on a KTH clip. Physical camera capture was not tested.

## Reproduce the experiment

```bash
python activity.py
python -m unittest -v
python viewer.py
```

Training downloads the source videos if needed, caches derived features in `data/motion.npz` and replaces the trained weights and evaluation files under `results/`. Run the notebook for the additional shuffle experiment. Remove the motion cache before changing preprocessing. Raw videos and the cache are excluded from this package.

The tests check subject separation, short and static inputs, optical-flow augmentation, checkpoint selection, metrics, inference and replay of all six models. The replay test skips if the motion cache is absent. Results may vary across devices and library versions.

## References

- C. Schuldt, I. Laptev and B. Caputo. [Recognizing Human Actions: A Local SVM Approach](https://www.csc.kth.se/cvap/actions/), ICPR 2004.
- A. Gu and T. Dao. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752).
