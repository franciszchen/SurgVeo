# Quantifying the Plausibility Gap in Generative AI for Surgical Video Generation with Expert Assessment

![introduction](figure/benchmark_workflow.jpg)

This repository releases the SurgVeo benchmark: the surgeon ratings and error annotations, the generated and reference video data, and the scripts used to produce and evaluate the generations.

## Repository structure

```
SurgVeo/
├── annotations/          # surgeon ratings and error annotations, four CSV files
├── data/                 # clip folders, one per evaluated input clip
│   ├── AutoLaparo/       # 18 clips from 3 laparoscopic hysterectomy 
│   └── PitVis/           # 32 clips from 3 endoscopic pituitary surgery 
├── figure/               # benchmark workflow figure
└── scripts/
    ├── generate_wan22.py # batch generation with Wan2.2-I2V-A14B
    ├── extract_frames.py # sample one frame per second from a generated video
    └── icc_final.py      # inter-rater reliability
```

Each clip folder in `data/` is named
`<source video>-<start frame>-<end frame>-<surgical phase>` and contains the real
reference video, the two generated continuations, and the per-second frames used
for side-by-side expert review:

```
AutoLaparo-Vid01-6-16-Dividing-Ligament-and-Peritoneum/
├── video_real.mp4
├── video_real_frames/            # 000_*.jpg ... 008_*.jpg
├── baseline-<generation id>.mp4
├── baseline_AI_frames/           # 000_AI_baseline.jpg ... 008_AI_baseline.jpg
├── stage-aware-<generation id>.mp4
└── stage-aware_AI_frames/        # 000_AI_stage-aware.jpg ... 008_AI_stage-aware.jpg
```

The first frame of `video_real_frames/` is the conditioning image given to the
generation model. The remaining frames are the real continuation, against which
the generated continuations are compared.

## Veo-3 expert rating data

Surgeon ratings of Veo-3 generated surgical video continuations on the SurgVeo
benchmark, in `annotations/`. Four files, one per surgical track and rater.

| File | Track | Source dataset | Rater | Clips | Rows |
|---|---|---|---|---|---|
| `veo3_laparoscopic_hysterectomy_rater1.csv` | Laparoscopic hysterectomy | AutoLaparo | R1 | 18 | 108 |
| `veo3_laparoscopic_hysterectomy_rater2.csv` | Laparoscopic hysterectomy | AutoLaparo | R2 | 18 | 108 |
| `veo3_endoscopic_pituitary_surgery_rater1.csv` | Endoscopic pituitary surgery | PitVis | R1 | 32 | 192 |
| `veo3_endoscopic_pituitary_surgery_rater2.csv` | Endoscopic pituitary surgery | PitVis | R2 | 32 | 192 |

Each row is one clip under one prompt condition at one cumulative time point:
clips x 2 prompt conditions x 3 time points. Across all four files there are 600
rows and 2,400 individual dimension scores.

### Columns

| Column | Description |
|---|---|
| `clip_id` | Identifier of the input clip, formatted `<source video>-<start frame>-<end frame>-<phase>` |
| `source_video` | Source surgery the clip was cut from |
| `surgical_phase` | Surgical phase label carried over from the source dataset |
| `model` | Video generation model evaluated (`Veo-3`) |
| `surgical_track` | `Laparoscopic Hysterectomy` or `Endoscopic Pituitary Surgery` |
| `rater` | Evaluating surgeon, `R1` or `R2`, specialty-matched to the track |
| `prompt_condition` | `baseline` or `stage-aware` |
| `time_point_s` | Cumulative evaluation window in seconds: 1, 3 or 8 |
| `visual_perceptual_plausibility` | SPP dimension score, integer 1--5, 5 is best |
| `instrument_operation_plausibility` | SPP dimension score, integer 1--5, 5 is best |
| `environment_feedback_plausibility` | SPP dimension score, integer 1--5, 5 is best |
| `surgical_intent_plausibility` | SPP dimension score, integer 1--5, 5 is best |
| `error_types` | Comma-separated error category codes for the generated video |

`error_types` is annotated once per generated video rather than once per time
point, so the value repeats across that video's three rows. An empty value means
the rater recorded no error for that video.

## Citation

```bibtex
@article{chen2025far,
  title={How far are surgeons from surgical world models? a pilot study on zero-shot surgical video generation with expert assessment},
  author={Chen, Zhen and Xu, Qing and Wu, Jinlin and Yang, Biao and Zhai, Yuhao and Guo, Geng and Zhang, Jing and Ding, Yinlu and Navab, Nassir and Luo, Jiebo},
  journal={arXiv preprint arXiv:2511.01775},
  year={2025}
}
```

## Acknowledgment
- Veo-3: https://deepmind.google/models/veo/
- Wan2.2: https://github.com/Wan-Video/Wan2.2

