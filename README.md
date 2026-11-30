# TF-SUM: Task-Specific Training-Free Video Summarization via Language-centric Reasoning
> **TF-SUM** uses pretrained large vision-language models (LVLMs) and large language models (LLMs) without task-specific training or fine-tuning. It generates frame-level captions, refines them by video-wide semantic matching, and uses hierarchical language reasoning to estimate frame- and segment-level importance. Cross-modal similarity then refines the importance scores. TF-SUM achieves F<sub>1</sub> scores of 44.3%, 58.8%, 48.65%, and 22.1% on SumMe, TVSum, QFVS, and VideoXum, respectively.

## Hardware 
- **GPUs**: 2 × NVIDIA Tesla V100-SXM2-32GB  
- **CPU**: Standard compute node (details not specified)  
- **CUDA Version**: 12.2  
- **Operating System**: Ubuntu 20.04.5 LTS  
> Note: Running the pretrained LVLMs and LLMs requires GPUs with sufficient memory (32 GB or more recommended).

## Getting Started

Clone the repository to your local machine:
   ```bash
   git clone https://github.com/smokingalice/TFSUM.git
   cd TFSUM
   ```
Set up the conda environment:
   ```bash
   conda create --name TFSUM python=3.10
   conda activate TFSUM
   pip install -r requirements.txt
   ```

##  Datasets

Download the TVSum and SumMe source videos and annotations:
- **TVSum**: [Source videos and annotations](https://opendatalab.com/OpenDataLab/TVSum)  
- **SumMe**: [Source videos and annotations](https://opendatalab.org.cn/OpenDataLab/SumMe)

Organize the datasets as follows:

- Place the **source videos** into the `/videos` subdirectory under each dataset folder.

- For **TVSum**:  
  Copy `ydata-tvsum50.mat` into `datasets/TVSum/annotations/`

- For **SumMe**:  
  Extract the `GT` folder and place its contents into `datasets/SumMe/annotations/`

Download the **preprocessed HDF5 annotation files**:

The files below are hosted as GitHub Release assets and can be downloaded directly. Checksums are available in [SHA256SUMS.txt](https://github.com/smokingalice/TFSUM/releases/download/datasets-v1/SHA256SUMS.txt).

- [eccv16_dataset_tvsum_google_pool5.h5](https://github.com/smokingalice/TFSUM/releases/download/datasets-v1/eccv16_dataset_tvsum_google_pool5.h5) → place into `datasets/TVSum/annotations/`
- [eccv16_dataset_summe_google_pool5.h5](https://github.com/smokingalice/TFSUM/releases/download/datasets-v1/eccv16_dataset_summe_google_pool5.h5) → place into `datasets/SumMe/annotations/`
```
datasets📁/
├── TVSum/
│   ├── videos/
│   │   └── ... (original TVSum video files)
│   └── annotations/
│       ├── ydata-tvsum50.mat
│       ├── eccv16_dataset_tvsum_google_pool5.h5
│       └── ydata-tvsum50-anno.tsv  (auto-included after git clone, do not delete)
│
└── SumMe/
    ├── videos/
    │   └── ... (original SumMe video files)
    └── annotations/
        ├── GT/ (extracted ground truth files)
        ├── eccv16_dataset_summe_google_pool5.h5
        └── ydata-summe50-anno.tsv  (auto-included after git clone, do not delete)
```

> Make sure the folder structure and filenames are correct, as the system relies on these paths for loading data.

### QFVS and VideoXum

| Dataset | Downloads |
| --- | --- |
| QFVS | [Annotations and query summaries (UniVTG mirror)](https://drive.google.com/drive/folders/18RpOVDrroY2gZ82ISObjAwWZz-i84XhD) · [Source videos (UT Egocentric)](https://vision.cs.utexas.edu/projects/egocentric_data/UT_Egocentric_Dataset.html) |
| VideoXum | [Official annotations](https://huggingface.co/datasets/jylins/videoxum/tree/main) · [Source videos (ActivityNet Captions)](https://huggingface.co/datasets/Leyo/ActivityNet_Captions/tree/main) |

- For **QFVS**, put the four source videos (P01--P04) in `datasets/QFVS/QFVS_dataset/videos/`. Place `Tags.mat` and the extracted query annotations in `datasets/QFVS/QFVS_dataset/annotations/`, keeping the annotation subdirectories from the download.
- For **VideoXum**, put the test videos in `datasets/VideoXum/videos/` and `test_videoxum.json` in `datasets/VideoXum/annotations/`. Keep the video filenames aligned with the annotation IDs. The reported results use the 3,199 available videos from the official 4,000-video test split and their corresponding annotations.

The stages after frame extraction read `frames/` and `annotations/annotations.txt` under the dataset root. If you prepare frames separately, use `frames/<video_id>/000000.jpg` onward and add one line per video to `annotations.txt` in the form `<video_id> 0 <last_frame_index> 0`.

## Model Preparation
The large language model used in this project is **LLaMA 2**, specifically the **llama-2-13b-chat** version.

   - You can download it from the official Meta website:  [https://www.llama.com/llama-downloads/](https://www.llama.com/llama-downloads/)
   - Or from Hugging Face:   [https://huggingface.co/meta-llama](https://huggingface.co/meta-llama)

After downloading, place the model folder`llama-2-13b-chat/`into the following path:

   ```
   libs📁/
   └── llama/
       └── llama-2-13b-chat/
   ```
The vision-language models **BLIP-2** and **ImageBind** will be automatically downloaded during runtime.

## Pipeline Execution

From the repository root, run the scripts in the directory for your dataset. All four datasets follow the same stage order of `1`, `2`, `3`, `4`, `5.1`, `5.2`, `6`, `7`, and `8`.

| Dataset | Script directory |
| --- | --- |
| TVSum | [`run_scripts/TVSum/`](run_scripts/TVSum/) |
| SumMe | [`run_scripts/SumMe/`](run_scripts/SumMe/) |
| QFVS | [`run_scripts/QFVS/`](run_scripts/QFVS/) |
| VideoXum | [`run_scripts/VideoXum/`](run_scripts/VideoXum/) |

Set the dataset root, frame directory, and local model paths in the corresponding scripts before running them. For VideoXum, set `root_path` in `2_frame_caption_videoxum.sh` to the VideoXum `frames/` directory.

The commands below show the full pipeline for **TVSum**.

**Extract frame captions and refine them using visual features**:
   ```bash
   bash run_scripts/TVSum/1_extract_frames_tvsum.sh
   bash run_scripts/TVSum/2_frame_caption_tvsum.sh
   bash run_scripts/TVSum/3_make_index_tvsum.sh
   bash run_scripts/TVSum/4_text_refinement_tvsum.sh
   ```
**Generate hierarchical summaries and assign importance scores using the LLM**:
   ```bash
   bash run_scripts/TVSum/5.1_llm_sumscore_tvsum.sh
   bash run_scripts/TVSum/5.2_llm_framescore_tvsum.sh
   bash run_scripts/TVSum/6_make_summary_index_tvsum.sh
   ```
**Refine the hierarchical scores**:
   ```bash
   bash run_scripts/TVSum/7_hierarchical_scores_refine_tvsum.sh
   ```
**Evaluate and view the results**:
   ```bash
   bash run_scripts/TVSum/8_evaluate_tvsum.sh
   ```
If you want to apply TF-SUM to your **own dataset**, modify the file paths in the corresponding scripts and provide annotation files (e.g., `.tsv`, `.mat`, or `.h5`) similar to those used in TVSum or SumMe.
> ⚠️ **Make sure to execute the scripts in the correct order. Running them out of sequence will result in errors.**
