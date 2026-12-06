
<h2 align="center">
<a href="https://arxiv.org/abs/2506.03521">[AAAI 2025] Target Semantics Clustering via Text Representations for Robust Universal Domain Adaptation
</a></h2>

<h5 align="center"> If you find our project useful, we’d appreciate your support with a star ⭐ on GitHub to receive the latest updates.</h5>

<h5 align=center>
  
[![arXiv](https://img.shields.io/badge/arXiv-2506.03521-b31b1b?logo=arXiv)](https://arxiv.org/abs/2506.03521)
[![Papers-with-Code](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/target-semantics-clustering-via-text/universal-domain-adaptation-on-office-home)](https://paperswithcode.com/sota/universal-domain-adaptation-on-office-home?p=target-semantics-clustering-via-text)

[![Papers-with-Code](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/target-semantics-clustering-via-text/universal-domain-adaptation-on-domainnet)](https://paperswithcode.com/sota/universal-domain-adaptation-on-domainnet?p=target-semantics-clustering-via-text)
[![Papers-with-Code](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/target-semantics-clustering-via-text/universal-domain-adaptation-on-visda2017)](https://paperswithcode.com/sota/universal-domain-adaptation-on-visda2017?p=target-semantics-clustering-via-text)

</h5>



> Weinan He, Zilei Wang, Yixin Zhang
>
> *Thirty-ninth AAAI Conference on Artificial Intelligence (AAAI 2025)*

> Universal Domain Adaptation (UniDA) focuses on transferring source domain knowledge to the target domain under both domain shift and unknown category shift. Its main challenge lies in identifying common class samples and aligning them. Current methods typically obtain target domain semantics centers from an unconstrained continuous image representation space. Due to domain shift and the unknown number of clusters, these centers often result in complex and less robust alignment algorithm. In this paper, based on visionlanguage models, we search for semantic centers in a semantically meaningful and discrete text representation space. The constrained space ensures almost no domain bias and appropriate semantic granularity for these centers, enabling a simple and robust adaptation algorithm. Specifically, we propose TArget Semantics Clustering (TASC) via Text Representations, which leverages information maximization as a unified objective and involves two stages. First, with the frozen encoders, a greedy search-based framework is used to search for an optimal set of text embeddings to represent target semantics. Second, with the search results fixed, encoders are refined based on gradient descent, simultaneously achieving robust domain alignment and private class clustering. Additionally, we propose Universal Maximum Similarity (UniMS), a scoring function tailored for detecting open-set samples in UniDA. Experimentally, we evaluate the universality of UniDA algorithms under four category shift scenarios. Extensive experiments on four benchmarks demonstrate the effectiveness and robustness of our method, which has achieved state-of-the-art performance.


## 🌈 Method

<p align="center">
  <img src="image.png" width="1000">
</p>

## 📋 Project Structure

The project structure is presented as follows:

```
├── configs
│   └── unida.yaml                         # configs
├── data
│   ├── models
│   ├── WordNet
│   ├── nltk_data
│   ├── office
│   ├── officehome
│   ├── ...
│   └── txt
├── sapphire                               # engine
├── train_sapphire_CLIPLoRABase.py 
├── train_sapphire_TASCBase.py    
├── train_sapphire_TASC.py                 # TASC
└── train_sapphire.py
```

### Core files

  1. Datasets: `./sapphire/datasets/universalDA.py` `UniversalDataset`
  2. TASC algorithm: `./train_sapphire_TASC.py`

## 🕹️ Steps to reproduce the results

### Prerequisites:

 - python == 3.10.8
 - pytorch ==1.13.1
 - CUDA 11.6
 - Due to some unknown issues with `faiss.kmeans`, please reproduce on RTX3090 or RTX3080ti. (**IMPORTANT**)

```shell
conda create -n tasc python==3.10.8 -y
conda activate tasc
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia -y
conda install lightning -c conda-forge -y
pip install git+https://github.com/openai/CLIP.git
pip install -r requirements.txt
pip install -U openmim
mim install mmcv-full==1.7.2
pip install mmcls==0.25.0
```

### Preparing your data and model checkpoints:

 1. Download txt files from this [link](https://github.com/Sapphire-356/TASC/releases/download/v0.1/txt.tar). Link the dataset to `./data/`. For example, the structure of Office dataset should be:

    ```
    ├── data
    │   ├── office
    │   │   ├── amazon
    │   │   ├── dslr
    │   │   └── webcam 
    │   └── txt
    ```

 2. Download the checkpoints of VLMs from this [link](https://github.com/Sapphire-356/TASC/releases/download/v0.1/ViT-B-16.pt), and follow this structure:

    ```
    ├── data
    │   └── models
    │       └── clip
    │           └── ViT-B-16.pt
    ```

 3. (Recommended) Download the `.pth` file containing the text embeddings of nouns in WordNet extracted by us: [nouns_features](https://github.com/Sapphire-356/TASC/releases/download/v0.1/nouns_feat_rm_redundancy_ensemble.pth). Put it into `./data/WordNet/`.

 4. Download WordNet data from this [link](https://github.com/Sapphire-356/TASC/releases/download/v0.1/nltk_data.tar) or follow the code below, and put the nltk_data to `./data/`.

    ```python
    import nltk
    nltk.download('wordnet')
    ```


### Training

**GET TES stage one for UniDA**

`configs/unida.yaml` enables an optional TES pretraining stage with `method_args.TES.enabled: true`. Run the usual `python train_sapphire.py --cfg configs/unida.yaml` command. The stage runs before TASC's noun search and saves `tes_unida.pt` in the run output directory. Reproduction configurations without a `TES` section retain the original TASC behavior.

The stage reuses TASC's frozen CLIP image and text encoders and trains only GET's linear image-to-pseudo-token projector. It aligns pseudo text features with image features for two views of source and target images. Real source class text anchors average five domain agnostic prompts (`photo`, `image`, `sketch`, `art painting`, `clipart`). Source distillation uses class-wise transferability weights estimated from the top-K target zero-shot probabilities. Target distillation uses only high-confidence target samples whose predicted source class has sufficient transferability. Both branches use GET's text-anchor cross entropy plus feature MSE. Target labels in the dataset are never read by this stage.

The confidence and weight thresholds are heuristics: they cannot prove that a target sample belongs to a shared class. The saved checkpoint contains the TES projector, prompt list, source class order and class weights. Adjust `pseudo_confidence`, `pseudo_min_weight`, `confidence_floor`, and `top_k` for each dataset if the log shows too few selected target samples.

With `method_args.TASC.search_mode: tes`, TASC also uses that checkpoint during **semantic-center discovery**. Each target pseudo text feature competes across all source classes through a temperature-scaled softmax (`source_softmax_temperature`, default 0.02), then casts at most one Top-1 source vote if its normalized entropy is below `source_max_normalized_entropy` or its Top-1 probability reaches `source_min_top1_probability`. Each source class scores its checkpoint transferability weight plus its valid vote count divided by the number of target images. Classes above the mean class score and with at least `source_min_samples` / `source_min_fraction` votes remain active. If no class passes but valid votes exist, the best supported class is kept. For unknown noun voting, each target image uses a 50/50 blend of its image and TES pseudo-text cosine similarities to the retained source centers. A temperature-scaled softmax (`unknown_entropy_temperature`, default 0.02) produces class probabilities; images whose normalized entropy is at least `unknown_entropy_threshold` (default 0.30) vote for their nearest WordNet nouns. `unknown_image_weight` controls the image share of the blend (default 0.50). If fewer than two source centers remain, entropy is undefined and all target images can vote. The top `candidate_pool` nouns undergo WordNet synonym/hypernym pruning and text-feature nonmaximum suppression. A single pass of the TASC information-maximization objective, averaged between image and TES pseudo-text features, determines the remaining candidate switches `r`. The final candidate names, `r`, source votes, scores, weights, support threshold and noun votes are saved in `tes_semantic_search.json`; active names are also saved in `target_classnames.txt`. This search uses no target ground-truth labels. TASC's subsequent LoRA refinement still uses its original losses. Set `search_mode: greedy` to use the original search; configurations without TES settings continue to do so.

For search with an existing TES checkpoint, set `TES.enabled: false` and `TES.checkpoint` to its path. The checkpoint must have the same ordered source classes as the current task. TASC's existing WordNet noun-feature cache and NLTK WordNet corpus remain required.

Set `method_args.TASC.tes_search.unknown_center_selection: cycle` to select unknown noun centers by local support and cross-modal prototype agreement. Each entropy-selected target image assigns its Top-1 center among the retained source centers and pruned noun candidates using `cycle_image_weight` for the image feature and the remaining weight for TES. A noun needs at least `max(cycle_min_samples, ceil(cycle_min_fraction * N_target))` exclusive assignments. The mean image and mean TES features of those assignments are normalized separately; both prototypes must select the same noun as Top-1 among all retained sources and candidates, and both temperature-softmax entropies must be at most `cycle_max_normalized_entropy`. The surviving nouns join the retained sources for Stage 2 training. The per-noun support, prototype decisions and rejection reasons are recorded in `tes_semantic_search.json`. The OfficeHome CA example is `configs-reproduce/exp-re/officehome/OPDA/officehome_CA_10-5-50_tes_resume_seed2022_cycle.yaml`. Existing configurations without this selector continue to use the metric-based selector.

**FPL spatial projection for TASC classification**

`configs/unida.yaml` and `configs/officehome_CA_tes.yaml` enable `method_args.FPL`. TASC otherwise retains its previous behavior when the section is absent or `enabled: false`. TASC currently scores images with global CLIP features against text centers. This loses some patch-level evidence when two classes have similar global semantics. The optional FPL branch follows *Feature Projection Learning for Better Vision-Language Reasoning* (ICASSP 2026): it extracts the final ViT patch tokens (or ResNet layer4 cells), pools a small, deterministic set of labeled **source** images for each source class, solves a ridge projection for each class, and scores a target query by negative mean squared reconstruction error. TASC adds the temperature-scaled FPL log probability to its source-class logits. It rebuilds the support bank before every evaluation after LoRA updates. Source labels are used only for source supports; target ground-truth labels are never used for the bank or FPL scores.

The implementation uses a fixed positive ridge value and a bounded number of patches/images to keep repeated evaluation practical. The paper learns the ridge and temperature from supervised few-shot labels and adds a projection orthogonality loss; those supervised steps are not used here because TASC has no labeled target classes. The unknown-class UniMS score still uses the original global logits, so the FPL branch specifically addresses known-class discrimination rather than claiming to solve unknown-class discovery. Tune `fusion_weight`, `temperature`, `ridge`, `shots_per_class`, and `patches_per_image` on a separate validation split. Compare `FPL.enabled: true` and `false` under the same seed; target test labels must only be used for reporting metrics.

The Chinese design and verification plan is in [`FPL_TASC_修改方案.md`](FPL_TASC_修改方案.md).

**Custom settings**

 1. Modify the configuration file `./configs/unida.yaml` to the task you want to reproduce.

 2. Run python by:

    ```shell
    python train_sapphire.py --cfg configs/unida.yaml
    ```

  3. Check the output files in `./output/`. More results can be visualized through TensorBoard.

**Reproducing our results**

1. You can using the following script for reproducing our results:

   ```shell
   # Office
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re office OPDA 0
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re office ODA 0
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re office PDA 0
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re office CDA 0

   # Office-Home
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re officehome OPDA 0
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re officehome ODA 0
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re officehome PDA 0
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re officehome CDA 0

   # VisDA
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re visda OPDA 0

   # DomainNet
   bash start_exp.sh train_sapphire.py configs-reproduce/exp-re domainnet OPDA 0
   ```

2. Modify the configuration in `exp_scripts/get_results.py` and then process results using the following command:
   ```shell
   python exp_scripts/get_results.py
   ```

## Manifold-anchored UniDA-TES (OfficeHome AC)

Use a fresh TES projector for this mode. It uses three pseudo tokens inside
`a photo of a … .`, the TASC ensemble for source text distillation, and a
WordNet anchor for every target image, including both training views.
The anchor and candidate retrieval use column-centered cosine similarity.
Stage 1 recalls up to 1,500 WordNet nouns from the visual/TES score and runs
300 Adam steps on sigmoid gates for the WordNet noun candidates. The
gate loss combines information maximization, sparsity, and a penalty for
discarding the original matching probability mass. With those nouns fixed,
source text centers use TASC's visual prototype entropy protection and
retain-versus-drop IM comparison. Stage 2 uses cached TES
features as a stopped-gradient teacher over the selected real text centers.

```sh
python train_sapphire.py --cfg configs-reproduce/exp-re/officehome/OPDA/officehome_AC_10-5-50_tes_manifold_seed2022.yaml --gpu 0 --seed 2022
```

The run writes `tes_manifold_anchors.json`, `tes_manifold_search.json`,
`target_classnames.txt`, and `tes_manifold_pseudo.pt` to its output directory.
Set `method_args.TESCICO.enabled: false` for a search-only ablation.

## TAC candidate retrieval (OfficeHome AC)

This variant takes the [TAC](https://proceedings.mlr.press/v235/li24aa.html)
reverse noun assignment approach. It runs KMeans on normalized target CLIP
features and lets each cluster propose its highest-confidence WordNet nouns.
The original TASC search compares actual text centers within this smaller
pool and applies its original source-center protection and IM objective.

```sh
python train_sapphire.py --cfg configs-reproduce/exp-re/officehome/OPDA/officehome_AC_10-5-50_tac_seed2022.yaml --gpu 0 --seed 2022
```

The run saves cluster proposals and the final vocabulary in `tac_search.json`.

## ✏️ Citing this work

If you find this repo useful for your research, please consider citing our paper:

```
@inproceedings{he2025target,
  title={Target Semantics Clustering via Text Representations for Robust Universal Domain Adaptation},
  author={He, Weinan and Wang, Zilei and Zhang, Yixin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={16},
  pages={17132--17140},
  year={2025}
}
```

## 📧 Contact

If you have further questions or discussions, feel free to contact me:

Weinan He (hwn2018@mail.ustc.edu.cn)
